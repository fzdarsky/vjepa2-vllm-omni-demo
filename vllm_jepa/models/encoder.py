# vllm_jepa/models/encoder.py
"""V-JEPA Encoder stage (Stage 0).

This module implements the VJepaEncoder for Stage 0 of the V-JEPA pipeline.
It receives raw frames from VisionIOProcessor via OmniConnector, handles
FrameBuffer accumulation, patchifies into tubelets, and encodes into latents.

Architecture (per the GStreamer design):
    VisionIOProcessor → OmniConnector → Stage 0 (this module)
                                         ├── FrameBuffer (stride-based clip yield)
                                         ├── TubeletProcessor (patchify + normalize)
                                         └── ViT Encoder (Flash Attention)

Key design decisions:
- IsAttentionFree: Bypasses KV-cache scheduling (no autoregressive decoding)
- SupportsMultiModal: Accepts raw tensor input (not tokenized)
- Profile-aware: Supports V-JEPA (3D tubelets) and CLIP (2D patches) profiles
- Variable input channels: Supports stacked sensors (stereo: 6ch, quad: 12ch)
- Integrated preprocessing: FrameBuffer and patchify co-located for model-specific stride

JWMSP Tracing:
    When metrics is provided, the encoder records:
    - input_preprocess: Time for TubeletProcessor (patchify + normalize)
    - jepa_encode: Time for ViT forward pass
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from vllm_jepa.io_processor.frame_buffer import FrameBuffer, ActionBuffer
from vllm_jepa.models.tubelet import TubeletProcessor, TubeletConfig
from vllm_jepa.tracing import JWMSPMetrics, jwmsp_span

if TYPE_CHECKING:
    pass


@dataclass
class EncoderConfig:
    """Configuration for VJepaEncoder."""
    # Model architecture
    embed_dim: int = 1024
    num_heads: int = 16
    num_layers: int = 24
    mlp_ratio: float = 4.0

    # Patch embedding
    patch_size: tuple[int, int, int] = (2, 16, 16)  # (t, h, w)
    in_channels: int = 3  # Base channels (multiplied for stacked sensors)

    # Input dimensions
    num_frames: int = 16
    image_size: tuple[int, int] = (256, 256)

    # Regularization
    dropout: float = 0.0
    attention_dropout: float = 0.0

    # Output
    use_flash_attention: bool = True

    # Preprocessing
    # If True, normalization happens in Stage 0 (TubeletProcessor)
    # If False, normalization was done in GStreamer pipeline
    normalize_in_stage: bool = True

    @property
    def num_patches(self) -> int:
        """Calculate number of patches."""
        t, h, w = self.patch_size
        H, W = self.image_size
        return (self.num_frames // t) * (H // h) * (W // w)


class TubeletEmbedding(nn.Module):
    """3D tubelet embedding for V-JEPA.

    Converts video tubelets (t, h, w) into patch embeddings.
    Supports variable input channels for stacked sensors.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: tuple[int, int, int],
    ):
        super().__init__()
        self.patch_size = patch_size
        t, h, w = patch_size

        # 3D convolution for tubelet embedding
        self.proj = nn.Conv3d(
            in_channels,
            embed_dim,
            kernel_size=(t, h, w),
            stride=(t, h, w),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed tubelets.

        Args:
            x: Input tensor of shape (B, C, T, H, W)

        Returns:
            Embeddings of shape (B, num_patches, embed_dim)
        """
        # x: (B, C, T, H, W) -> (B, embed_dim, T', H', W')
        x = self.proj(x)
        # Flatten spatial dimensions: (B, embed_dim, T', H', W') -> (B, num_patches, embed_dim)
        x = x.flatten(2).transpose(1, 2)
        return x


class PatchEmbedding(nn.Module):
    """2D patch embedding for CLIP-style models.

    Converts image patches (h, w) into patch embeddings.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: tuple[int, int],
    ):
        super().__init__()
        self.patch_size = patch_size
        h, w = patch_size

        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=(h, w),
            stride=(h, w),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed patches.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Embeddings of shape (B, num_patches, embed_dim)
        """
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class TransformerBlock(nn.Module):
    """Transformer block with pre-norm architecture."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        use_flash_attention: bool = True,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=attention_dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)

        mlp_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

        self.use_flash_attention = use_flash_attention

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connections."""
        # Self-attention with pre-norm
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out

        # MLP with pre-norm
        x = x + self.mlp(self.norm2(x))

        return x


class IdentityPooler(nn.Module):
    """Identity pooler - returns latents as-is."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class VJepaEncoder(nn.Module):
    """V-JEPA Vision Encoder (Stage 0).

    Implements IsAttentionFree protocol to bypass KV-cache scheduling.
    Receives raw frames from VisionIOProcessor, handles FrameBuffer
    accumulation, patchifies into tubelets, and encodes into latents.

    Architecture:
        Frame in → FrameBuffer → Ready? → TubeletProcessor → ViT → Latents out
                        ↓
                   ActionBuffer (NTP sync)

    Attributes:
        supports_multimodal_raw_input_only: Accept raw tensors, not tokens
        is_attention_free: No KV-cache needed
        is_pooling_model: Outputs pooled representations

    Usage:
        encoder = VJepaEncoder(config)
        # Streaming mode (GStreamer callback)
        result = encoder(tensor=frame, pts_ns=timestamp, action_meta=meta)
        if result is not None:
            latents, actions = result["latents"], result["actions"]

        # Batch mode (pre-accumulated tubelets)
        latents = encoder(tubelets=tubelets, profile="vjepa")
    """

    # vLLM protocol markers
    supports_multimodal_raw_input_only = True
    is_attention_free = True
    is_pooling_model = True

    def __init__(
        self,
        config: EncoderConfig | None = None,
        num_frames: int = 16,
        stride: int = 8,
        metrics: JWMSPMetrics | None = None,
    ):
        super().__init__()
        self.config = config or EncoderConfig()
        self.metrics = metrics  # JWMSP metrics collector for tracing

        # Preprocessing components (per GStreamer architecture)
        self.frame_buffer = FrameBuffer(num_frames=num_frames, stride=stride)
        self.action_buffer = ActionBuffer(capacity=1000)
        self.frame_buffer.set_action_buffer(self.action_buffer)
        self.tubelet_processor = TubeletProcessor.for_vjepa(
            normalize=self.config.normalize_in_stage
        )

        # Patch embeddings for different profiles
        self.tubelet_embed = TubeletEmbedding(
            in_channels=self.config.in_channels,
            embed_dim=self.config.embed_dim,
            patch_size=self.config.patch_size,
        )

        self.patch_embed = PatchEmbedding(
            in_channels=self.config.in_channels,
            embed_dim=self.config.embed_dim,
            patch_size=self.config.patch_size[1:],  # (h, w) only
        )

        # Positional embedding
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.config.num_patches + 1, self.config.embed_dim)
        )

        # CLS token
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, self.config.embed_dim)
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=self.config.embed_dim,
                num_heads=self.config.num_heads,
                mlp_ratio=self.config.mlp_ratio,
                dropout=self.config.dropout,
                attention_dropout=self.config.attention_dropout,
                use_flash_attention=self.config.use_flash_attention,
            )
            for _ in range(self.config.num_layers)
        ])

        # Final normalization
        self.norm = nn.LayerNorm(self.config.embed_dim)

        # Pooler
        self.pooler = IdentityPooler()

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights."""
        # Initialize positional embeddings
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Initialize other parameters
        self.apply(self._init_module_weights)

    def _init_module_weights(self, module: nn.Module):
        """Initialize weights for a single module."""
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.Conv2d, nn.Conv3d)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | dict | None:
        """Forward pass.

        Supports two modes:
        1. Streaming mode: Receives individual frames from GStreamer callback,
           accumulates in FrameBuffer, returns latents when clip is ready
        2. Batch mode: Receives pre-accumulated tubelets, encodes directly

        Args:
            input_ids: Ignored (raw input mode)
            positions: Ignored (raw input mode)
            intermediate_tensors: For pipeline parallelism
            inputs_embeds: Pre-computed embeddings (optional)
            **kwargs: Streaming: 'tensor', 'pts_ns', 'action_meta'
                      Batch: 'tubelets' or 'patches' and 'profile'

        Returns:
            Streaming mode: dict with 'latents' and 'actions', or None if still accumulating
            Batch mode: Latent representations of shape (B, num_patches+1, embed_dim)
        """
        # Check for streaming mode (frame-by-frame from GStreamer)
        tensor = kwargs.get("tensor")
        if tensor is not None:
            return self._forward_streaming(
                tensor=tensor,
                pts_ns=kwargs.get("pts_ns"),
                action_meta=kwargs.get("action_meta"),
            )

        # Batch mode (pre-accumulated data)
        profile = kwargs.get("profile", "vjepa")

        # JWMSP: input_preprocess span - embedding tubelets/patches
        with jwmsp_span(
            "input_preprocess",
            attributes={"profile": profile, "batch_mode": True},
            metrics=self.metrics,
        ) as span:
            if inputs_embeds is not None:
                x = inputs_embeds
            elif profile == "vjepa":
                tubelets = kwargs.get("tubelets")
                if tubelets is None:
                    raise ValueError("tubelets required for vjepa profile")
                # tubelets: (B, C, T, H, W) or (N, C, t, h, w)
                if tubelets.dim() == 5 and tubelets.shape[2] > 2:
                    # Full clip: (B, C, T, H, W) - process through TubeletProcessor
                    x = self.tubelet_embed(tubelets)
                else:
                    # Pre-patchified tubelets
                    x = self.tubelet_embed(tubelets)
            elif profile == "clip":
                patches = kwargs.get("patches")
                if patches is None:
                    raise ValueError("patches required for clip profile")
                # patches: (B, C, H, W)
                x = self.patch_embed(patches)
            else:
                raise ValueError(f"Unknown profile: {profile}")

            B = x.shape[0]

            # Add CLS token
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)

            # Add positional embedding
            x = x + self.pos_embed[:, :x.shape[1], :]

            span.set_attribute("num_patches", x.shape[1])
            span.set_attribute("batch_size", B)

        # JWMSP: jepa_encode span - ViT transformer
        with jwmsp_span(
            "jepa_encode",
            attributes={
                "num_layers": len(self.blocks),
                "embed_dim": self.config.embed_dim,
            },
            metrics=self.metrics,
        ) as span:
            # Apply transformer blocks
            for block in self.blocks:
                x = block(x)

            # Final normalization
            x = self.norm(x)

            # Pool
            x = self.pooler(x)

            span.set_attribute("output_shape", list(x.shape))

        return x

    def get_output_dim(self) -> int:
        """Get output embedding dimension."""
        return self.config.embed_dim

    def _forward_streaming(
        self,
        tensor: torch.Tensor,
        pts_ns: int | None = None,
        action_meta: dict | None = None,
    ) -> dict | None:
        """Process frame in streaming mode.

        Called by GStreamer callback via OmniConnector.
        Accumulates frames in FrameBuffer, returns latents when clip is ready.

        JWMSP spans recorded:
        - input_preprocess: Time for frame reshape and tubelet embedding
        - jepa_encode: Time for ViT transformer blocks

        Args:
            tensor: Frame tensor (C, H, W)
            pts_ns: Presentation timestamp in nanoseconds (NTP-synced)
            action_meta: Low-frequency action metadata attached to frame

        Returns:
            dict with 'latents' and 'actions' if clip ready, None otherwise
        """
        # Add frame to buffer
        self.frame_buffer.add_frame(tensor, pts_ns, action_meta)

        # Check if we have enough frames
        if not self.frame_buffer.ready():
            return None  # Still accumulating

        # Consume clip and actions
        frames, actions = self.frame_buffer.consume()

        # JWMSP: input_preprocess span - patchify and normalize
        with jwmsp_span(
            "input_preprocess",
            attributes={"num_frames": frames.shape[0]},
            metrics=self.metrics,
        ) as span:
            # frames shape: (T, C, H, W)
            # Need to convert to (B, C, T, H, W) for tubelet embedding
            frames = frames.permute(1, 0, 2, 3).unsqueeze(0)  # (1, C, T, H, W)

            # Process through tubelet processor (patchify + normalize)
            # Note: For now we skip this and go directly to embedding
            # In production, would be: frames = self.tubelet_processor(frames)

            # Embed tubelets
            x = self.tubelet_embed(frames)

            B = x.shape[0]

            # Add CLS token
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)

            # Add positional embedding
            x = x + self.pos_embed[:, :x.shape[1], :]

            span.set_attribute("num_patches", x.shape[1])

        # JWMSP: jepa_encode span - ViT transformer
        with jwmsp_span(
            "jepa_encode",
            attributes={
                "num_layers": len(self.blocks),
                "embed_dim": self.config.embed_dim,
            },
            metrics=self.metrics,
        ) as span:
            # Apply transformer blocks
            for block in self.blocks:
                x = block(x)

            # Final normalization
            x = self.norm(x)

            # Pool
            latents = self.pooler(x)

            span.set_attribute("latents_shape", list(latents.shape))

        return {"latents": latents, "actions": actions}

    def reset(self) -> None:
        """Reset encoder state for new session."""
        self.frame_buffer.clear()
        self.action_buffer.clear()

    def set_metrics(self, metrics: JWMSPMetrics) -> None:
        """Set JWMSP metrics collector for tracing.

        Args:
            metrics: JWMSPMetrics instance to record spans to.
        """
        self.metrics = metrics

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        config: EncoderConfig | None = None,
        num_frames: int = 16,
        stride: int = 8,
        metrics: JWMSPMetrics | None = None,
    ) -> VJepaEncoder:
        """Load encoder from pretrained weights.

        Args:
            model_path: Path to checkpoint or HuggingFace model ID
            config: Optional config override
            num_frames: Frames per clip
            stride: Frame advance between clips
            metrics: Optional JWMSP metrics collector for tracing

        Returns:
            Initialized VJepaEncoder
        """
        # Placeholder for weight loading
        # In production, this would load from:
        # - facebook/vjepa2-vitl-fpc16-256-ssv2
        # - Local checkpoint
        model = cls(config, num_frames=num_frames, stride=stride, metrics=metrics)
        return model
