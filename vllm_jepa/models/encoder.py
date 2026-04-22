# vllm_jepa/models/encoder.py
"""V-JEPA Encoder stage (Stage 0).

This module implements the VJepaEncoder for Stage 0 of the V-JEPA pipeline.
It processes tubelets from VisionIOProcessor into latent representations.

Key design decisions:
- IsAttentionFree: Bypasses KV-cache scheduling (no autoregressive decoding)
- SupportsMultiModal: Accepts raw tubelet input (not tokenized)
- Profile-aware: Supports V-JEPA (3D tubelets) and CLIP (2D patches) profiles
- Variable input channels: Supports stacked sensors (stereo: 6ch, quad: 12ch)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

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
    Processes tubelets from VisionIOProcessor into latent representations.

    Attributes:
        supports_multimodal_raw_input_only: Accept raw tubelets, not tokens
        is_attention_free: No KV-cache needed
        is_pooling_model: Outputs pooled representations

    Usage:
        encoder = VJepaEncoder(config)
        latents = encoder(tubelets=tubelets, profile="vjepa")
    """

    # vLLM protocol markers
    supports_multimodal_raw_input_only = True
    is_attention_free = True
    is_pooling_model = True

    def __init__(self, config: EncoderConfig | None = None):
        super().__init__()
        self.config = config or EncoderConfig()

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
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: Ignored (raw input mode)
            positions: Ignored (raw input mode)
            intermediate_tensors: For pipeline parallelism
            inputs_embeds: Pre-computed embeddings (optional)
            **kwargs: Must contain 'tubelets' or 'patches' and 'profile'

        Returns:
            Latent representations of shape (B, num_patches+1, embed_dim)
        """
        profile = kwargs.get("profile", "vjepa")

        if inputs_embeds is not None:
            x = inputs_embeds
        elif profile == "vjepa":
            tubelets = kwargs.get("tubelets")
            if tubelets is None:
                raise ValueError("tubelets required for vjepa profile")
            # tubelets: (B, C, T, H, W)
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

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final normalization
        x = self.norm(x)

        # Pool
        x = self.pooler(x)

        return x

    def get_output_dim(self) -> int:
        """Get output embedding dimension."""
        return self.config.embed_dim

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        config: EncoderConfig | None = None,
    ) -> VJepaEncoder:
        """Load encoder from pretrained weights.

        Args:
            model_path: Path to checkpoint or HuggingFace model ID
            config: Optional config override

        Returns:
            Initialized VJepaEncoder
        """
        # Placeholder for weight loading
        # In production, this would load from:
        # - facebook/vjepa2-vitl-fpc16-256-ssv2
        # - Local checkpoint
        model = cls(config)
        return model
