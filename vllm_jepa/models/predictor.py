# vllm_jepa/models/predictor.py
"""V-JEPA Predictor stage (Stage 1).

This module implements the VJepaPredictor for Stage 1 of the V-JEPA pipeline.
It takes latents from the encoder and action tensor to produce predictions.

Architecture (per the GStreamer design):
    Stage 0 → SharedMemoryConnector → Stage 1 (this module)
                                       ├── Action injection (from ActionBuffer, NTP-synced)
                                       ├── Predictor transformer
                                       ├── AttentionPooler
                                       └── ClassificationHead

Key design decisions:
- IsAttentionFree: Bypasses KV-cache scheduling
- Action conditioning: Injects NTP-synchronized action tensor for world model prediction
- Pooling: AttentionPooler for global representation
- Classification head: For action recognition (Kinetics-400, SSv2)

Input sources (per pipeline config):
- Source 0: Context latents from encoder (via SharedMemoryConnector)
- Source -1: Action tensor from request (zeros for PoC)
              In production, this comes from ActionBuffer with NTP timestamp alignment

Note on action alignment:
    Actions are synchronized to frames via NTP timestamps in the ActionBuffer.
    The encoder yields actions aligned to each frame's PTS, which are then
    aggregated (mean/last) for the predictor's single action input.

JWMSP Tracing:
    When metrics is provided, the predictor records:
    - jepa_predict: Time for predictor transformer blocks
    - jepa_pool: Time for attention pooling
    - output_postprocess: Time for classification head
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_jepa.tracing import JWMSPMetrics, jwmsp_span

if TYPE_CHECKING:
    pass


@dataclass
class PredictorConfig:
    """Configuration for VJepaPredictor."""
    # Model architecture
    embed_dim: int = 1024
    num_heads: int = 16
    num_layers: int = 6  # Predictor is typically shallower than encoder
    mlp_ratio: float = 4.0

    # Action conditioning
    action_dim: int = 7  # Robot arm action dimensions
    action_embed_dim: int = 256

    # Output
    num_classes: int = 400  # Kinetics-400 classes
    dropout: float = 0.0

    # Pooling
    pooler_type: str = "attention"  # "attention", "mean", "cls"


class ActionEmbedding(nn.Module):
    """Embeds action vectors for conditioning.

    Projects action tensor into embedding space and optionally
    broadcasts to match sequence length.
    """

    def __init__(
        self,
        action_dim: int,
        embed_dim: int,
        hidden_dim: int | None = None,
    ):
        super().__init__()
        hidden_dim = hidden_dim or embed_dim

        self.proj = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(
        self,
        action: torch.Tensor,
        seq_len: int | None = None,
    ) -> torch.Tensor:
        """Embed action vector.

        Args:
            action: Action tensor of shape (B, action_dim)
            seq_len: If provided, broadcast to (B, seq_len, embed_dim)

        Returns:
            Action embedding of shape (B, embed_dim) or (B, seq_len, embed_dim)
        """
        x = self.proj(action)  # (B, embed_dim)

        if seq_len is not None:
            x = x.unsqueeze(1).expand(-1, seq_len, -1)

        return x


class TransformerBlock(nn.Module):
    """Transformer block with pre-norm architecture."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=dropout,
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

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with optional cross-attention.

        Args:
            x: Query tensor of shape (B, L, D)
            context: Key/value tensor for cross-attention (optional)

        Returns:
            Output tensor of shape (B, L, D)
        """
        # Self-attention or cross-attention
        normed = self.norm1(x)
        if context is not None:
            attn_out, _ = self.attn(normed, context, context)
        else:
            attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out

        # MLP
        x = x + self.mlp(self.norm2(x))

        return x


class AttentionPooler(nn.Module):
    """Attention-based pooling over sequence dimension.

    Uses a learnable query to attend over the sequence and
    produce a single global representation.
    """

    def __init__(self, embed_dim: int, num_heads: int = 8):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)

        nn.init.trunc_normal_(self.query, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool sequence to single vector.

        Args:
            x: Input tensor of shape (B, L, D)

        Returns:
            Pooled tensor of shape (B, D)
        """
        B = x.shape[0]
        query = self.query.expand(B, -1, -1)

        pooled, _ = self.attn(query, x, x)
        pooled = self.norm(pooled)

        return pooled.squeeze(1)


class MeanPooler(nn.Module):
    """Simple mean pooling over sequence dimension."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool sequence to single vector via mean.

        Args:
            x: Input tensor of shape (B, L, D)

        Returns:
            Pooled tensor of shape (B, D)
        """
        return x.mean(dim=1)


class CLSPooler(nn.Module):
    """Extract CLS token as pooled representation."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract CLS token (first position).

        Args:
            x: Input tensor of shape (B, L, D)

        Returns:
            CLS token of shape (B, D)
        """
        return x[:, 0]


class ClassificationHead(nn.Module):
    """Classification head for action recognition."""

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits.

        Args:
            x: Pooled representation of shape (B, D)

        Returns:
            Logits of shape (B, num_classes)
        """
        x = self.dropout(x)
        return self.fc(x)


@dataclass
class PredictionOutput:
    """Output from VJepaPredictor."""
    logits: torch.Tensor  # (B, num_classes)
    pooled: torch.Tensor  # (B, embed_dim)
    predicted: torch.Tensor | None = None  # (B, L, embed_dim) - predicted latents


class VJepaPredictor(nn.Module):
    """V-JEPA Predictor with action conditioning (Stage 1).

    Implements IsAttentionFree protocol to bypass KV-cache scheduling.
    Takes encoder latents and action tensor to produce predictions.

    Input sources (pipeline config):
        - Source 0: Context latents from encoder
        - Source -1: Action tensor from request

    Attributes:
        supports_multimodal_raw_input_only: Accept raw tensors, not tokens
        is_attention_free: No KV-cache needed

    Usage:
        predictor = VJepaPredictor(config)
        output = predictor(latents=latents, action=action)
    """

    # vLLM protocol markers
    supports_multimodal_raw_input_only = True
    is_attention_free = True

    def __init__(
        self,
        config: PredictorConfig | None = None,
        metrics: JWMSPMetrics | None = None,
    ):
        super().__init__()
        self.config = config or PredictorConfig()
        self.metrics = metrics  # JWMSP metrics collector for tracing

        # Action embedding
        self.action_embed = ActionEmbedding(
            action_dim=self.config.action_dim,
            embed_dim=self.config.action_embed_dim,
        )

        # Action projection to match latent dimension
        self.action_proj = nn.Linear(
            self.config.action_embed_dim,
            self.config.embed_dim,
        )

        # Predictor transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=self.config.embed_dim,
                num_heads=self.config.num_heads,
                mlp_ratio=self.config.mlp_ratio,
                dropout=self.config.dropout,
            )
            for _ in range(self.config.num_layers)
        ])

        # Final normalization
        self.norm = nn.LayerNorm(self.config.embed_dim)

        # Pooler
        if self.config.pooler_type == "attention":
            self.pooler = AttentionPooler(
                self.config.embed_dim,
                num_heads=self.config.num_heads,
            )
        elif self.config.pooler_type == "mean":
            self.pooler = MeanPooler()
        elif self.config.pooler_type == "cls":
            self.pooler = CLSPooler()
        else:
            raise ValueError(f"Unknown pooler type: {self.config.pooler_type}")

        # Classification head
        self.head = ClassificationHead(
            embed_dim=self.config.embed_dim,
            num_classes=self.config.num_classes,
            dropout=self.config.dropout,
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights."""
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

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> PredictionOutput:
        """Forward pass.

        Args:
            input_ids: Ignored (raw input mode)
            positions: Ignored (raw input mode)
            intermediate_tensors: For pipeline parallelism
            inputs_embeds: Pre-computed embeddings (optional)
            **kwargs: Must contain 'latents' and optionally 'action' or 'actions'

        Returns:
            PredictionOutput with logits, pooled representation, and optionally
            predicted latents.

        Note:
            Actions can be provided as:
            - 'action': Single action tensor (B, action_dim)
            - 'actions': Per-frame actions from encoder (T, action_dim)
                         These are aggregated to a single action per batch
        """
        latents = kwargs.get("latents")
        action = kwargs.get("action")
        actions = kwargs.get("actions")  # Per-frame actions from encoder

        if latents is None:
            raise ValueError("latents required for predictor")

        B, L, D = latents.shape

        # Handle per-frame actions from encoder (NTP-synchronized)
        if actions is not None and action is None:
            # Aggregate per-frame actions to single action
            # Default: use mean across frames
            if actions.dim() == 2:
                # (T, action_dim) -> (action_dim,) -> (1, action_dim)
                action = actions.mean(dim=0, keepdim=True)
                if B > 1:
                    action = action.expand(B, -1)
            elif actions.dim() == 3:
                # (B, T, action_dim) -> (B, action_dim)
                action = actions.mean(dim=1)

        # Default action to zeros if not provided (PoC behavior)
        if action is None:
            action = torch.zeros(
                B,
                self.config.action_dim,
                device=latents.device,
                dtype=latents.dtype,
            )

        # Embed and project action
        action_emb = self.action_embed(action)  # (B, action_embed_dim)
        action_proj = self.action_proj(action_emb)  # (B, embed_dim)

        # Condition latents with action (additive)
        # Broadcast action to all positions
        x = latents + action_proj.unsqueeze(1)

        # JWMSP: jepa_predict span - predictor transformer blocks
        with jwmsp_span(
            "jepa_predict",
            attributes={
                "num_layers": len(self.blocks),
                "embed_dim": self.config.embed_dim,
                "sequence_length": x.shape[1],
            },
            metrics=self.metrics,
        ) as span:
            # Apply predictor transformer blocks
            for block in self.blocks:
                x = block(x)

            # Final normalization
            predicted = self.norm(x)

            span.set_attribute("predicted_shape", list(predicted.shape))

        # JWMSP: jepa_pool span - attention pooling
        with jwmsp_span(
            "jepa_pool",
            attributes={"pooler_type": self.config.pooler_type},
            metrics=self.metrics,
        ) as span:
            # Pool to single vector
            pooled = self.pooler(predicted)
            span.set_attribute("pooled_shape", list(pooled.shape))

        # JWMSP: output_postprocess span - classification head
        with jwmsp_span(
            "output_postprocess",
            attributes={"num_classes": self.config.num_classes},
            metrics=self.metrics,
        ) as span:
            # Classification
            logits = self.head(pooled)
            span.set_attribute("logits_shape", list(logits.shape))

        return PredictionOutput(
            logits=logits,
            pooled=pooled,
            predicted=predicted,
        )

    def get_output_dim(self) -> int:
        """Get output embedding dimension."""
        return self.config.embed_dim

    def get_num_classes(self) -> int:
        """Get number of output classes."""
        return self.config.num_classes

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
        config: PredictorConfig | None = None,
        metrics: JWMSPMetrics | None = None,
    ) -> VJepaPredictor:
        """Load predictor from pretrained weights.

        Args:
            model_path: Path to checkpoint or HuggingFace model ID
            config: Optional config override
            metrics: Optional JWMSP metrics collector for tracing

        Returns:
            Initialized VJepaPredictor
        """
        # Placeholder for weight loading
        model = cls(config, metrics=metrics)
        return model
