# vllm_jepa/models/tubelet.py
"""
TubeletProcessor for V-JEPA preprocessing.

This module handles the conversion of video frames to tubelets (3D patches)
for V-JEPA encoding. The patchification creates spatio-temporal tubelets
that capture local motion patterns.

Architecture:
    Frames (T, C, H, W) → Normalize → Patchify → Tubelets (N, C, t, h, w)

Note:
    If GPU-accelerated normalization is enabled in GStreamer (via GL shader),
    the normalization step can be skipped here. In that case, frames arrive
    already normalized and this module only handles patchification.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class TubeletConfig:
    """Configuration for tubelet extraction."""
    temporal_size: int = 2      # Frames per tubelet
    spatial_size: tuple[int, int] = (16, 16)  # (height, width) per tubelet
    normalize: bool = True      # Apply normalization (skip if done in GStreamer)
    mean: tuple[float, ...] = (0.485, 0.456, 0.406)  # ImageNet mean
    std: tuple[float, ...] = (0.229, 0.224, 0.225)   # ImageNet std


class TubeletProcessor(nn.Module):
    """
    Patchify frames into tubelets and optionally normalize for V-JEPA.

    This processor converts video frames into 3D tubelets suitable for
    the V-JEPA encoder's tubelet embedding layer.

    Args:
        config: Tubelet extraction configuration

    Input:
        frames: Tensor of shape (T, C, H, W) where T is number of frames

    Output:
        tubelets: Tensor of shape (N, C, t, h, w) where:
            N = (T/t) * (H/h) * (W/w) is the number of tubelets
            t, h, w are the tubelet dimensions from config

    Example:
        >>> processor = TubeletProcessor()
        >>> frames = torch.randn(16, 3, 256, 256)  # 16 frames, 256x256
        >>> tubelets = processor(frames)
        >>> tubelets.shape
        torch.Size([4096, 3, 2, 16, 16])  # 8*16*16 = 2048 tubelets
    """

    def __init__(self, config: TubeletConfig | None = None):
        super().__init__()
        self.config = config or TubeletConfig()

        # Pre-compute normalization tensors
        if self.config.normalize:
            self.register_buffer(
                "mean",
                torch.tensor(self.config.mean).view(1, 3, 1, 1),
            )
            self.register_buffer(
                "std",
                torch.tensor(self.config.std).view(1, 3, 1, 1),
            )

    def normalize_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Normalize frames using ImageNet statistics.

        Args:
            frames: Tensor of shape (T, C, H, W), uint8 or float

        Returns:
            Normalized tensor of shape (T, C, H, W), float32
        """
        # Convert to float if needed
        if frames.dtype == torch.uint8:
            frames = frames.float() / 255.0
        elif frames.dtype != torch.float32:
            frames = frames.float()

        # Normalize
        frames = (frames - self.mean.to(frames.device)) / self.std.to(frames.device)
        return frames

    def patchify(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Convert frames to tubelets (3D patches).

        Args:
            frames: Tensor of shape (T, C, H, W)

        Returns:
            Tubelets of shape (N, C, t, h, w)
        """
        T, C, H, W = frames.shape
        t = self.config.temporal_size
        h, w = self.config.spatial_size

        # Validate dimensions are divisible
        if T % t != 0:
            raise ValueError(
                f"Number of frames ({T}) must be divisible by "
                f"temporal_size ({t})"
            )
        if H % h != 0 or W % w != 0:
            raise ValueError(
                f"Frame dimensions (H={H}, W={W}) must be divisible by "
                f"spatial_size (h={h}, w={w})"
            )

        num_t = T // t
        num_h = H // h
        num_w = W // w

        # Reshape: (T, C, H, W) → (T//t, t, C, H//h, h, W//w, w)
        tubelets = frames.view(num_t, t, C, num_h, h, num_w, w)

        # Permute: → (T//t, H//h, W//w, C, t, h, w)
        tubelets = tubelets.permute(0, 3, 5, 2, 1, 4, 6)

        # Flatten spatial grid: → (N, C, t, h, w)
        tubelets = tubelets.reshape(num_t * num_h * num_w, C, t, h, w)

        return tubelets

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Process frames into tubelets.

        Args:
            frames: Tensor of shape (T, C, H, W)

        Returns:
            Tubelets of shape (N, C, t, h, w)
        """
        # Normalize if enabled
        if self.config.normalize:
            frames = self.normalize_frames(frames)

        # Patchify
        tubelets = self.patchify(frames)

        return tubelets

    @classmethod
    def for_vjepa(cls, normalize: bool = True) -> "TubeletProcessor":
        """Create processor with V-JEPA defaults."""
        return cls(TubeletConfig(
            temporal_size=2,
            spatial_size=(16, 16),
            normalize=normalize,
        ))


class TubeletEmbedding(nn.Module):
    """
    Embedding layer for tubelets.

    Projects tubelet patches into the encoder's hidden dimension
    using a 3D convolution.

    Args:
        embed_dim: Output embedding dimension
        tubelet_size: (temporal, height, width) tuple
        in_channels: Number of input channels (default: 3 for RGB)
    """

    def __init__(
        self,
        embed_dim: int = 1024,
        tubelet_size: tuple[int, int, int] = (2, 16, 16),
        in_channels: int = 3,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.tubelet_size = tubelet_size

        # 3D convolution for tubelet projection
        self.proj = nn.Conv3d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=tubelet_size,
            stride=tubelet_size,
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Embed frames into tubelet tokens.

        Args:
            frames: Tensor of shape (B, C, T, H, W)

        Returns:
            Embeddings of shape (B, N, embed_dim) where N is number of tubelets
        """
        # Project via 3D conv
        x = self.proj(frames)  # (B, embed_dim, T', H', W')

        # Flatten spatial dims
        B, E, T, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, T*H*W, embed_dim)

        return x
