"""Shared type definitions for vllm-jepa plugin."""

from dataclasses import dataclass
from typing import Literal
import torch


@dataclass
class VideoInput:
    """Input for VisionIOProcessor."""
    source: str
    source_type: Literal["path", "url", "bytes"]
    stride: int = 8
    num_frames: int = 16


@dataclass
class TubeletBatch:
    """Output from VisionIOProcessor."""
    tubelets: torch.Tensor  # (B, N, C, T, H, W)
    profile: str
    frame_indices: list[int]
