# vllm_jepa/io_processor/action_extractor.py
"""Action embedding extraction from BIC payloads.

Supports the 2-AC (Two-Action Conditioning) pattern where action vectors
are embedded in video frame payloads. The BICHeader specifies:
- action_dim: Number of action dimensions (e.g., 7 for robot arm)
- action_offset: Byte offset in payload where action tensor starts

Payload layout for 2-AC:
    [video_data (action_offset bytes)][action_tensor (action_dim * 4 bytes)]

Action tensor is stored as float32 little-endian.
"""
from __future__ import annotations

import struct
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_jepa.ingest.core import BICHeader

# Size of float32 in bytes
FLOAT32_SIZE = 4


class ActionExtractionError(ValueError):
    """Raised when action extraction fails."""
    pass


def extract_action(
    header: BICHeader,
    payload: bytes | memoryview,
    device: torch.device | str = "cpu",
) -> torch.Tensor | None:
    """Extract action tensor from BIC payload.

    Args:
        header: BIC header with action_dim and action_offset fields.
        payload: Raw payload bytes containing video + action data.
        device: Target device for the tensor.

    Returns:
        Action tensor of shape (action_dim,) or None if no action embedded.

    Raises:
        ActionExtractionError: If payload is too short or malformed.
    """
    if not header.has_embedded_action():
        return None

    action_dim = header.action_dim
    action_offset = header.action_offset

    # Validate payload size
    expected_size = action_offset + action_dim * FLOAT32_SIZE
    if len(payload) < expected_size:
        raise ActionExtractionError(
            f"Payload too short for action extraction: "
            f"have {len(payload)} bytes, need {expected_size} "
            f"(offset={action_offset}, dim={action_dim})"
        )

    # Extract action bytes
    action_start = action_offset
    action_end = action_offset + action_dim * FLOAT32_SIZE

    if isinstance(payload, memoryview):
        action_bytes = bytes(payload[action_start:action_end])
    else:
        action_bytes = payload[action_start:action_end]

    # Unpack as float32 little-endian
    action_values = struct.unpack(f"<{action_dim}f", action_bytes)

    # Convert to tensor
    return torch.tensor(action_values, dtype=torch.float32, device=device)


def extract_video_payload(
    header: BICHeader,
    payload: bytes | memoryview,
) -> memoryview:
    """Extract video-only portion of payload (excluding action).

    Args:
        header: BIC header with optional action_offset.
        payload: Raw payload bytes.

    Returns:
        Memoryview of video data only.
    """
    if not header.has_embedded_action():
        # No action embedded - entire payload is video
        if isinstance(payload, memoryview):
            return payload
        return memoryview(payload)

    # Video is everything before action_offset
    video_end = header.action_offset
    if isinstance(payload, memoryview):
        return payload[:video_end]
    return memoryview(payload)[:video_end]


def encode_action_payload(
    video_data: bytes,
    action: torch.Tensor,
) -> tuple[bytes, int, int]:
    """Encode video data with embedded action tensor.

    Args:
        video_data: Raw video bytes.
        action: Action tensor of shape (action_dim,).

    Returns:
        Tuple of (combined_payload, action_offset, action_dim).

    Example:
        payload, offset, dim = encode_action_payload(video_bytes, action_tensor)
        header = BICHeader(..., action_dim=dim, action_offset=offset)
        frame = encode_bic_frame(header, payload)
    """
    action_dim = action.shape[0]
    action_offset = len(video_data)

    # Convert action to float32 little-endian bytes
    action_cpu = action.detach().cpu().float()
    action_bytes = struct.pack(f"<{action_dim}f", *action_cpu.tolist())

    combined = video_data + action_bytes
    return combined, action_offset, action_dim


class ActionBuffer:
    """Buffer for accumulating action tensors aligned with video frames.

    Useful when action data arrives separately from video frames
    and needs to be matched by timestamp.
    """

    def __init__(self, tolerance_us: int = 1000):
        """Initialize action buffer.

        Args:
            tolerance_us: Timestamp tolerance for matching actions to frames.
        """
        self.tolerance_us = tolerance_us
        # timestamp_bucket -> action tensor
        self._actions: dict[int, torch.Tensor] = {}

    def add_action(
        self,
        timestamp_us: int,
        action: torch.Tensor,
    ) -> None:
        """Add an action tensor for a timestamp."""
        bucket = timestamp_us // self.tolerance_us
        self._actions[bucket] = action

    def get_action(
        self,
        timestamp_us: int,
    ) -> torch.Tensor | None:
        """Get action for a timestamp, removing it from buffer."""
        bucket = timestamp_us // self.tolerance_us
        return self._actions.pop(bucket, None)

    def get_or_zeros(
        self,
        timestamp_us: int,
        action_dim: int,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Get action for timestamp, or return zeros if not found.

        This is the typical pattern for inference where missing actions
        default to zeros (no-op action).
        """
        action = self.get_action(timestamp_us)
        if action is not None:
            return action
        return torch.zeros(action_dim, dtype=torch.float32, device=device)

    def cleanup_before(self, timestamp_us: int) -> int:
        """Remove actions older than timestamp.

        Returns number of removed actions.
        """
        bucket = timestamp_us // self.tolerance_us
        stale = [b for b in self._actions if b < bucket]
        for b in stale:
            del self._actions[b]
        return len(stale)

    def reset(self) -> None:
        """Clear all buffered actions."""
        self._actions.clear()

    @property
    def pending_count(self) -> int:
        """Number of pending actions."""
        return len(self._actions)
