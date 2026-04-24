# vllm_jepa/io_processor/frame_buffer.py
"""
GPU-resident frame accumulator with NTP-aware stride handling.

This module provides frame buffering for V-JEPA clip extraction with:
- Stride-based overlapping clip yield
- NTP timestamp tracking for action synchronization
- Integration with ActionBuffer for high-frequency action lookup
"""
from __future__ import annotations

from collections import deque
from typing import Any

import torch


class FrameBuffer:
    """
    GPU-resident frame accumulator with stride-based clip yield.

    Accumulates frames with timestamps and yields overlapping clips
    for V-JEPA encoding. The stride parameter controls how many frames
    are advanced between clips (enabling temporal overlap).

    Key features:
    - NTP timestamp tracking for action synchronization
    - Stride-based advance for temporal overlap
    - Integration with ActionBuffer for action lookup

    Args:
        num_frames: Number of frames per clip (default: 16)
        stride: Number of frames to advance between clips (default: 8)

    Note:
        The stride must be configured consistently with the async_chunk
        processor to prevent "temporal tearing" in predictions. Use the
        global.stride parameter in pipeline.yaml.
    """

    def __init__(self, num_frames: int = 16, stride: int = 8):
        self.num_frames = num_frames
        self.stride = stride
        # Store (tensor, pts_ns) tuples
        self._frames: deque[tuple[torch.Tensor, int]] = deque()
        # Optional action buffer for high-frequency actions
        self._action_buffer: ActionBuffer | None = None

    @property
    def frame_count(self) -> int:
        """Number of frames currently in buffer."""
        return len(self._frames)

    def set_action_buffer(self, action_buffer: ActionBuffer) -> None:
        """Attach an ActionBuffer for timestamp-based action lookup."""
        self._action_buffer = action_buffer

    def add_frame(
        self,
        frame: torch.Tensor,
        pts_ns: int | None = None,
        action_meta: dict | None = None,
    ) -> None:
        """
        Add a frame to the buffer.

        Args:
            frame: Frame tensor (C, H, W)
            pts_ns: Presentation timestamp in nanoseconds (NTP-synced if available)
            action_meta: Low-frequency action metadata attached to frame
        """
        # Use monotonic timestamp if not provided
        if pts_ns is None:
            import time
            pts_ns = time.time_ns()

        self._frames.append((frame, pts_ns))

        # Add low-frequency action to action buffer if present
        if action_meta is not None and self._action_buffer is not None:
            action_tensor = action_meta.get("action")
            if action_tensor is not None:
                self._action_buffer.add(pts_ns, action_tensor)

    def ready(self) -> bool:
        """Check if enough frames are available for one clip."""
        return len(self._frames) >= self.num_frames

    def consume(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Consume a clip from the buffer.

        Returns a clip of num_frames frames and advances the buffer by stride.

        Returns:
            Tuple of (clip_tensor, actions_tensor)
            - clip_tensor: (T, C, H, W) tensor of frames
            - actions_tensor: (T, action_dim) tensor of synchronized actions,
                              or None if no action buffer attached

        Raises:
            ValueError: If not enough frames are available
        """
        if not self.ready():
            raise ValueError(f"Not enough frames: {len(self._frames)} < {self.num_frames}")

        # Extract clip frames and timestamps
        clip_frames = [self._frames[i][0] for i in range(self.num_frames)]
        clip_pts = [self._frames[i][1] for i in range(self.num_frames)]

        # Stack frames into clip tensor
        clip = torch.stack(clip_frames, dim=0)

        # Get synchronized actions if action buffer available
        actions = None
        if self._action_buffer is not None:
            actions = self._action_buffer.get_for_frames(clip_pts)

        # Advance by stride
        for _ in range(self.stride):
            self._frames.popleft()

        return clip, actions

    def flush(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """
        Flush remaining frames as a final clip.

        If fewer than num_frames remain, the last frame is repeated
        to pad the clip.

        Returns:
            Tuple of (clip_tensor, actions_tensor) or (None, None) if empty
        """
        if not self._frames:
            return None, None

        remaining_frames = list(self._frames)
        remaining_pts = [f[1] for f in remaining_frames]

        # Pad by repeating last frame if needed
        while len(remaining_frames) < self.num_frames:
            remaining_frames.append(remaining_frames[-1])
            remaining_pts.append(remaining_pts[-1])

        clip = torch.stack([f[0] for f in remaining_frames[:self.num_frames]], dim=0)

        # Get synchronized actions
        actions = None
        if self._action_buffer is not None:
            actions = self._action_buffer.get_for_frames(remaining_pts[:self.num_frames])

        self._frames.clear()
        return clip, actions

    def clear(self) -> None:
        """Clear all frames from buffer."""
        self._frames.clear()

    @property
    def timestamps(self) -> list[int]:
        """Get timestamps of all buffered frames."""
        return [f[1] for f in self._frames]


class ActionBuffer:
    """
    Ring buffer for high-frequency actions with NTP timestamp lookup.

    Stores timestamped action tensors and provides efficient lookup
    for frame-synchronized action retrieval.

    Actions are matched to frames using nearest-timestamp lookup
    within a configurable tolerance window.

    Args:
        capacity: Maximum number of actions to store (default: 1000)
        tolerance_ns: Timestamp tolerance in nanoseconds (default: 1ms)
    """

    def __init__(self, capacity: int = 1000, tolerance_ns: int = 1_000_000):
        self.capacity = capacity
        self.tolerance_ns = tolerance_ns
        self.buffer: deque[tuple[int, torch.Tensor]] = deque(maxlen=capacity)

    @property
    def size(self) -> int:
        """Number of actions currently in buffer."""
        return len(self.buffer)

    def add(self, timestamp_ns: int, action: torch.Tensor) -> None:
        """
        Add action with NTP timestamp.

        Args:
            timestamp_ns: Action timestamp in nanoseconds
            action: Action tensor
        """
        self.buffer.append((timestamp_ns, action))

    def get_for_frames(
        self,
        frame_pts: list[int],
        tolerance_ns: int | None = None,
    ) -> torch.Tensor:
        """
        Get actions closest to each frame PTS.

        For each frame timestamp, finds the action with the closest
        timestamp within tolerance. If no action is within tolerance,
        returns zero action.

        Args:
            frame_pts: List of frame timestamps in nanoseconds
            tolerance_ns: Override default tolerance

        Returns:
            Tensor of shape (len(frame_pts), action_dim) with synchronized actions
        """
        tolerance = tolerance_ns or self.tolerance_ns
        actions = []

        for pts in frame_pts:
            action = self._find_closest(pts, tolerance)
            actions.append(action)

        return torch.stack(actions, dim=0)

    def _find_closest(self, target_ns: int, tolerance_ns: int) -> torch.Tensor:
        """
        Find action closest to target timestamp within tolerance.

        Uses binary search for efficiency when buffer is large.

        Args:
            target_ns: Target timestamp in nanoseconds
            tolerance_ns: Maximum allowed timestamp difference

        Returns:
            Closest action tensor, or zero tensor if none within tolerance
        """
        if not self.buffer:
            # Return zero action placeholder
            return torch.zeros(7)  # Default action_dim=7 for robotics

        # Linear search for now (could optimize with bisect for large buffers)
        best_action = None
        best_diff = float('inf')

        for ts, action in self.buffer:
            diff = abs(ts - target_ns)
            if diff < best_diff:
                best_diff = diff
                best_action = action

        if best_diff <= tolerance_ns and best_action is not None:
            return best_action
        else:
            # Return zero action if nothing within tolerance
            if best_action is not None:
                return torch.zeros_like(best_action)
            return torch.zeros(7)

    def clear(self) -> None:
        """Clear all actions from buffer."""
        self.buffer.clear()

    @property
    def timestamps(self) -> list[int]:
        """Get timestamps of all buffered actions."""
        return [t[0] for t in self.buffer]
