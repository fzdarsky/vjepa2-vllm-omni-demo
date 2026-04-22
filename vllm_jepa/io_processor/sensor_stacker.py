# vllm_jepa/io_processor/sensor_stacker.py
"""Sensor stacking buffer for stereo/multi-sensor timestamp-aligned fusion.

Robotics systems often have multiple synchronized cameras (stereo pairs,
quad setups) that must be fused early for depth reasoning. This buffer
accumulates frames from multiple sensors and stacks them along the channel
dimension when all sensors for a timestamp bucket have arrived.

Output shape transformation:
- Single camera: (C, H, W) → (C, H, W)
- Stereo pair: cam_left (C, H, W) + cam_right (C, H, W) → (2*C, H, W)
- Quad camera: → (4*C, H, W)
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_jepa.ingest.core import BICHeader


class SensorStackingBuffer:
    """Accumulates frames and stacks same-timestamp multi-sensor inputs.

    Usage:
        stacker = SensorStackingBuffer(
            stack_sensors=["cam_left", "cam_right"],
            tolerance_us=1000,  # 1ms tolerance
        )

        # Add frames as they arrive
        result = stacker.add_frame(header, frame_tensor)
        if result is not None:
            # All sensors received - result is stacked tensor
            process(result)
    """

    def __init__(
        self,
        stack_sensors: list[str] | None = None,
        tolerance_us: int = 1000,
    ):
        """Initialize the sensor stacking buffer.

        Args:
            stack_sensors: List of sensor_ids to stack (e.g., ["cam_left", "cam_right"]).
                          If None, frames pass through without stacking.
            tolerance_us: Timestamp tolerance in microseconds for grouping frames.
                         Frames within the same bucket are considered simultaneous.
        """
        self.stack_sensors = set(stack_sensors) if stack_sensors else None
        self.tolerance_us = tolerance_us
        # timestamp_bucket -> sensor_id -> frame tensor
        self._pending: dict[int, dict[str, torch.Tensor]] = {}
        # Track stacking order for consistent channel ordering
        self._sensor_order: list[str] = sorted(stack_sensors) if stack_sensors else []

    @property
    def num_sensors(self) -> int:
        """Number of sensors being stacked."""
        return len(self._sensor_order) if self._sensor_order else 1

    @property
    def pending_buckets(self) -> int:
        """Number of timestamp buckets with pending frames."""
        return len(self._pending)

    def add_frame(
        self,
        header: BICHeader,
        frame: torch.Tensor,
    ) -> torch.Tensor | None:
        """Add a frame from a sensor.

        Args:
            header: BIC header containing sensor_id and timestamp_us.
            frame: Frame tensor of shape (C, H, W).

        Returns:
            Stacked tensor (N*C, H, W) if all sensors received for this timestamp,
            None if still waiting for other sensors.
            For non-stacked sensors, returns the frame immediately.
        """
        # Pass through if no stacking configured or sensor not in stack set
        if self.stack_sensors is None:
            return frame

        sensor_id = header.sensor_id
        if sensor_id is None or sensor_id not in self.stack_sensors:
            return frame

        # Compute timestamp bucket
        ts_bucket = header.timestamp_us // self.tolerance_us

        # Add to pending
        if ts_bucket not in self._pending:
            self._pending[ts_bucket] = {}

        self._pending[ts_bucket][sensor_id] = frame

        # Check if all sensors received for this bucket
        if set(self._pending[ts_bucket].keys()) == self.stack_sensors:
            stacked = self._stack_frames(self._pending.pop(ts_bucket))
            self._cleanup_stale_buckets(ts_bucket)
            return stacked

        return None

    def _stack_frames(self, frames: dict[str, torch.Tensor]) -> torch.Tensor:
        """Stack frames along channel dimension in consistent order.

        Args:
            frames: sensor_id -> frame tensor mapping.

        Returns:
            Stacked tensor of shape (N*C, H, W).
        """
        ordered = [frames[sid] for sid in self._sensor_order]
        return torch.cat(ordered, dim=0)

    def _cleanup_stale_buckets(self, current_bucket: int) -> None:
        """Remove timestamp buckets older than current.

        Stale buckets indicate dropped frames - we discard them
        to prevent memory growth.
        """
        stale = [b for b in self._pending if b < current_bucket]
        for b in stale:
            del self._pending[b]

    def flush(self) -> list[torch.Tensor]:
        """Flush all pending partial frames.

        Returns frames that were waiting for their sensor pairs.
        Useful for end-of-stream cleanup.

        Returns:
            List of individual frame tensors (not stacked).
        """
        frames = []
        for bucket_frames in self._pending.values():
            frames.extend(bucket_frames.values())
        self._pending.clear()
        return frames

    def reset(self) -> None:
        """Clear all pending frames."""
        self._pending.clear()
