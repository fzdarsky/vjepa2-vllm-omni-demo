# vllm_jepa/io_processor/bic_processor.py
"""BIC-aware processor bridging ingest layer to VisionIOProcessor.

This module connects the ingest subsystem (UDS transport, BIC framing)
to the VisionIOProcessor pipeline (decode, buffer, patchify).

Processing flow:
    BIC Frame → Extract Action → Decode Video → Sensor Stack → Frame Buffer → Patchify
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import torch

from vllm_jepa.ingest.core import BICHeader
from vllm_jepa.io_processor.action_extractor import (
    ActionBuffer,
    extract_action,
    extract_video_payload,
)
from vllm_jepa.io_processor.frame_buffer import FrameBuffer
from vllm_jepa.io_processor.patch_profile import PatchProfile
from vllm_jepa.io_processor.sensor_stacker import SensorStackingBuffer

if TYPE_CHECKING:
    from vllm_jepa.backends.base import DecodeBackend

logger = logging.getLogger(__name__)


@dataclass
class ProcessedClip:
    """Result of processing a complete clip."""
    session_id: str
    tubelets: torch.Tensor  # (num_patches, C, t, h, w)
    action: torch.Tensor | None  # (action_dim,) or None
    timestamp_us: int  # Timestamp of first frame in clip
    seq_start: int  # Sequence number of first frame
    seq_end: int  # Sequence number of last frame


@dataclass
class SessionState:
    """Per-session processing state."""
    session_id: str
    frame_buffer: FrameBuffer
    sensor_stacker: SensorStackingBuffer
    action_buffer: ActionBuffer
    first_timestamp_us: int = 0
    first_seq: int = 0
    last_seq: int = 0
    frames_processed: int = 0


class BICProcessor:
    """Processes BIC frames into tubelets for V-JEPA inference.

    This is the main integration point between the ingest layer and
    the VisionIOProcessor. It manages per-session state and orchestrates
    the decode → stack → buffer → patchify pipeline.

    Usage:
        processor = BICProcessor(
            backend=FFmpegBackend(),
            stack_sensors=["cam_left", "cam_right"],
        )

        # Register callback for completed clips
        processor.on_clip = lambda clip: engine.submit(clip)

        # In UDS server frame handler:
        def handle_frame(header: BICHeader, payload: memoryview) -> BICHeader | None:
            return processor.process_frame(header, payload)
    """

    def __init__(
        self,
        backend: DecodeBackend,
        patch_profile: PatchProfile | None = None,
        stack_sensors: list[str] | None = None,
        num_frames: int = 16,
        stride: int = 8,
        target_size: tuple[int, int] = (256, 256),
        action_dim: int = 7,
        timestamp_tolerance_us: int = 1000,
        backpressure_threshold: float = 0.8,
        device: torch.device | str = "cuda",
    ):
        """Initialize the BIC processor.

        Args:
            backend: Video decode backend (NVDEC, VA-API, FFmpeg).
            patch_profile: Patch configuration (defaults to V-JEPA profile).
            stack_sensors: Sensor IDs to stack (e.g., ["cam_left", "cam_right"]).
            num_frames: Frames per clip.
            stride: Frame stride between clips.
            target_size: Target frame size (H, W) after resize.
            action_dim: Action vector dimensionality for zero-padding.
            timestamp_tolerance_us: Timestamp tolerance for sensor/action alignment.
            backpressure_threshold: Buffer utilization threshold for rate limiting.
            device: Target device for tensors.
        """
        self.backend = backend
        self.patch_profile = patch_profile or PatchProfile.vjepa()
        self.stack_sensors = stack_sensors
        self.num_frames = num_frames
        self.stride = stride
        self.target_size = target_size
        self.action_dim = action_dim
        self.timestamp_tolerance_us = timestamp_tolerance_us
        self.backpressure_threshold = backpressure_threshold
        self.device = torch.device(device) if isinstance(device, str) else device

        # Per-session state
        self._sessions: dict[str, SessionState] = {}

        # Callback for completed clips
        self.on_clip: Callable[[ProcessedClip], None] | None = None

    def process_frame(
        self,
        header: BICHeader,
        payload: memoryview,
    ) -> BICHeader | None:
        """Process a single BIC frame.

        Args:
            header: BIC frame header.
            payload: Frame payload (video + optional action).

        Returns:
            Control packet header if backpressure needed, None otherwise.
        """
        session = self._get_or_create_session(header.session_id)

        # Handle different packet types
        if header.type == "video":
            return self._process_video_frame(session, header, payload)
        elif header.type == "action":
            return self._process_action_frame(session, header, payload)
        elif header.type == "config":
            return self._process_config_frame(session, header, payload)
        else:
            logger.warning(f"Unknown packet type: {header.type}")
            return None

    def _get_or_create_session(self, session_id: str) -> SessionState:
        """Get or create session state."""
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(
                session_id=session_id,
                frame_buffer=FrameBuffer(
                    num_frames=self.num_frames,
                    stride=self.stride,
                ),
                sensor_stacker=SensorStackingBuffer(
                    stack_sensors=self.stack_sensors,
                    tolerance_us=self.timestamp_tolerance_us,
                ),
                action_buffer=ActionBuffer(
                    tolerance_us=self.timestamp_tolerance_us,
                ),
            )
            logger.debug(f"Created session state: {session_id}")
        return self._sessions[session_id]

    def _process_video_frame(
        self,
        session: SessionState,
        header: BICHeader,
        payload: memoryview,
    ) -> BICHeader | None:
        """Process a video frame."""
        # Extract embedded action if present
        action = extract_action(header, payload, device=self.device)
        if action is not None:
            session.action_buffer.add_action(header.timestamp_us, action)

        # Extract video-only payload
        video_payload = extract_video_payload(header, payload)

        # Decode frame
        frame = self.backend.decode_frame(bytes(video_payload), header.encoding)
        if frame is None:
            logger.warning(f"Failed to decode frame seq={header.seq}")
            return None

        # Move to device and resize if needed
        frame = frame.to(self.device)
        if frame.shape[-2:] != self.target_size:
            frame = torch.nn.functional.interpolate(
                frame.unsqueeze(0),
                size=self.target_size,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        # Pass through sensor stacker
        stacked = session.sensor_stacker.add_frame(header, frame)
        if stacked is None:
            # Waiting for other sensors
            return None

        # Track sequence numbers
        if session.frame_buffer.frame_count == 0:
            session.first_timestamp_us = header.timestamp_us
            session.first_seq = header.seq
        session.last_seq = header.seq

        # Add to frame buffer
        session.frame_buffer.add_frame(stacked)
        session.frames_processed += 1

        # Check if clip ready
        if session.frame_buffer.ready():
            self._emit_clip(session)

        # Check backpressure
        return self._check_backpressure(session, header)

    def _process_action_frame(
        self,
        session: SessionState,
        header: BICHeader,
        payload: memoryview,
    ) -> BICHeader | None:
        """Process a standalone action frame."""
        import struct

        action_dim = len(payload) // 4  # float32
        if action_dim > 0:
            action_bytes = bytes(payload)
            action_values = struct.unpack(f"<{action_dim}f", action_bytes)
            action = torch.tensor(
                action_values,
                dtype=torch.float32,
                device=self.device,
            )
            session.action_buffer.add_action(header.timestamp_us, action)

        return None

    def _process_config_frame(
        self,
        session: SessionState,
        header: BICHeader,
        payload: memoryview,
    ) -> BICHeader | None:
        """Process a configuration frame."""
        # Config frames can update session parameters
        # For now, just log
        logger.debug(f"Config frame received for {session.session_id}")
        return None

    def _emit_clip(self, session: SessionState) -> None:
        """Emit a completed clip."""
        clip = session.frame_buffer.consume()

        # Patchify
        tubelets = self._patchify(clip)

        # Get action for this clip (or zeros)
        action = session.action_buffer.get_or_zeros(
            session.first_timestamp_us,
            self.action_dim,
            self.device,
        )

        # Create result
        result = ProcessedClip(
            session_id=session.session_id,
            tubelets=tubelets,
            action=action,
            timestamp_us=session.first_timestamp_us,
            seq_start=session.first_seq,
            seq_end=session.last_seq,
        )

        # Invoke callback
        if self.on_clip:
            self.on_clip(result)

        # Update tracking for next clip
        session.first_timestamp_us = 0
        session.first_seq = session.last_seq + 1

    def _patchify(self, frames: torch.Tensor) -> torch.Tensor:
        """Convert frames to tubelets.

        Args:
            frames: Tensor of shape (T, C, H, W).

        Returns:
            Tubelets of shape (num_patches, C, t, h, w).
        """
        profile = self.patch_profile
        T, C, H, W = frames.shape
        t, (h, w) = profile.temporal_size, profile.spatial_size

        # Validate dimensions
        if T % t != 0 or H % h != 0 or W % w != 0:
            raise ValueError(
                f"Frame dimensions (T={T}, H={H}, W={W}) must be divisible by "
                f"patch sizes (t={t}, h={h}, w={w})"
            )

        num_t, num_h, num_w = T // t, H // h, W // w
        patches = frames.view(num_t, t, C, num_h, h, num_w, w)
        patches = patches.permute(0, 3, 5, 2, 1, 4, 6)
        return patches.reshape(num_t * num_h * num_w, C, t, h, w)

    def _check_backpressure(
        self,
        session: SessionState,
        header: BICHeader,
    ) -> BICHeader | None:
        """Check if backpressure control packet needed."""
        utilization = session.frame_buffer.frame_count / self.num_frames

        if utilization > self.backpressure_threshold:
            # Request rate limiting
            return BICHeader(
                session_id=header.session_id,
                seq=header.seq,
                timestamp_us=header.timestamp_us,
                type="control",
                control_cmd="rate_limit",
                target_fps=15,  # Halve typical 30fps
            )

        return None

    def cleanup_session(self, session_id: str) -> None:
        """Clean up session state."""
        if session_id in self._sessions:
            session = self._sessions.pop(session_id)
            # Flush remaining frames
            remaining = session.frame_buffer.flush()
            if remaining is not None and self.on_clip:
                tubelets = self._patchify(remaining)
                action = session.action_buffer.get_or_zeros(
                    session.first_timestamp_us,
                    self.action_dim,
                    self.device,
                )
                self.on_clip(ProcessedClip(
                    session_id=session_id,
                    tubelets=tubelets,
                    action=action,
                    timestamp_us=session.first_timestamp_us,
                    seq_start=session.first_seq,
                    seq_end=session.last_seq,
                ))
            logger.debug(f"Cleaned up session: {session_id}")

    @property
    def active_sessions(self) -> int:
        """Number of active sessions."""
        return len(self._sessions)
