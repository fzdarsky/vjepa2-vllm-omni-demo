# vllm_jepa/ingest/core/schema.py
"""Minimum Viable Metadata (MVM) schema for Bitstream Ingest Contract.

This module defines the stable API contract for BIC frame metadata.
Both the Ingest Gateway and VisionIOProcessor MUST import from here
to prevent binary misalignment.

Zero-dependency: Only stdlib imports allowed.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Literal

# Schema version - bump this when breaking changes are made
MVM_VERSION = 1

# Stable API keys - frozen, MUST NOT change without version bump
MVM_STABLE_KEYS = frozenset({
    "session_id",
    "seq",
    "timestamp_us",
    "type",
    "sensor_id",
    "encoding",
    "modality",
})

# Type aliases for packet types and modalities
PacketType = Literal["video", "audio", "action", "config", "control"]
Modality = Literal["vision", "control", "audio", "proprioception"]
ControlCommand = Literal["rate_limit", "pause", "resume", "ack"]


@dataclass(frozen=True, slots=True)
class MVMHeader:
    """Minimum Viable Metadata header (immutable).

    Required fields:
        session_id: UUID string for session lifecycle
        seq: Monotonically increasing packet index (uint64)
        timestamp_us: Microsecond-resolution session clock (int64, 1kHz+ safe)
        type: Packet type discriminator

    Optional fields:
        sensor_id: Source identifier (e.g., "cam_left", "cam_right")
        encoding: Payload format (e.g., "h264", "hevc", "raw", "pcm")
        modality: Architectural hint for routing

    Action-conditioning fields (for type="video" with embedded action):
        action_dim: Dimensionality of action vector
        action_offset: Byte offset in payload where action tensor starts

    Control packet fields (for type="control"):
        control_cmd: Command type
        target_fps: Requested framerate (for rate_limit)
        target_bitrate_kbps: Requested bitrate in kbps (for rate_limit)
    """

    # Required fields
    session_id: str
    seq: int  # uint64, monotonically increasing
    timestamp_us: int  # int64, microsecond resolution
    type: PacketType

    # Optional fields
    sensor_id: str | None = None
    encoding: str | None = None
    modality: Modality | None = None

    # Action-conditioning fields (for type="video" with embedded action)
    action_dim: int | None = None
    action_offset: int | None = None  # Byte offset in payload

    # Control packet fields (for type="control")
    control_cmd: ControlCommand | None = None
    target_fps: int | None = None
    target_bitrate_kbps: int | None = None

    def to_dict(self) -> dict:
        """Convert to dict, excluding None values."""
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None}

    @classmethod
    def from_dict(cls, data: dict) -> MVMHeader:
        """Create from dict, filtering to known fields only."""
        known_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)

    def is_control(self) -> bool:
        """Check if this is a control packet."""
        return self.type == "control"

    def is_video(self) -> bool:
        """Check if this is a video packet."""
        return self.type == "video"

    def has_embedded_action(self) -> bool:
        """Check if video packet has embedded action data."""
        return self.type == "video" and self.action_offset is not None
