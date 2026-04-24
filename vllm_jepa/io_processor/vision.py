# vllm_jepa/io_processor/vision.py
"""
Vision IOProcessor for V-JEPA integration with vLLM-Omni.

This module follows the IBM IOProcessor plugin pattern (Prithvi/Terratorch)
for upstreamability. It uses GStreamer for hardware-accelerated media ingest
and provides zero-copy GPU tensor delivery via OmniConnector.

Architecture:
    GStreamer Pipeline → VisionIOProcessor → OmniConnector → Stage 0

Key features:
- GStreamer-based media ingest (NVDEC, VA-API, software fallback)
- Multi-source compositing for stereo/multi-camera setups
- DMA-BUF zero-copy import to PyTorch CUDA tensors
- NTP clock synchronization for action alignment
- Backpressure via appsink flow control
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import torch

from vllm_jepa.io_processor.patch_profile import PatchProfile
from vllm_jepa.io_processor.frame_buffer import FrameBuffer
from vllm_jepa.io_types import VideoInput

logger = logging.getLogger(__name__)

# Try to import GStreamer pipeline, fallback to legacy backends
try:
    from vllm_jepa.io_processor.gstreamer import (
        GStreamerPipeline,
        PipelineConfig,
        SourceConfig,
        HardwareDetector,
        HardwareTarget,
        GST_AVAILABLE,
    )
except ImportError:
    GST_AVAILABLE = False
    GStreamerPipeline = None
    PipelineConfig = None
    SourceConfig = None
    HardwareDetector = None
    HardwareTarget = None

# Legacy backend import for fallback
try:
    from vllm_jepa.backends import get_backend
    LEGACY_BACKENDS_AVAILABLE = True
except ImportError:
    LEGACY_BACKENDS_AVAILABLE = False
    get_backend = None


@dataclass
class StreamConfig:
    """Configuration for video stream processing."""
    sources: list[dict]  # List of source configs
    target_size: tuple[int, int] = (256, 256)
    num_frames: int = 16
    stride: int = 8
    normalize_mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, ...] = (0.229, 0.224, 0.225)
    ntp_server: str | None = None


class VisionIOProcessor:
    """
    Vision IOProcessor using GStreamer for media ingest.

    Follows IBM Prithvi/Terratorch IOProcessor pattern for upstreamability.
    Internally uses GStreamer for hardware-accelerated decode and compositing.

    Attributes:
        patch_profile: Profile for patchifying frames into tubelets
        hw_target: Detected hardware acceleration target
        pipeline: GStreamer pipeline instance (if using GStreamer mode)
        connector: OmniConnector for delivering frames to Stage 0
    """

    def __init__(
        self,
        patch_profile: PatchProfile | None = None,
        backend_name: str | None = None,
        target_size: tuple[int, int] = (256, 256),
        use_gstreamer: bool = True,
        num_frames: int = 16,
        stride: int = 8,
    ):
        """
        Initialize VisionIOProcessor.

        Args:
            patch_profile: Profile for patchifying (default: V-JEPA profile)
            backend_name: Legacy backend name (deprecated, use GStreamer)
            target_size: Target frame size (width, height)
            use_gstreamer: Whether to use GStreamer pipeline
            num_frames: Number of frames per clip
            stride: Frame advance between clips (for overlap)
        """
        self.patch_profile = patch_profile or PatchProfile.vjepa()
        self.target_size = target_size
        self.num_frames = num_frames
        self.stride = stride

        self._use_gstreamer = use_gstreamer and GST_AVAILABLE
        self._pipeline: GStreamerPipeline | None = None
        self._connector: Any = None  # OmniConnector (set via configure())

        # Per-request frame buffers
        self._buffers: dict[str, FrameBuffer] = {}

        # Detect hardware
        if self._use_gstreamer and HardwareDetector:
            self.hw_target = HardwareDetector.detect()
            logger.info(f"VisionIOProcessor using GStreamer with {self.hw_target.value}")
        else:
            self.hw_target = None
            if LEGACY_BACKENDS_AVAILABLE:
                self._backend = get_backend(backend_name)
                logger.info(f"VisionIOProcessor using legacy backend: {backend_name}")
            else:
                logger.warning("No video backend available")
                self._backend = None

    def configure(
        self,
        sources: list[dict],
        connector: Any = None,
        ntp_server: str | None = None,
    ) -> None:
        """
        Configure the pipeline for given sources.

        Args:
            sources: List of source configurations (type, device, uri, etc.)
            connector: OmniConnector for frame delivery to Stage 0
            ntp_server: NTP server for clock synchronization
        """
        self._connector = connector

        if not self._use_gstreamer:
            logger.info("GStreamer not available, using legacy mode")
            return

        # Convert source dicts to SourceConfig objects
        source_configs = []
        for src in sources:
            source_configs.append(SourceConfig(
                type=src.get("type", "file"),
                device=src.get("device"),
                uri=src.get("uri"),
                sensor_id=src.get("sensor_id"),
                path=src.get("path"),
            ))

        # Create pipeline config
        config = PipelineConfig(
            sources=source_configs,
            target_width=self.target_size[0],
            target_height=self.target_size[1],
            ntp_server=ntp_server,
        )

        # Create pipeline with frame callback
        self._pipeline = GStreamerPipeline(
            config=config,
            on_frame_callback=self._on_frame_received,
        )
        self._pipeline.build()

    def _on_frame_received(
        self,
        tensor: torch.Tensor,
        pts_ns: int,
        action_meta: dict | None,
    ) -> None:
        """
        Callback when GStreamer delivers a new frame.

        This runs in the GStreamer thread. Under heavy load, GIL contention
        may occur. If latency >5ms observed, consider standalone producer.
        """
        # For now, use a default request ID
        # In production, this would be determined by session management
        request_id = "default"

        buffer = self._get_buffer(request_id)
        buffer.add_frame(tensor, pts_ns, action_meta)

        # Check if we have enough frames for a clip
        if buffer.ready():
            clip, actions = buffer.consume()

            # Send to connector (blocks if Stage 0 is slow → backpressure)
            if self._connector:
                self._connector.put({
                    "tensor": clip,
                    "pts_ns": pts_ns,
                    "actions": actions,
                })

    def _get_buffer(self, request_id: str) -> FrameBuffer:
        """Get or create frame buffer for request."""
        if request_id not in self._buffers:
            self._buffers[request_id] = FrameBuffer(
                num_frames=self.num_frames,
                stride=self.stride,
            )
        return self._buffers[request_id]

    def cleanup_request(self, request_id: str) -> None:
        """Remove buffer for completed request."""
        self._buffers.pop(request_id, None)

    def _patchify(self, frames: torch.Tensor, profile: PatchProfile) -> torch.Tensor:
        """
        Convert frames to tubelets.

        Input: (T, C, H, W) - T frames
        Output: (N, C, t, h, w) - N tubelets of size (t, h, w)
        """
        T, C, H, W = frames.shape
        t, (h, w) = profile.temporal_size, profile.spatial_size
        if T % t != 0 or H % h != 0 or W % w != 0:
            raise ValueError(
                f"Frame dimensions (T={T}, H={H}, W={W}) must be divisible by "
                f"patch sizes (t={t}, h={h}, w={w})"
            )
        num_t, num_h, num_w = T // t, H // h, W // w
        patches = frames.view(num_t, t, C, num_h, h, num_w, w)
        patches = patches.permute(0, 3, 5, 2, 1, 4, 6)
        return patches.reshape(num_t * num_h * num_w, C, t, h, w)

    def pre_process(
        self,
        prompt: VideoInput,
        request_id: str | None = None,
        profile_hint: str | None = None,
        **kwargs,
    ) -> list[dict]:
        """
        Pre-process video input for model consumption.

        This is the IOProcessor interface method called by vLLM.

        Args:
            prompt: Video input (source path, frames, etc.)
            request_id: Unique request identifier
            profile_hint: Optional profile name override

        Returns:
            List of processed inputs with multimodal data
        """
        request_id = request_id or "default"
        profile = PatchProfile.from_name(profile_hint) if profile_hint else self.patch_profile

        # Decode frames using appropriate backend
        if self._use_gstreamer and self._pipeline:
            # GStreamer mode: frames come via callback
            # For sync operation, we need to pull from buffer
            buffer = self._get_buffer(request_id)
            if not buffer.ready():
                return []

            clip, _ = buffer.consume()
        elif self._backend:
            # Legacy mode: direct decode
            frames = self._backend.decode_sync(prompt.source, prompt.num_frames)
            buffer = self._get_buffer(request_id)
            for f in frames:
                buffer.add_frame(f)

            if not buffer.ready():
                return []

            clip, _ = buffer.consume()
        else:
            raise RuntimeError("No video backend available")

        # Resize if needed
        _, _, H, W = clip.shape
        if (H, W) != self.target_size:
            clip = torch.nn.functional.interpolate(
                clip,
                size=self.target_size,
                mode="bilinear",
                align_corners=False,
            )

        # Convert to tubelets
        tubelets = self._patchify(clip, profile)

        return [{
            "prompt_token_ids": [1],
            "multi_modal_data": {
                "image": {
                    "tubelets": tubelets,
                    "profile": profile.name,
                }
            }
        }]

    def start(self) -> None:
        """Start the GStreamer pipeline."""
        if self._pipeline:
            self._pipeline.start()

    def stop(self) -> None:
        """Stop the GStreamer pipeline."""
        if self._pipeline:
            self._pipeline.stop()

    @property
    def is_running(self) -> bool:
        """Check if pipeline is running."""
        return self._pipeline.is_running if self._pipeline else False
