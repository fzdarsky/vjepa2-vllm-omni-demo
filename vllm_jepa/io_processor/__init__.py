# vllm_jepa/io_processor/__init__.py
"""Vision IOProcessor for V-JEPA inference.

Components:
- BICProcessor: BIC-aware processor bridging ingest to VisionIOProcessor
- VisionIOProcessor: Main processor with decode → buffer → patchify pipeline
- FrameBuffer: GPU-resident frame accumulator with stride-based clip yield
- SensorStackingBuffer: Stereo/multi-sensor timestamp-aligned fusion
- ActionBuffer: Action tensor buffering for timestamp alignment
- PatchProfile: Configuration for output patch format (V-JEPA, CLIP, etc.)
"""
from vllm_jepa.io_processor.action_extractor import (
    ActionBuffer,
    ActionExtractionError,
    encode_action_payload,
    extract_action,
    extract_video_payload,
)
from vllm_jepa.io_processor.bic_processor import BICProcessor, ProcessedClip
from vllm_jepa.io_processor.frame_buffer import FrameBuffer
from vllm_jepa.io_processor.patch_profile import PatchProfile
from vllm_jepa.io_processor.sensor_stacker import SensorStackingBuffer
from vllm_jepa.io_processor.vision import VisionIOProcessor

__all__ = [
    # Main processors
    "BICProcessor",
    "ProcessedClip",
    "VisionIOProcessor",
    # Frame handling
    "FrameBuffer",
    "SensorStackingBuffer",
    # Action handling
    "ActionBuffer",
    "ActionExtractionError",
    "extract_action",
    "extract_video_payload",
    "encode_action_payload",
    # Configuration
    "PatchProfile",
]
