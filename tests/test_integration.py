# tests/test_integration.py
"""Integration tests for V-JEPA pipeline."""

import pytest
import torch
from unittest.mock import MagicMock, patch

from vllm_jepa.io_processor import VisionIOProcessor, PatchProfile
from vllm_jepa.io_types import VideoInput


def test_full_pipeline_shapes():
    """Test tensor shapes through vision -> encoder -> predictor."""
    with patch("vllm_jepa.io_processor.vision.get_backend") as mock:
        backend = MagicMock()
        backend.decode_sync.return_value = [torch.randn(3, 224, 224) for _ in range(16)]
        mock.return_value = backend

        processor = VisionIOProcessor(target_size=(224, 224))
        result = processor.pre_process(VideoInput("test.mp4", "path"), "req-1")

        tubelets = result[0]["multi_modal_data"]["image"]["tubelets"]
        # V-JEPA: (N, C, T, H, W) where N = (16/2) * (224/16) * (224/16) = 8 * 14 * 14 = 1568
        assert tubelets.dim() == 5
        assert tubelets.shape[2] == 2  # temporal
        assert tubelets.shape[3] == 16  # spatial h
        assert tubelets.shape[4] == 16  # spatial w


def test_tubelet_count():
    """Verify correct number of tubelets produced."""
    with patch("vllm_jepa.io_processor.vision.get_backend") as mock:
        backend = MagicMock()
        backend.decode_sync.return_value = [torch.randn(3, 224, 224) for _ in range(16)]
        mock.return_value = backend

        processor = VisionIOProcessor(target_size=(224, 224))
        result = processor.pre_process(VideoInput("test.mp4", "path"), "req-1")

        tubelets = result[0]["multi_modal_data"]["image"]["tubelets"]
        # N = (T/t) * (H/h) * (W/w) = (16/2) * (224/16) * (224/16) = 8 * 14 * 14 = 1568
        expected_n = (16 // 2) * (224 // 16) * (224 // 16)
        assert tubelets.shape[0] == expected_n


def test_clip_profile_shapes():
    """Test CLIP profile produces different patch shapes."""
    with patch("vllm_jepa.io_processor.vision.get_backend") as mock:
        backend = MagicMock()
        backend.decode_sync.return_value = [torch.randn(3, 224, 224) for _ in range(16)]
        mock.return_value = backend

        processor = VisionIOProcessor(patch_profile=PatchProfile.clip(), target_size=(224, 224))
        result = processor.pre_process(VideoInput("test.mp4", "path"), "req-1")

        tubelets = result[0]["multi_modal_data"]["image"]["tubelets"]
        # CLIP: temporal=1, spatial=(14, 14)
        # N = (16/1) * (224/14) * (224/14) = 16 * 16 * 16 = 4096
        assert tubelets.shape[2] == 1  # temporal
        assert tubelets.shape[3] == 14  # spatial h
        assert tubelets.shape[4] == 14  # spatial w


def test_profile_hint_override():
    """Test profile_hint parameter overrides default profile."""
    with patch("vllm_jepa.io_processor.vision.get_backend") as mock:
        backend = MagicMock()
        backend.decode_sync.return_value = [torch.randn(3, 224, 224) for _ in range(16)]
        mock.return_value = backend

        processor = VisionIOProcessor(target_size=(224, 224))  # Default profile is vjepa
        result = processor.pre_process(
            VideoInput("test.mp4", "path"), "req-1", profile_hint="clip"
        )

        tubelets = result[0]["multi_modal_data"]["image"]["tubelets"]
        assert tubelets.shape[2] == 1  # CLIP temporal
        assert result[0]["multi_modal_data"]["image"]["profile"] == "clip"
