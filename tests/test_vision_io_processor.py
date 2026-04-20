# tests/test_vision_io_processor.py
import pytest
import torch
from unittest.mock import MagicMock, patch

from vllm_jepa.io_processor.vision import VisionIOProcessor
from vllm_jepa.io_processor.patch_profile import PatchProfile
from vllm_jepa.io_types import VideoInput


def test_default_profile_is_vjepa():
    with patch("vllm_jepa.io_processor.vision.get_backend") as mock:
        mock.return_value = MagicMock()
        processor = VisionIOProcessor()
        assert processor.patch_profile.name == "vjepa"


def test_pre_process_returns_list():
    with patch("vllm_jepa.io_processor.vision.get_backend") as mock:
        backend = MagicMock()
        backend.decode_sync.return_value = [torch.randn(3, 224, 224) for _ in range(16)]
        mock.return_value = backend

        processor = VisionIOProcessor()
        result = processor.pre_process(VideoInput("test.mp4", "path"), "req-1")
        assert isinstance(result, list)


def test_pre_process_includes_tubelets():
    with patch("vllm_jepa.io_processor.vision.get_backend") as mock:
        backend = MagicMock()
        backend.decode_sync.return_value = [torch.randn(3, 224, 224) for _ in range(16)]
        mock.return_value = backend

        processor = VisionIOProcessor()
        result = processor.pre_process(VideoInput("test.mp4", "path"), "req-1")
        assert "tubelets" in result[0]["multi_modal_data"]["image"]
