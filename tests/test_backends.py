# tests/test_backends.py
import pytest
from abc import ABC
from unittest.mock import patch, MagicMock
import numpy as np
import torch

from vllm_jepa.backends.base import DecodeBackend
from vllm_jepa.backends.ffmpeg import FFmpegBackend


def test_decode_backend_is_abstract():
    assert issubclass(DecodeBackend, ABC)


def test_ffmpeg_is_available_with_av():
    # av is already importable (installed in venv)
    assert FFmpegBackend.is_available() is True


def test_ffmpeg_is_available_without_av():
    import sys
    # Temporarily remove av from modules to simulate ImportError
    with patch.dict(sys.modules, {"av": None}):
        # Force re-import check by making import fail
        with patch("builtins.__import__", side_effect=ImportError("No module named 'av'")):
            assert FFmpegBackend.is_available() is False


def test_ffmpeg_decode_returns_tensors():
    backend = FFmpegBackend()
    with patch("av.open") as mock_open:
        mock_frame = MagicMock()
        mock_frame.to_ndarray.return_value = np.zeros((224, 224, 3), dtype=np.uint8)
        mock_container = MagicMock()
        mock_container.decode.return_value = [mock_frame] * 16
        mock_open.return_value.__enter__.return_value = mock_container

        frames = backend.decode_sync("test.mp4", num_frames=16)

        assert len(frames) == 16
        assert all(isinstance(f, torch.Tensor) for f in frames)
        assert frames[0].shape == (3, 224, 224)


# Backend registry tests
from vllm_jepa.backends import get_backend, list_backends


def test_list_backends():
    backends = list_backends()
    assert "ffmpeg" in backends
    assert "nvdec" in backends
    assert "vaapi" in backends


def test_get_backend_ffmpeg():
    with patch("vllm_jepa.backends.NVDECBackend.is_available", return_value=False):
        with patch("vllm_jepa.backends.VAAPIBackend.is_available", return_value=False):
            with patch("vllm_jepa.backends.FFmpegBackend.is_available", return_value=True):
                backend = get_backend()
                assert backend.__class__.__name__ == "FFmpegBackend"
