# vllm_jepa/backends/__init__.py
from typing import Optional
import logging

from vllm_jepa.backends.base import DecodeBackend
from vllm_jepa.backends.ffmpeg import FFmpegBackend
from vllm_jepa.backends.nvdec import NVDECBackend
from vllm_jepa.backends.vaapi import VAAPIBackend

__all__ = ["DecodeBackend", "FFmpegBackend", "NVDECBackend", "VAAPIBackend", "get_backend", "list_backends"]

logger = logging.getLogger(__name__)

_PRIORITY = [("nvdec", NVDECBackend), ("vaapi", VAAPIBackend), ("ffmpeg", FFmpegBackend)]


def list_backends() -> dict[str, bool]:
    return {name: cls.is_available() for name, cls in _PRIORITY}


def get_backend(name: Optional[str] = None) -> DecodeBackend:
    if name:
        for n, cls in _PRIORITY:
            if n == name:
                if not cls.is_available():
                    raise ValueError(f"Backend '{name}' not available")
                return cls()
        raise ValueError(f"Unknown backend: {name}")

    for n, cls in _PRIORITY:
        if cls.is_available():
            logger.info(f"Auto-detected backend: {n}")
            return cls()
    raise RuntimeError("No backends available")
