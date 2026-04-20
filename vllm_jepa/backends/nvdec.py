# vllm_jepa/backends/nvdec.py
from typing import Optional
import torch
from vllm_jepa.backends.base import DecodeBackend


class NVDECBackend(DecodeBackend):
    """NVDEC stub (GPU decode not yet implemented)."""

    @classmethod
    def is_available(cls) -> bool:
        return False  # Stub

    async def decode_async(self, source: str, num_frames: Optional[int] = None) -> list[torch.Tensor]:
        raise NotImplementedError("NVDEC not implemented")
