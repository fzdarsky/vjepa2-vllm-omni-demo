# vllm_jepa/backends/vaapi.py
from typing import Optional
import torch
from vllm_jepa.backends.base import DecodeBackend


class VAAPIBackend(DecodeBackend):
    """VA-API stub (GPU decode not yet implemented)."""

    @classmethod
    def is_available(cls) -> bool:
        return False  # Stub

    async def decode_async(self, source: str, num_frames: Optional[int] = None) -> list[torch.Tensor]:
        raise NotImplementedError("VA-API not implemented")
