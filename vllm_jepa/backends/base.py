# vllm_jepa/backends/base.py
from abc import ABC, abstractmethod
from typing import Optional
import torch


class DecodeBackend(ABC):
    """Abstract base for video decode backends."""

    @abstractmethod
    async def decode_async(self, source: str, num_frames: Optional[int] = None) -> list[torch.Tensor]:
        ...

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        ...

    def decode_sync(self, source: str, num_frames: Optional[int] = None) -> list[torch.Tensor]:
        import asyncio
        return asyncio.run(self.decode_async(source, num_frames))
