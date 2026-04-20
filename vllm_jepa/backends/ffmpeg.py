# vllm_jepa/backends/ffmpeg.py
import asyncio
from typing import Optional
import torch

from vllm_jepa.backends.base import DecodeBackend


class FFmpegBackend(DecodeBackend):
    """CPU fallback using PyAV."""

    @classmethod
    def is_available(cls) -> bool:
        try:
            import av
            return True
        except ImportError:
            return False

    async def decode_async(self, source: str, num_frames: Optional[int] = None) -> list[torch.Tensor]:
        return await asyncio.to_thread(self._decode_impl, source, num_frames)

    def decode_sync(self, source: str, num_frames: Optional[int] = None) -> list[torch.Tensor]:
        return self._decode_impl(source, num_frames)

    def _decode_impl(self, source: str, num_frames: Optional[int] = None) -> list[torch.Tensor]:
        import av
        frames = []
        with av.open(source) as container:
            for frame in container.decode(video=0):
                if num_frames and len(frames) >= num_frames:
                    break
                array = frame.to_ndarray(format="rgb24")
                tensor = torch.from_numpy(array).permute(2, 0, 1).float() / 255.0
                frames.append(tensor)
        return frames
