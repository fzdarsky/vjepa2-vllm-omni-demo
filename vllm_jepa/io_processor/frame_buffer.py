# vllm_jepa/io_processor/frame_buffer.py
from typing import Optional
import torch


class FrameBuffer:
    """GPU-resident frame accumulator with stride-based clip yield."""

    def __init__(self, num_frames: int = 16, stride: int = 8):
        self.num_frames = num_frames
        self.stride = stride
        self._frames: list[torch.Tensor] = []

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    def add_frame(self, frame: torch.Tensor) -> None:
        self._frames.append(frame)

    def ready(self) -> bool:
        return len(self._frames) >= self.num_frames

    def consume(self) -> torch.Tensor:
        if not self.ready():
            raise ValueError(f"Not enough frames: {len(self._frames)}")
        clip = torch.stack(self._frames[:self.num_frames], dim=0)
        self._frames = self._frames[self.stride:]
        return clip

    def flush(self) -> Optional[torch.Tensor]:
        if not self._frames:
            return None
        remaining = self._frames.copy()
        while len(remaining) < self.num_frames:
            remaining.append(remaining[-1])
        clip = torch.stack(remaining[:self.num_frames], dim=0)
        self._frames.clear()
        return clip
