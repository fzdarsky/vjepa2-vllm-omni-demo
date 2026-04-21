# vllm_jepa/io_processor/vision.py
from typing import Optional, Any
import torch

from vllm_jepa.io_processor.patch_profile import PatchProfile
from vllm_jepa.io_processor.frame_buffer import FrameBuffer
from vllm_jepa.backends import get_backend
from vllm_jepa.io_types import VideoInput


class VisionIOProcessor:
    """Shared Vision IOProcessor with profile-aware patching."""

    def __init__(
        self,
        patch_profile: Optional[PatchProfile] = None,
        backend_name: Optional[str] = None,
        target_size: tuple[int, int] = (256, 256),
    ):
        self.patch_profile = patch_profile or PatchProfile.vjepa()
        self.backend = get_backend(backend_name)
        self.target_size = target_size
        self._buffers: dict[str, FrameBuffer] = {}

    def _get_buffer(self, request_id: str) -> FrameBuffer:
        if request_id not in self._buffers:
            self._buffers[request_id] = FrameBuffer()
        return self._buffers[request_id]

    def cleanup_request(self, request_id: str) -> None:
        """Remove buffer for completed request."""
        self._buffers.pop(request_id, None)

    def _patchify(self, frames: torch.Tensor, profile: PatchProfile) -> torch.Tensor:
        T, C, H, W = frames.shape
        t, (h, w) = profile.temporal_size, profile.spatial_size
        if T % t != 0 or H % h != 0 or W % w != 0:
            raise ValueError(
                f"Frame dimensions (T={T}, H={H}, W={W}) must be divisible by "
                f"patch sizes (t={t}, h={h}, w={w})"
            )
        num_t, num_h, num_w = T // t, H // h, W // w
        patches = frames.view(num_t, t, C, num_h, h, num_w, w)
        patches = patches.permute(0, 3, 5, 2, 1, 4, 6)
        return patches.reshape(num_t * num_h * num_w, C, t, h, w)

    def pre_process(self, prompt: VideoInput, request_id: Optional[str] = None, profile_hint: Optional[str] = None, **kwargs) -> list[dict]:
        request_id = request_id or "default"
        profile = PatchProfile.from_name(profile_hint) if profile_hint else self.patch_profile

        frames = self.backend.decode_sync(prompt.source, prompt.num_frames)
        buffer = self._get_buffer(request_id)
        for f in frames:
            buffer.add_frame(f)

        if not buffer.ready():
            return []

        clip = buffer.consume()

        # Resize if needed
        _, _, H, W = clip.shape
        if (H, W) != self.target_size:
            clip = torch.nn.functional.interpolate(
                clip,
                size=self.target_size,
                mode="bilinear",
                align_corners=False,
            )

        tubelets = self._patchify(clip, profile)

        return [{"prompt_token_ids": [1], "multi_modal_data": {"image": {"tubelets": tubelets, "profile": profile.name}}}]
