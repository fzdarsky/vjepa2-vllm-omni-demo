# V-JEPA Multi-Stage Pipeline Implementation Plan (v2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement V-JEPA as a first-class citizen in vLLM-Omni with native stage types, shared Vision IOProcessor infrastructure, and action-conditioned prediction.

**Architecture:** Two-stage pipeline (jepa_encoder → jepa_predictor) with VisionIOProcessor handling video decode and patchification. Uses SharedMemoryConnector for inter-stage latent handoff and DMA-BUF for zero-copy GPU memory transfer.

**Tech Stack:** Python 3.10+, PyTorch 2.x, vLLM, vLLM-Omni, FFmpeg (CPU fallback), NVDEC/VA-API (GPU decode)

**Design Spec:** `docs/superpowers/specs/2026-04-20-vjepa-pipeline-design.md`

---

## Repository Strategy

| Layer | Location | Purpose |
|-------|----------|---------|
| **Orchestration** | top-level/ | Entry point, PLAN.md, integration tests, environment configs |
| **Core Primitives** | vllm/ (feature/jepa-integration) | IsAttentionFree protocol enhancements, IOProcessor base hooks |
| **Stage Logic** | vllm-omni/ (feature/jepa-stages) | jepa_encoder/jepa_predictor stage types, OmniOrchestrator extensions |
| **V-JEPA Plugin** | vllm-jepa/ (top-level folder) | VisionIOProcessor, decode backends, V-JEPA model weights |

---

## File Structure

```
# Top-level (orchestration + plugin)
vllm-jepa-research/
├── vllm-jepa/                          # V-JEPA Plugin (NEW)
│   ├── __init__.py
│   ├── io_processor/
│   │   ├── vision.py                   # VisionIOProcessor
│   │   ├── frame_buffer.py             # FrameBuffer
│   │   ├── patch_profile.py            # PatchProfile
│   │   └── predictor.py                # PredictorIOProcessor
│   ├── backends/
│   │   ├── base.py                     # DecodeBackend ABC
│   │   ├── ffmpeg.py                   # FFmpegBackend
│   │   ├── nvdec.py                    # NVDECBackend (stub)
│   │   └── vaapi.py                    # VAAPIBackend (stub)
│   ├── types.py
│   └── setup.py                        # Plugin entry points
├── tests/                              # Integration tests
│   └── test_integration.py
└── PLAN.md

# vllm/ child repo (feature/jepa-integration branch)
vllm/
└── vllm/
    └── model_executor/
        └── models/
            └── interfaces.py           # IsAttentionFree protocol (existing)

# vllm-omni/ child repo (feature/jepa-stages branch)
vllm-omni/
├── vllm_omni/
│   ├── config/
│   │   └── stage_config.py             # Add jepa_encoder, jepa_predictor
│   ├── model_executor/
│   │   ├── models/
│   │   │   └── vjepa/                  # NEW: V-JEPA models
│   │   │       ├── __init__.py
│   │   │       ├── encoder.py          # VJepaEncoder
│   │   │       ├── predictor.py        # VJepaPredictor
│   │   │       └── pipeline.yaml
│   │   └── stage_input_processors/
│   │       └── vjepa.py                # async_chunk processor
│   └── worker/
│       └── jepa_worker.py              # JepaEncoderWorker, JepaPredictorWorker
```

---

## Phase 1: Plugin Foundation (vllm-jepa/)

### Task 1: Plugin Scaffolding

**Location:** `vllm-jepa/`

**Files:**
- Create: `vllm-jepa/__init__.py`
- Create: `vllm-jepa/types.py`
- Create: `vllm-jepa/setup.py`

- [ ] **Step 1: Create plugin directory structure**

```bash
cd /Users/fzdarsky/Development/vllm-jepa-research
mkdir -p vllm-jepa/{io_processor,backends}
touch vllm-jepa/__init__.py
touch vllm-jepa/io_processor/__init__.py
touch vllm-jepa/backends/__init__.py
```

- [ ] **Step 2: Create types.py**

```python
# vllm-jepa/types.py
"""Shared type definitions for vllm-jepa plugin."""

from dataclasses import dataclass
from typing import Literal
import torch


@dataclass
class VideoInput:
    """Input for VisionIOProcessor."""
    source: str
    source_type: Literal["path", "url", "bytes"]
    stride: int = 8
    num_frames: int = 16


@dataclass
class TubeletBatch:
    """Output from VisionIOProcessor."""
    tubelets: torch.Tensor  # (B, N, C, T, H, W)
    profile: str
    frame_indices: list[int]
```

- [ ] **Step 3: Create __init__.py with plugin registration**

```python
# vllm-jepa/__init__.py
"""V-JEPA integration plugin for vLLM-Omni."""

__version__ = "0.1.0"


def register_vision() -> str:
    """Register VisionIOProcessor plugin."""
    return "vllm_jepa.io_processor.vision.VisionIOProcessor"
```

- [ ] **Step 4: Create setup.py**

```python
# vllm-jepa/setup.py
from setuptools import setup, find_packages

setup(
    name="vllm-jepa",
    version="0.1.0",
    packages=find_packages(),
    install_requires=["torch>=2.0", "av>=10.0", "numpy>=1.24"],
    entry_points={
        "vllm.io_processor_plugins": [
            "vision_jepa = vllm_jepa:register_vision",
        ],
    },
)
```

- [ ] **Step 5: Verify structure**

```bash
find vllm-jepa -type f -name "*.py"
```

- [ ] **Step 6: Commit**

```bash
git add vllm-jepa/
git commit -m "feat(vllm-jepa): scaffold plugin package"
```

---

### Task 2: PatchProfile

**Location:** `vllm-jepa/io_processor/`

**Files:**
- Create: `vllm-jepa/io_processor/patch_profile.py`
- Create: `tests/test_patch_profile.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_patch_profile.py
import pytest
from vllm_jepa.io_processor.patch_profile import PatchProfile


def test_vjepa_profile():
    profile = PatchProfile.vjepa()
    assert profile.temporal_size == 2
    assert profile.spatial_size == (16, 16)
    assert profile.name == "vjepa"


def test_clip_profile():
    profile = PatchProfile.clip()
    assert profile.temporal_size == 1
    assert profile.spatial_size == (14, 14)


def test_from_name():
    profile = PatchProfile.from_name("vjepa")
    assert profile.name == "vjepa"


def test_from_name_unknown_raises():
    with pytest.raises(ValueError):
        PatchProfile.from_name("unknown")
```

- [ ] **Step 2: Run test (expect fail)**

```bash
cd /Users/fzdarsky/Development/vllm-jepa-research
PYTHONPATH=vllm-jepa python -m pytest tests/test_patch_profile.py -v
```

- [ ] **Step 3: Implement PatchProfile**

```python
# vllm-jepa/io_processor/patch_profile.py
from dataclasses import dataclass


@dataclass(frozen=True)
class PatchProfile:
    """Patch format configuration for profile-aware patching."""
    name: str
    temporal_size: int
    spatial_size: tuple[int, int]
    
    @classmethod
    def vjepa(cls) -> "PatchProfile":
        return cls(name="vjepa", temporal_size=2, spatial_size=(16, 16))
    
    @classmethod
    def clip(cls) -> "PatchProfile":
        return cls(name="clip", temporal_size=1, spatial_size=(14, 14))
    
    @classmethod
    def from_name(cls, name: str) -> "PatchProfile":
        profiles = {"vjepa": cls.vjepa, "clip": cls.clip}
        if name not in profiles:
            raise ValueError(f"Unknown profile: {name}")
        return profiles[name]()
```

- [ ] **Step 4: Run test (expect pass)**

```bash
PYTHONPATH=vllm-jepa python -m pytest tests/test_patch_profile.py -v
```

- [ ] **Step 5: Commit**

```bash
git add vllm-jepa/io_processor/patch_profile.py tests/test_patch_profile.py
git commit -m "feat(io_processor): add PatchProfile"
```

---

### Task 3: FrameBuffer

**Location:** `vllm-jepa/io_processor/`

**Files:**
- Create: `vllm-jepa/io_processor/frame_buffer.py`
- Create: `tests/test_frame_buffer.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_frame_buffer.py
import pytest
import torch
from vllm_jepa.io_processor.frame_buffer import FrameBuffer


def test_init_defaults():
    buffer = FrameBuffer()
    assert buffer.num_frames == 16
    assert buffer.stride == 8


def test_not_ready_insufficient():
    buffer = FrameBuffer(num_frames=16)
    for _ in range(15):
        buffer.add_frame(torch.randn(3, 224, 224))
    assert buffer.ready() is False


def test_ready_sufficient():
    buffer = FrameBuffer(num_frames=16)
    for _ in range(16):
        buffer.add_frame(torch.randn(3, 224, 224))
    assert buffer.ready() is True


def test_consume_shape():
    buffer = FrameBuffer(num_frames=16)
    for _ in range(16):
        buffer.add_frame(torch.randn(3, 224, 224))
    clip = buffer.consume()
    assert clip.shape == (16, 3, 224, 224)


def test_consume_advances():
    buffer = FrameBuffer(num_frames=16, stride=8)
    for _ in range(16):
        buffer.add_frame(torch.randn(3, 224, 224))
    buffer.consume()
    assert buffer.frame_count == 8


def test_flush_pads():
    buffer = FrameBuffer(num_frames=16)
    for _ in range(10):
        buffer.add_frame(torch.randn(3, 224, 224))
    clip = buffer.flush()
    assert clip.shape == (16, 3, 224, 224)


def test_flush_empty():
    buffer = FrameBuffer()
    assert buffer.flush() is None
```

- [ ] **Step 2: Run test (expect fail)**

```bash
PYTHONPATH=vllm-jepa python -m pytest tests/test_frame_buffer.py -v
```

- [ ] **Step 3: Implement FrameBuffer**

```python
# vllm-jepa/io_processor/frame_buffer.py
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
```

- [ ] **Step 4: Run test (expect pass)**

```bash
PYTHONPATH=vllm-jepa python -m pytest tests/test_frame_buffer.py -v
```

- [ ] **Step 5: Commit**

```bash
git add vllm-jepa/io_processor/frame_buffer.py tests/test_frame_buffer.py
git commit -m "feat(io_processor): add FrameBuffer"
```

---

### Task 4: DecodeBackend Base + FFmpeg

**Location:** `vllm-jepa/backends/`

**Files:**
- Create: `vllm-jepa/backends/base.py`
- Create: `vllm-jepa/backends/ffmpeg.py`
- Create: `tests/test_backends.py`

- [ ] **Step 1: Write failing test**

```python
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


def test_ffmpeg_is_available_with_ffmpeg():
    with patch("shutil.which", return_value="/usr/bin/ffmpeg"):
        assert FFmpegBackend.is_available() is True


def test_ffmpeg_is_available_without():
    with patch("shutil.which", return_value=None):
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
```

- [ ] **Step 2: Run test (expect fail)**

```bash
PYTHONPATH=vllm-jepa python -m pytest tests/test_backends.py -v
```

- [ ] **Step 3: Implement base.py**

```python
# vllm-jepa/backends/base.py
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
```

- [ ] **Step 4: Implement ffmpeg.py**

```python
# vllm-jepa/backends/ffmpeg.py
import shutil
import asyncio
from typing import Optional
import torch

from vllm_jepa.backends.base import DecodeBackend


class FFmpegBackend(DecodeBackend):
    """CPU fallback using PyAV."""
    
    @classmethod
    def is_available(cls) -> bool:
        return shutil.which("ffmpeg") is not None
    
    async def decode_async(self, source: str, num_frames: Optional[int] = None) -> list[torch.Tensor]:
        return await asyncio.to_thread(self.decode_sync, source, num_frames)
    
    def decode_sync(self, source: str, num_frames: Optional[int] = None) -> list[torch.Tensor]:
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
```

- [ ] **Step 5: Run test (expect pass)**

```bash
PYTHONPATH=vllm-jepa python -m pytest tests/test_backends.py -v
```

- [ ] **Step 6: Commit**

```bash
git add vllm-jepa/backends/*.py tests/test_backends.py
git commit -m "feat(backends): add DecodeBackend + FFmpegBackend"
```

---

### Task 5: Backend Registry

**Location:** `vllm-jepa/backends/`

**Files:**
- Modify: `vllm-jepa/backends/__init__.py`
- Create: `vllm-jepa/backends/nvdec.py` (stub)
- Create: `vllm-jepa/backends/vaapi.py` (stub)

- [ ] **Step 1: Add test to test_backends.py**

```python
# Append to tests/test_backends.py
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
```

- [ ] **Step 2: Create stub backends**

```python
# vllm-jepa/backends/nvdec.py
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
```

```python
# vllm-jepa/backends/vaapi.py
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
```

- [ ] **Step 3: Implement registry in __init__.py**

```python
# vllm-jepa/backends/__init__.py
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
```

- [ ] **Step 4: Run tests (expect pass)**

```bash
PYTHONPATH=vllm-jepa python -m pytest tests/test_backends.py -v
```

- [ ] **Step 5: Commit**

```bash
git add vllm-jepa/backends/*.py tests/test_backends.py
git commit -m "feat(backends): add registry with auto-detect fallback"
```

---

### Task 6: VisionIOProcessor

**Location:** `vllm-jepa/io_processor/`

**Files:**
- Create: `vllm-jepa/io_processor/vision.py`
- Create: `tests/test_vision_io_processor.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_vision_io_processor.py
import pytest
import torch
from unittest.mock import MagicMock, patch

from vllm_jepa.io_processor.vision import VisionIOProcessor
from vllm_jepa.io_processor.patch_profile import PatchProfile
from vllm_jepa.types import VideoInput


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
```

- [ ] **Step 2: Run test (expect fail)**

```bash
PYTHONPATH=vllm-jepa python -m pytest tests/test_vision_io_processor.py -v
```

- [ ] **Step 3: Implement VisionIOProcessor**

```python
# vllm-jepa/io_processor/vision.py
from typing import Optional, Any
import torch

from vllm_jepa.io_processor.patch_profile import PatchProfile
from vllm_jepa.io_processor.frame_buffer import FrameBuffer
from vllm_jepa.backends import get_backend
from vllm_jepa.types import VideoInput


class VisionIOProcessor:
    """Shared Vision IOProcessor with profile-aware patching."""
    
    def __init__(self, patch_profile: Optional[PatchProfile] = None, backend_name: Optional[str] = None):
        self.patch_profile = patch_profile or PatchProfile.vjepa()
        self.backend = get_backend(backend_name)
        self._buffers: dict[str, FrameBuffer] = {}
    
    def _get_buffer(self, request_id: str) -> FrameBuffer:
        if request_id not in self._buffers:
            self._buffers[request_id] = FrameBuffer()
        return self._buffers[request_id]
    
    def _patchify(self, frames: torch.Tensor, profile: PatchProfile) -> torch.Tensor:
        T, C, H, W = frames.shape
        t, (h, w) = profile.temporal_size, profile.spatial_size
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
        tubelets = self._patchify(clip, profile)
        
        return [{"prompt_token_ids": [1], "multi_modal_data": {"image": {"tubelets": tubelets, "profile": profile.name}}}]
```

- [ ] **Step 4: Update io_processor __init__.py**

```python
# vllm-jepa/io_processor/__init__.py
from vllm_jepa.io_processor.patch_profile import PatchProfile
from vllm_jepa.io_processor.frame_buffer import FrameBuffer
from vllm_jepa.io_processor.vision import VisionIOProcessor

__all__ = ["PatchProfile", "FrameBuffer", "VisionIOProcessor"]
```

- [ ] **Step 5: Run test (expect pass)**

```bash
PYTHONPATH=vllm-jepa python -m pytest tests/test_vision_io_processor.py -v
```

- [ ] **Step 6: Commit**

```bash
git add vllm-jepa/io_processor/*.py tests/test_vision_io_processor.py
git commit -m "feat(io_processor): add VisionIOProcessor"
```

---

## Phase 2: Stage Logic (vllm-omni/)

### Task 7: Create Feature Branch in vllm-omni

**Location:** `vllm-omni/`

- [ ] **Step 1: Create feature branch**

```bash
cd /Users/fzdarsky/Development/vllm-jepa-research/vllm-omni
git checkout -b feature/jepa-stages
```

- [ ] **Step 2: Verify branch**

```bash
git branch --show-current
```

Expected: `feature/jepa-stages`

---

### Task 8: JEPA Stage Type Registration

**Location:** `vllm-omni/vllm_omni/config/`

**Files:**
- Modify: `vllm-omni/vllm_omni/config/stage_config.py`

- [ ] **Step 1: Identify stage_type enum location**

```bash
grep -n "stage_type" vllm-omni/vllm_omni/config/stage_config.py | head -20
```

- [ ] **Step 2: Add jepa stage types**

Add to StageType enum (or equivalent):
```python
# In stage_config.py, add to stage types
JEPA_ENCODER = "jepa_encoder"
JEPA_PREDICTOR = "jepa_predictor"
```

- [ ] **Step 3: Commit**

```bash
cd vllm-omni
git add vllm_omni/config/stage_config.py
git commit -m "feat(config): add jepa_encoder and jepa_predictor stage types"
```

---

### Task 9: V-JEPA Model Directory

**Location:** `vllm-omni/vllm_omni/model_executor/models/vjepa/`

**Files:**
- Create: `vllm-omni/vllm_omni/model_executor/models/vjepa/__init__.py`
- Create: `vllm-omni/vllm_omni/model_executor/models/vjepa/encoder.py`
- Create: `vllm-omni/vllm_omni/model_executor/models/vjepa/predictor.py`
- Create: `vllm-omni/vllm_omni/model_executor/models/vjepa/pipeline.yaml`

- [ ] **Step 1: Create directory**

```bash
mkdir -p vllm-omni/vllm_omni/model_executor/models/vjepa
```

- [ ] **Step 2: Create encoder.py**

```python
# vllm-omni/vllm_omni/model_executor/models/vjepa/encoder.py
"""V-JEPA Encoder stage model."""

import torch
from torch import nn


class VJepaEncoder(nn.Module):
    """Vision Encoder with profile-aware input handling.
    
    Implements IsAttentionFree to bypass KV-cache scheduling.
    """
    supports_multimodal_raw_input_only = True
    is_attention_free = True
    is_pooling_model = True
    
    def __init__(self, config):
        super().__init__()
        # Placeholder: Load actual ViT from config
        self.embed_dim = getattr(config, "embed_dim", 1024)
    
    def forward(self, input_ids=None, positions=None, **kwargs):
        """Forward: tubelets → latents."""
        tubelets = kwargs.get("tubelets")
        if tubelets is None:
            raise ValueError("tubelets required in kwargs")
        
        # Placeholder: actual ViT forward
        B = tubelets.shape[0]
        latents = torch.randn(B, 4097, self.embed_dim, device=tubelets.device)
        return latents
```

- [ ] **Step 3: Create predictor.py**

```python
# vllm-omni/vllm_omni/model_executor/models/vjepa/predictor.py
"""V-JEPA Predictor stage model."""

import torch
from torch import nn


class VJepaPredictor(nn.Module):
    """Predictor with action conditioning.
    
    input_sources: [0, -1]
    - 0: Context latents from encoder
    - -1: Action tensor from request
    """
    supports_multimodal_raw_input_only = True
    is_attention_free = True
    
    def __init__(self, config):
        super().__init__()
        self.num_classes = getattr(config, "num_classes", 400)
        self.head = nn.Linear(1024, self.num_classes)
    
    def forward(self, input_ids=None, positions=None, **kwargs):
        """Forward: latents + action → predictions."""
        latents = kwargs.get("latents")
        action = kwargs.get("action")  # Zeros for PoC
        
        if latents is None:
            raise ValueError("latents required in kwargs")
        
        # Placeholder: pool and classify
        pooled = latents.mean(dim=1)  # (B, embed_dim)
        logits = self.head(pooled)
        return logits
```

- [ ] **Step 4: Create pipeline.yaml**

```yaml
# vllm-omni/vllm_omni/model_executor/models/vjepa/pipeline.yaml
model_type: vjepa2
async_chunk: true

stages:
  - stage_id: 0
    stage_type: jepa_encoder
    model_stage: encoder
    engine_args:
      model_arch: VJepaEncoder
      skip_tokenizer_init: true
      engine_output_type: latent
    output_connectors:
      to_stage_1: shm_connector

  - stage_id: 1
    stage_type: jepa_predictor
    model_stage: predictor
    input_sources: [0, -1]
    engine_args:
      model_arch: VJepaPredictor
      skip_tokenizer_init: true
      engine_output_type: prediction
    input_connectors:
      from_stage_0: shm_connector
    final_output: true

connectors:
  shm_connector:
    name: SharedMemoryConnector
    extra:
      shm_threshold_bytes: 131072
      connector_get_sleep_s: 0.001
```

- [ ] **Step 5: Commit**

```bash
cd vllm-omni
git add vllm_omni/model_executor/models/vjepa/
git commit -m "feat(models): add V-JEPA encoder and predictor models"
```

---

### Task 10: async_chunk Processor

**Location:** `vllm-omni/vllm_omni/model_executor/stage_input_processors/`

**Files:**
- Create: `vllm-omni/vllm_omni/model_executor/stage_input_processors/vjepa.py`

- [ ] **Step 1: Create processor**

```python
# vllm-omni/vllm_omni/model_executor/stage_input_processors/vjepa.py
"""Async chunk processor for V-JEPA encoder → predictor streaming."""

from typing import Any, Optional
import torch


def encoder_to_predictor_chunk(
    transfer_manager: Any,
    pooling_output: Optional[dict[str, Any]],
    request: Any,
    is_finished: bool = False,
    stride: int = 8,
) -> Optional[dict[str, Any]]:
    """Accumulate encoder latents until stride threshold."""
    request_id = request.external_req_id
    
    if request_id not in transfer_manager.request_payload:
        transfer_manager.request_payload[request_id] = {
            "latent_buffer": [],
            "frames_accumulated": 0,
        }
    
    payload = transfer_manager.request_payload[request_id]
    
    if pooling_output and "latents" in pooling_output:
        payload["latent_buffer"].append(pooling_output["latents"])
        payload["frames_accumulated"] += 1
    
    if payload["frames_accumulated"] < stride and not is_finished:
        return None
    
    if not payload["latent_buffer"]:
        return None
    
    latents = torch.cat(payload["latent_buffer"], dim=0)
    payload["latent_buffer"].clear()
    payload["frames_accumulated"] = 0
    
    return {"latents": latents, "finished": is_finished}
```

- [ ] **Step 2: Commit**

```bash
cd vllm-omni
git add vllm_omni/model_executor/stage_input_processors/vjepa.py
git commit -m "feat(processors): add V-JEPA async_chunk processor"
```

---

## Phase 3: Integration Testing

### Task 11: Integration Test

**Location:** `tests/`

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write integration test**

```python
# tests/test_integration.py
"""Integration tests for V-JEPA pipeline."""

import pytest
import torch
from unittest.mock import MagicMock, patch

from vllm_jepa.io_processor import VisionIOProcessor, PatchProfile
from vllm_jepa.types import VideoInput


def test_full_pipeline_shapes():
    """Test tensor shapes through vision → encoder → predictor."""
    with patch("vllm_jepa.io_processor.vision.get_backend") as mock:
        backend = MagicMock()
        backend.decode_sync.return_value = [torch.randn(3, 224, 224) for _ in range(16)]
        mock.return_value = backend
        
        processor = VisionIOProcessor()
        result = processor.pre_process(VideoInput("test.mp4", "path"), "req-1")
        
        tubelets = result[0]["multi_modal_data"]["image"]["tubelets"]
        # V-JEPA: (N, C, T, H, W) where N = (16/2) * (224/16) * (224/16) = 8 * 14 * 14 = 1568
        assert tubelets.dim() == 5
        assert tubelets.shape[2] == 2  # temporal
        assert tubelets.shape[3] == 16  # spatial h
        assert tubelets.shape[4] == 16  # spatial w
```

- [ ] **Step 2: Run all tests**

```bash
cd /Users/fzdarsky/Development/vllm-jepa-research
PYTHONPATH=vllm-jepa python -m pytest tests/ -v
```

- [ ] **Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add integration tests for V-JEPA pipeline"
```

---

## Phase 4: Documentation Update

### Task 12: Update PLAN.md

- [ ] **Step 1: Update PLAN.md status**

```bash
# Update Phase A status in PLAN.md
```

- [ ] **Step 2: Commit all changes**

```bash
git add PLAN.md
git commit -m "docs: mark Steps 3+4 implementation complete"
```

---

## Summary

| Phase | Tasks | Location |
|-------|-------|----------|
| 1. Plugin Foundation | Tasks 1-6 | vllm-jepa/ |
| 2. Stage Logic | Tasks 7-10 | vllm-omni/ (feature branch) |
| 3. Integration | Task 11 | tests/ |
| 4. Documentation | Task 12 | top-level |

**Total Tasks:** 12
**Estimated LOC:** ~600

**Next Steps After Implementation:**
1. Run benchmarks vs vjepa2-demo baseline
2. Implement NVDEC backend (GPU decode)
3. Add DMA-BUF integration for zero-copy
4. Create PRs for vllm-omni feature branch
