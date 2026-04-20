# V-JEPA Multi-Stage Pipeline + Vision IOProcessor Design Spec

> **Status:** Ready for Implementation  
> **Created:** 2026-04-20  
> **Phase A Steps:** 3 (Multi-stage Pipeline) + 4 (Vision IOProcessor)

---

## 1. Context

### Why This Design

Red Hat's vLLM-Omni is the strategic multi-modal inference backbone. This design integrates V-JEPA as a first-class citizen by:

1. **Defining native stage types** (`jepa_encoder`, `jepa_predictor`) that avoid LLM sampling overhead
2. **Creating shared Vision IOProcessor infrastructure** with pluggable decode backends
3. **Enabling action-conditioned prediction** via `input_sources: [0, -1]` pattern

### Success Metric

**Primary:** Reduce L_comp from 188ms to **<120ms** on g6.xlarge (L4 GPU)

| Stage | Baseline (ms) | Target (ms) | Optimization |
| ----- | ------------- | ----------- | ------------ |
| input_decode | 10.2 | ~2 | NVDEC GPU decode |
| input_preprocess | 34.8 | ~10 | CV-CUDA + DMA-BUF |
| jepa_encode | 123.2 | ~70 | Flash Attention |
| jepa_pool | 15.4 | ~10 | Fused with predictor |
| inter_stage | N/A | <10 | SharedMemoryConnector |
| **Total L_comp** | **187.6** | **<120** | **36% reduction** |

---

## 2. Architecture Overview

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           vLLM-Omni Orchestrator                            │
│                    (Request routing, async_chunk streaming)                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
        ┌─────────────────────────────┼─────────────────────────────┐
        │                             │                             │
        ▼                             ▼                             ▼
┌────────────────────┐   DMA-BUF  ┌───────────────────┐   SHM    ┌───────────────────┐
│  VisionIOProcessor │ ─────────► │   Stage 0:        │ ───────► │   Stage 1:        │
│                    │  tubelets  │   jepa_encoder    │  latents │   jepa_predictor  │
│  ├── NVDEC         │            │                   │          │                   │
│  ├── VA-API        │            │   ViT + Flash     │          │   Action input    │
│  └── FFmpeg        │            │   IsAttentionFree │          │   Pooler + Head   │
│                    │            │                   │          │                   │
│  FrameBuffer       │            │   output_type:    │          │   input_sources:  │
│  (stride=8)        │            │     latent        │          │     [0, -1]       │
└────────────────────┘            └───────────────────┘          └───────────────────┘
        │                                                               │
        │◄────────────── Action tensor (multi_modal_data.action) ──────►│
        │                         (zeros for PoC)                       │
```

**Key Design Decisions:**

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| Stage types | New `jepa_encoder`, `jepa_predictor` | Avoid LLM sampling overhead |
| Action injection | `input_sources: [0, -1]` | -1 = external action tensor |
| Backend selection | Auto-detect fallback chain | NVDEC → VA-API → FFmpeg |
| Zero-copy | DMA-BUF abstraction | Linux-first, works on Jetson |
| FrameBuffer | Inside VisionIOProcessor | Managed via custom_process_input_func |
| Orchestration | SharedMemoryConnector + async_chunk | Proven Qwen3-TTS patterns |

---

## 3. Component: VisionIOProcessor

### 3.1 Interface

```python
@dataclass
class PatchProfile:
    """Configuration for output patch format."""
    name: str                    # "vjepa", "clip", "siglip"
    temporal_size: int           # 2 for V-JEPA tubelets, 1 for CLIP frames
    spatial_size: tuple[int,int] # (16, 16) for V-JEPA, (14, 14) for CLIP
    
    @classmethod
    def vjepa(cls) -> "PatchProfile":
        return cls(name="vjepa", temporal_size=2, spatial_size=(16, 16))
    
    @classmethod
    def clip(cls) -> "PatchProfile":
        return cls(name="clip", temporal_size=1, spatial_size=(14, 14))


class VisionIOProcessor(IOProcessor[VideoInput, TubeletBatch]):
    """
    Shared Vision IOProcessor with profile-aware patching.
    
    Outputs:
    - V-JEPA profile: 3D tubelets (T=2, H=16, W=16)
    - CLIP profile: 2D patches (H=14, W=14) [future]
    """
    
    def __init__(
        self,
        vllm_config: VllmConfig,
        renderer: BaseRenderer,
        patch_profile: PatchProfile = PatchProfile.vjepa(),
    ):
        super().__init__(vllm_config, renderer)
        self.patch_profile = patch_profile
        self.backend = self._select_backend()  # Auto-detect
        self.frame_buffers: dict[str, FrameBuffer] = {}
    
    def _select_backend(self) -> DecodeBackend:
        """Auto-detect: NVDEC → VA-API → FFmpeg fallback."""
        if NVDECBackend.is_available():
            return NVDECBackend()
        if VAAPIBackend.is_available():
            return VAAPIBackend()
        return FFmpegBackend()
    
    async def pre_process_async(
        self,
        prompt: VideoInput,
        request_id: str | None = None,
        profile_hint: str | None = None,
        **kwargs,
    ) -> list[dict]:
        """GPU-pipelined decode + profile-aware patchification."""
        profile = (
            PatchProfile.from_name(profile_hint) 
            if profile_hint else self.patch_profile
        )
        
        # 1. Decode to GPU (DMA-BUF)
        vram_handle = await self.backend.decode_async(prompt.source)
        
        # 2. Import to PyTorch tensor
        frames_gpu = self._import_dmabuf(vram_handle)
        
        # 3. Accumulate in FrameBuffer
        buffer = self._get_or_create_buffer(request_id)
        buffer.add_frames(frames_gpu)
        
        # 4. Patchify according to profile
        if not buffer.ready(profile.temporal_size):
            return []  # Accumulating
        
        patches = self._patchify(
            buffer.consume(profile.temporal_size),
            profile.spatial_size,
            profile.temporal_size,
        )
        
        return [{
            "prompt_token_ids": [1],
            "multi_modal_data": {
                "image": {
                    "tubelets": patches,
                    "profile": profile.name,
                }
            }
        }]
```

### 3.2 Pluggable Decode Backends

```python
class DecodeBackend(ABC):
    """Abstract base for video decode backends."""
    
    @abstractmethod
    async def decode_async(self, source: VideoSource) -> DMABufHandle:
        """Decode frames, return VRAM handle (DMA-BUF)."""
        ...
    
    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Check if backend available on current hardware."""
        ...

class NVDECBackend(DecodeBackend):
    """NVIDIA hardware video decoder."""
    ...

class VAAPIBackend(DecodeBackend):
    """VA-API (AMD/Intel) video decoder."""
    ...

class FFmpegBackend(DecodeBackend):
    """CPU fallback via FFmpeg."""
    ...
```

### 3.3 FrameBuffer

```python
class FrameBuffer:
    """GPU-resident frame accumulator with stride-based clip yield."""
    
    def __init__(self, num_frames: int = 16, stride: int = 8):
        self.num_frames = num_frames
        self.stride = stride
        self._frames: list[torch.Tensor] = []  # GPU tensors
        self._next_clip_start: int = 0
    
    def add_frames(self, frames: torch.Tensor) -> None:
        """Add frames to buffer (GPU tensors)."""
        self._frames.append(frames)
    
    def ready(self, temporal_size: int) -> bool:
        """Check if enough frames for one clip."""
        return len(self._frames) >= self.num_frames
    
    def consume(self, temporal_size: int) -> torch.Tensor:
        """Return clip frames, advance by stride."""
        clip = torch.stack(self._frames[:self.num_frames])
        self._frames = self._frames[self.stride:]
        return clip
```

### 3.4 Plugin Registration

```python
# setup.py
entry_points={
    "vllm.io_processor_plugins": [
        "vision_jepa = vllm_jepa.io_processor:register_vision",
    ],
    "vllm_jepa.decode_backends": [
        "nvdec = vllm_jepa.backends.nvdec:NVDECBackend",
        "vaapi = vllm_jepa.backends.vaapi:VAAPIBackend",
        "ffmpeg = vllm_jepa.backends.ffmpeg:FFmpegBackend",
    ],
}
```

---

## 4. Component: Stage 0 (jepa_encoder)

### 4.1 Pipeline Configuration

```yaml
- stage_id: 0
  stage_type: jepa_encoder
  model_stage: encoder
  
  engine_args:
    model_arch: VJepaEncoder
    skip_tokenizer_init: true
    engine_output_type: latent
    trust_remote_code: true
    
  output_connectors:
    to_stage_1: shm_connector
```

### 4.2 Model Implementation

```python
@attn_type("flash")
@MULTIMODAL_REGISTRY.register_processor(...)
class VJepaEncoder(nn.Module, IsAttentionFree, SupportsMultiModal):
    """
    Vision Encoder stage with profile-aware input handling.
    
    Implements IsAttentionFree to bypass KV-cache scheduling.
    """
    supports_multimodal_raw_input_only = True
    is_attention_free = True
    is_pooling_model = True
    
    def __init__(self, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.vit = self._load_vit(vllm_config)
        self.pooler = IdentityPooler()
        
        self.patch_embedders = {
            "vjepa": TubeletEmbedding(temporal=2, spatial=(16, 16)),
            "clip": PatchEmbedding(spatial=(14, 14)),
        }
    
    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Profile-aware forward: tubelets/patches → latents."""
        profile = kwargs.get("profile", "vjepa")
        
        if profile == "vjepa":
            tubelets = kwargs["tubelets"]
            embeddings = self.patch_embedders["vjepa"](tubelets)
        elif profile == "clip":
            patches = kwargs["patches"]
            embeddings = self.patch_embedders["clip"](patches)
        else:
            raise ValueError(f"Unknown profile: {profile}")
        
        latents = self.vit(embeddings)
        return latents
```

### 4.3 Worker Implementation

```python
class JepaEncoderWorker(WorkerBase):
    """
    Worker for jepa_encoder stage.
    
    Key differences from AR worker:
    - No token sampling
    - No KV-cache management (IsAttentionFree)
    - Batches by frames, not tokens
    """
    
    def execute_model(self, model_input: ModelInput) -> LatentOutput:
        latents = self.model(**model_input.multimodal_kwargs)
        return LatentOutput(latents=latents, request_ids=model_input.request_ids)
```

---

## 5. Component: Stage 1 (jepa_predictor)

### 5.1 Pipeline Configuration

```yaml
- stage_id: 1
  stage_type: jepa_predictor
  model_stage: predictor
  
  input_sources: [0, -1]  # 0=latents, -1=action
  
  engine_args:
    model_arch: VJepaPredictor
    skip_tokenizer_init: true
    engine_output_type: prediction
    trust_remote_code: true
    
  input_connectors:
    from_stage_0: shm_connector
    
  final_output: true
  final_output_type: prediction
```

### 5.2 Model Implementation

```python
class VJepaPredictor(nn.Module, IsAttentionFree, SupportsMultiModal):
    """
    V-JEPA Predictor with action conditioning.
    
    input_sources: [0, -1]
    - 0: Context latents from encoder
    - -1: Action tensor from request (zeros for PoC)
    """
    supports_multimodal_raw_input_only = True
    is_attention_free = True
    
    def __init__(self, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.predictor = self._load_predictor(vllm_config)
        self.pooler = AttentionPooler()
        self.head = ClassificationHead(num_classes=400)
    
    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> PredictionOutput:
        latents = kwargs["latents"]
        action = kwargs["action"]  # Zeros for PoC
        
        predicted = self.predictor(latents, action)
        pooled = self.pooler(predicted)
        logits = self.head(pooled)
        
        return PredictionOutput(logits=logits)
```

### 5.3 Predictor IOProcessor (Action Extraction)

```python
class PredictorIOProcessor(IOProcessor[LatentInput, PredictionOutput]):
    """
    IOProcessor for jepa_predictor stage.
    
    Extracts action tensor from multimodal_data (source -1).
    """
    
    def pre_process(
        self,
        prompt: LatentInput,
        request_id: str | None = None,
        **kwargs,
    ) -> dict:
        action = prompt.multi_modal_data.get("action", None)
        if action is None:
            action = torch.zeros(
                prompt.latents.shape[0],
                self.action_dim,
                device=prompt.latents.device,
            )
        
        return {
            "prompt_token_ids": [1],
            "multi_modal_data": {
                "latents": prompt.latents,
                "action": action,
            }
        }
```

---

## 6. Inter-Stage Communication

### 6.1 SharedMemoryConnector

```yaml
connectors:
  shm_connector:
    name: SharedMemoryConnector
    extra:
      shm_threshold_bytes: 131072
      codec_streaming: true
      connector_get_sleep_s: 0.001
      connector_get_max_wait: 500
```

### 6.2 async_chunk Processor

```python
def encoder_to_predictor_chunk(
    transfer_manager: OmniChunkTransferAdapter,
    pooling_output: dict[str, Any] | None,
    request: Request,
    is_finished: bool = False,
) -> dict[str, Any] | None:
    """
    Async chunk processor for encoder → predictor streaming.
    
    Delivers predictions every ~94ms (stride=8 @ 12fps equivalent).
    """
    request_id = request.external_req_id
    
    if request_id not in transfer_manager.request_payload:
        transfer_manager.request_payload[request_id] = {
            "latent_buffer": [],
            "frames_accumulated": 0,
        }
    
    payload = transfer_manager.request_payload[request_id]
    
    if pooling_output is not None and "latents" in pooling_output:
        payload["latent_buffer"].append(pooling_output["latents"])
        payload["frames_accumulated"] += 1
    
    stride = 8
    if payload["frames_accumulated"] < stride and not is_finished:
        return None
    
    latents_batch = torch.cat(payload["latent_buffer"], dim=0)
    payload["latent_buffer"].clear()
    payload["frames_accumulated"] = 0
    
    return {
        "latents": latents_batch,
        "finished": is_finished,
    }
```

---

## 7. Verification

### 7.1 Unit Tests

```python
def test_framebuffer_stride_accumulation():
    buffer = FrameBuffer(num_frames=16, stride=8)
    for i in range(16):
        buffer.add_frames(mock_frame())
    assert buffer.ready(2) == True

def test_vjepa_profile_tubelets():
    profile = PatchProfile.vjepa()
    assert profile.temporal_size == 2
    assert profile.spatial_size == (16, 16)

def test_backend_fallback_chain():
    with mock_nvdec_unavailable():
        with mock_vaapi_unavailable():
            processor = VisionIOProcessor(config)
            assert isinstance(processor.backend, FFmpegBackend)
```

### 7.2 Integration Tests

```python
def test_nvdec_to_tubelet_pipeline(gpu_fixture):
    processor = VisionIOProcessor(config, profile=PatchProfile.vjepa())
    result = await processor.pre_process_async(video_input)
    
    assert "tubelets" in result[0]["multi_modal_data"]
    assert result[0]["multi_modal_data"]["tubelets"].device.type == "cuda"

def test_encoder_to_predictor_latency(gpu_fixture):
    latents = torch.randn(1, 4097, 1024, device="cuda")
    
    start = time.perf_counter()
    connector.put("stage_0", "stage_1", "key", latents)
    received, _ = connector.get("stage_0", "stage_1", "key")
    elapsed_ms = (time.perf_counter() - start) * 1000
    
    assert elapsed_ms < 10
```

### 7.3 End-to-End Benchmark

```python
def benchmark_lcomp(video_path: str, num_requests: int = 20):
    llm = LLM(
        model="vjepa-vit-l",
        io_processor_plugin="vision_jepa",
        pipeline_config="vjepa_pipeline.yaml",
    )
    
    latencies = []
    for _ in range(num_requests):
        start = time.perf_counter()
        result = llm.encode(video_input, pooling_task="vjepa")
        latencies.append((time.perf_counter() - start) * 1000)
    
    assert np.mean(latencies) < 120
```

### 7.4 Hardware Targets

| Hardware | Purpose | Expected L_comp |
| -------- | ------- | --------------- |
| g6.xlarge (L4) | Primary benchmark | <120ms |
| A100 | Production profiling | <80ms |
| Jetson Orin | Edge validation | <200ms |

---

## 8. Critical Files

| Component | Path | Purpose |
| --------- | ---- | ------- |
| VisionIOProcessor | `vllm_jepa/io_processor/vision.py` | Main IOProcessor class |
| Decode Backends | `vllm_jepa/backends/{nvdec,vaapi,ffmpeg}.py` | Pluggable decoders |
| FrameBuffer | `vllm_jepa/io_processor/frame_buffer.py` | GPU frame accumulator |
| VJepaEncoder | `vllm_jepa/models/encoder.py` | Stage 0 model |
| VJepaPredictor | `vllm_jepa/models/predictor.py` | Stage 1 model |
| Pipeline Config | `vllm_jepa/configs/pipeline.yaml` | Stage graph definition |
| Chunk Processor | `vllm_jepa/processors/async_chunk.py` | async_chunk handler |

---

## 9. Implementation Order

1. **VisionIOProcessor base** with FFmpeg fallback (CPU-only first)
2. **FrameBuffer** with stride=8 logic
3. **VJepaEncoder** with IsAttentionFree protocol
4. **VJepaPredictor** with action stub
5. **Pipeline YAML** and stage graph integration
6. **SharedMemoryConnector** inter-stage handoff
7. **NVDEC backend** (GPU decode)
8. **DMA-BUF integration** (zero-copy)
9. **Benchmarking** vs target

---

## 10. References

### vLLM-Omni Patterns

- `vllm_omni/model_executor/models/qwen3_tts/pipeline.yaml` — Multi-stage reference
- `vllm_omni/distributed/omni_connectors/shm_connector.py` — SHM connector
- `vllm_omni/model_executor/stage_input_processors/qwen3_tts.py` — async_chunk

### vLLM IOProcessor Patterns

- `vllm/tests/plugins/prithvi_io_processor_plugin/` — Plugin registration
- `vllm/model_executor/models/terratorch.py` — IsAttentionFree, SupportsMultiModal

### vjepa2-demo Baseline

- `vjepa2-demo/app/model.py` — Current inference
- `vjepa2-demo/app/pipeline.py` — FrameBuffer pattern
- `vjepa2-demo/benchmark/results/` — Latency measurements
