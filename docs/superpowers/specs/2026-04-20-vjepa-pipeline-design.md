# V-JEPA Multi-Stage Pipeline + Vision IOProcessor Design Spec

> **Status:** Ready for Implementation  
> **Created:** 2026-04-20  
> **Updated:** 2026-04-22  
> **Phase A Steps:** 3 (Multi-stage Pipeline) + 4 (Vision IOProcessor) + 6 (Benchmarking + Streaming API)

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
| **Shared Schema (Priority 1)** | | |
| MVM Schema | `vllm_jepa/ingest/core/schema.py` | MVMHeader dataclass, stable keys |
| BIC Parser | `vllm_jepa/ingest/core/parser.py` | Zero-copy frame parsing |
| **Ingest Gateway** | | |
| WebSocket Handler | `vllm_jepa/ingest/websocket.py` | /v1/omni/streams endpoint |
| UDS Transport | `vllm_jepa/ingest/transport/uds.py` | Phase A IPC |
| SHM Transport | `vllm_jepa/ingest/transport/shm.py` | Phase B IPC (FD handoff) |
| **VisionIOProcessor** | | |
| VisionIOProcessor | `vllm_jepa/io_processor/vision.py` | Main IOProcessor class |
| FrameBuffer | `vllm_jepa/io_processor/frame_buffer.py` | GPU frame accumulator |
| SensorStacker | `vllm_jepa/io_processor/sensor_stacker.py` | Stereo/multi-sensor fusion |
| Decode Backends | `vllm_jepa/backends/{nvdec,vaapi,ffmpeg}.py` | Pluggable decoders |
| **Stage Graph** | | |
| VJepaEncoder | `vllm_jepa/models/encoder.py` | Stage 0 model |
| VJepaPredictor | `vllm_jepa/models/predictor.py` | Stage 1 model |
| Pipeline Config | `vllm_jepa/configs/pipeline.yaml` | Stage graph definition |
| Chunk Processor | `vllm_jepa/processors/async_chunk.py` | async_chunk handler |
| **Observability** | | |
| OTel Instrumentation | `vllm_jepa/tracing/jwmsp.py` | JWMSP span decorators |

---

## 9. Implementation Order

### Phase A.1: Shared Schema (Priority 1)

- **`vllm_jepa.ingest.core`** — MVMHeader dataclass, stable keys, zero-dep
- **BIC parser** with `memoryview` for zero-copy payload handling
- **Unit tests** for encode/decode round-trip

### Phase A.2: UDS-based Ingest (Priority 2)

- **UDS transport** — Gateway ↔ VisionIOProcessor over `/run/vllm-jepa/ingest.sock`
- **WebSocket endpoint** `/v1/omni/streams` with session lifecycle
- **Control packet flow** — upstream backpressure signaling

### Phase A.3: VisionIOProcessor (Priority 3)

- **VisionIOProcessor base** with FFmpeg fallback (CPU-only first)
- **FrameBuffer** with stride=8 logic
- **SensorStackingBuffer** for stereo/multi-sensor timestamp-aligned fusion
- **Action embedding extraction** from `action_offset` in video payloads (2-AC)

### Phase A.4: Stage Graph (Steps 3-4)

- **VJepaEncoder** with IsAttentionFree protocol (variable input channels for stacked sensors)
- **VJepaPredictor** with action conditioning
- **Pipeline YAML** and stage graph integration
- **SharedMemoryConnector** inter-stage handoff

### Phase A.5: Benchmarking (Step 6)

- **JWMSP span instrumentation** in all layers
- **Benchmark harness** adapting vjepa2-demo tooling
- **Baseline comparison** vs 188ms target

### Phase B: Optimizations (if latency > 120ms)

- **SHM transport** with FD handoff (if `input_decode` > 5ms)
- **NVDEC backend** (GPU decode)
- **DMA-BUF integration** (zero-copy GPU memory)

---

## 10. Subgoal 6: Benchmarking Strategy

### Context

Phase A Step 6 requires benchmarking vLLM-Omni JEPA support against the vjepa2-demo baseline. The goal is **apples-to-apples comparison** using the same methodology (JWMSP) and tooling where possible.

### vjepa2-demo Benchmark Tooling

The existing `vjepa2-demo/benchmark/` infrastructure provides:

| Component | Purpose |
| --------- | ------- |
| `benchmark.py` | Orchestrates inference requests, collects OTel traces from Jaeger |
| `METHODOLOGY.md` | JWMSP (JEPA World Model Streaming Performance) spec |
| `BENCHMARKS.md` | Baseline results (g6.xlarge: 188ms, m4-pro/MPS: 637ms) |

**JWMSP Required Spans:**

```text
input_receive → input_open → input_decode → input_preprocess → 
jepa_encode → jepa_predict → jepa_pool → output_postprocess
```

**L_comp Calculation:** Sum of all span durations  
**RTF Calculation:** L_algo / L_comp (must be ≥ 1.0 for real-time)

**API Endpoint:** `POST /v2/models/vjepa2/infer` with multipart form (video file upload)

> **Note:** vLLM-Omni will use WebSocket streaming via `/v1/omni/streams` with BIC framing (see Section 11). The benchmark tool will be adapted to support both APIs.

### vLLM OpenTelemetry Support (Current State)

| Feature | Status | Notes |
| ------- | ------ | ----- |
| OTel infrastructure | ✅ Present | `vllm/vllm/tracing/` module |
| `@instrument` decorator | ✅ Available | Auto-span creation |
| Request-level spans | ✅ Present | `llm_request` span |
| OTLP export | ✅ Configurable | `--otlp-traces-endpoint` |
| Detailed traces | ✅ Optional | `--collect-detailed-traces` |
| JWMSP spans | ❌ Missing | LLM-focused (TTFT, prefill, decode) |

**Existing vLLM span attributes:**

- `gen_ai.latency.time_to_first_token`
- `gen_ai.latency.time_in_queue`
- `gen_ai.latency.prefill`
- `gen_ai.latency.decode`
- `gen_ai.usage.input_tokens` / `output_tokens`

### Gap Analysis

| Requirement | vjepa2-demo | vLLM-Omni | Resolution |
| ----------- | ----------- | --------- | ---------- |
| JWMSP span names | ✅ Full set | ❌ Missing | Add spans to JEPA stages |
| Jaeger export | ✅ Native | ✅ Via OTLP | Compatible |
| Video ingest | Multipart POST | WebSocket + BIC | Adapt benchmark client |
| Streaming support | WebSocket binary | WebSocket + BIC | Native fit |
| L_comp calculation | ✅ Computed | ❌ Not computed | Benchmark tool handles |
| RTF calculation | ✅ Computed | ❌ Not computed | Benchmark tool handles |

### Recommended Approach

**Option A: Extend vLLM-Omni with JWMSP Spans (Recommended)**

Add JWMSP-compatible spans directly to vllm-omni JEPA stages:

```python
# In VisionIOProcessor.pre_process
with tracer.start_span("input_decode") as span:
    frames = self.backend.decode_sync(...)
    
with tracer.start_span("input_preprocess") as span:
    tubelets = self._patchify(...)

# In VJepaEncoder.forward
with tracer.start_span("jepa_encode") as span:
    latents = self.vit(embeddings)

# In VJepaPredictor.forward  
with tracer.start_span("jepa_predict") as span:
    predicted = self.predictor(latents, action)
    
with tracer.start_span("jepa_pool") as span:
    pooled = self.pooler(predicted)
```

### Implementation Tasks (Option A)

1. **Add JWMSP spans to Ingest Gateway**
   - `input_receive`: WebSocket frame receipt in `/v1/omni/streams`
   - `input_open`: BIC frame parsing
2. **Add JWMSP spans to VisionIOProcessor**
   - `input_decode`: Around backend.decode_sync()
   - `input_preprocess`: Around _patchify()
3. **Add JWMSP spans to VJepaEncoder**
   - `jepa_encode`: Around ViT forward pass
4. **Add JWMSP spans to VJepaPredictor**
   - `jepa_predict`: Around predictor forward
   - `jepa_pool`: Around pooler
   - `output_postprocess`: Around head/logits
5. **Implement `/v1/omni/streams` endpoint**
   - WebSocket handler with BIC framing (see Section 11)
   - Session lifecycle management
   - JSON prediction events back to client
6. **Configure Jaeger export**
   - Start vLLM-Omni with `--otlp-traces-endpoint`
   - Verify spans appear in Jaeger UI
7. **Adapt benchmark tooling**
   - Create BIC-compatible benchmark client
   - Stream video frames via WebSocket
   - Compare L_comp results with vjepa2-demo baseline (188ms)

### Verification

```bash
# Start Jaeger
docker run -d --name jaeger -p 16686:16686 -p 4317:4317 jaegertracing/all-in-one

# Start vLLM-Omni with JEPA
python -m vllm.entrypoints.openai.api_server \
  --model facebook/vjepa2-vitl-fpc16-256-ssv2 \
  --otlp-traces-endpoint http://localhost:4317 \
  --collect-detailed-traces

# Run benchmark (WebSocket + BIC)
cd vjepa2-demo/benchmark
python benchmark.py \
  --endpoint ws://localhost:8000/v1/omni/streams \
  --protocol bic \
  --jaeger-url http://localhost:16686

# Compare results
# Baseline (vjepa2-demo g6.xlarge): L_comp = 188ms
# Target (vllm-omni g6.xlarge): L_comp < 120ms
```

---

## 11. Streaming API Architecture

### Context

Phase A benchmarking requires a production-grade streaming API that:

- Supports apples-to-apples comparison with vjepa2-demo
- Enables multi-modal inputs (video, audio, actions) over a single connection
- Minimizes latency through binary encoding and zero-copy payload handling
- Is upstreamable to vLLM/vLLM-Omni

### Three-Layer Architecture

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Layer A: Ingest Gateway                              │
│                    WebSocket terminator (Phase A)                           │
│                    Future: MoQ, RTSP, SRT support                           │
│                                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐                      │
│  │  WebSocket  │    │   (MoQ)     │    │  (RTSP)     │                      │
│  │  /v1/omni/  │    │   Future    │    │  Future     │                      │
│  │   streams   │    │             │    │             │                      │
│  └──────┬──────┘    └──────┬──────┘    └──────┬──────┘                      │
│         │                  │                  │                             │
│         └──────────────────┼──────────────────┘                             │
│                            │ BIC frames + control packets                   │
└────────────────────────────┼────────────────────────────────────────────────┘
                             │
                    ┌────────┴────────┐
                    │  IPC Boundary   │
                    │  Phase A: UDS   │
                    │  Phase B: SHM   │
                    │  (FD handoff)   │
                    └────────┬────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     Layer B: VisionIOProcessor                              │
│                    (vLLM-JEPA Plugin)                                       │
│                                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐   │
│  │  BIC Parser │───►│   Decode    │───►│ FrameBuffer │───►│  Patchify   │   │
│  │  (core lib) │    │   Backend   │    │  + Stacker  │    │ + Normalize │   │
│  └─────────────┘    └─────────────┘    └─────────────┘    └──────┬──────┘   │
│                                                                  │          │
│  Backpressure: Drop oldest + send control packet upstream        │          │
│  Multi-sensor: Stack same-timestamp frames for early fusion      │          │
└──────────────────────────────────────────────────────────────────┼──────────┘
                                                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      Layer C: Stage Graph                                   │
│                    (vLLM-Omni modifications)                                │
│                                                                             │
│  ┌─────────────────────┐         ┌─────────────────────┐                    │
│  │    Stage 0:         │  SHM    │    Stage 1:         │                    │
│  │    jepa_encoder     │────────►│    jepa_predictor   │                    │
│  │    (ViT + Flash)    │ <10ms   │    (Action + Pool)  │                    │
│  └─────────────────────┘         └─────────────────────┘                    │
└─────────────────────────────────────────────────────────────────────────────┘
```

### IPC Protocol Evolution (Gateway ↔ VisionIOProcessor)

**Modular Monolith approach:** Process isolation with zero-copy promotion path.

| Phase | IPC Method | Latency | When to Use |
| ----- | ---------- | ------- | ----------- |
| A (Default) | Unix Domain Socket (UDS) | ~1-2ms | Development, profiling |
| B (Optimized) | Shared Memory + FD handoff | <0.1ms | If `input_decode` > 5ms |

**Phase A: UDS Transport**

```python
# Gateway sends BIC frame over UDS
sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect("/run/vllm-jepa/ingest.sock")
sock.sendall(bic_frame)
```

**Phase B: SHM Promotion (if latency threshold exceeded)**

```python
# Gateway creates memfd, writes payload, sends FD over UDS
fd = memfd_create("bic_payload", 0)
os.write(fd, payload)
send_fd_over_unix_socket(sock, fd, metadata_json)

# VisionIOProcessor receives FD, mmaps directly
fd = recv_fd_from_unix_socket(sock)
payload = mmap.mmap(fd, length, access=mmap.ACCESS_READ)
```

**Promotion trigger:** If profiling shows `input_decode` span > 5ms consistently, implement SHM path.

### Shared Schema Library: `vllm_jepa.ingest.core`

**Purpose:** Single source-of-truth for BIC parsing to prevent binary misalignment and segfaults between Gateway and VisionIOProcessor.

**Package structure:**

```text
vllm_jepa/
└── ingest/
    └── core/
        ├── __init__.py      # Public API
        ├── schema.py        # MVM dataclass + constants
        ├── parser.py        # BIC frame parser
        └── py.typed         # PEP 561 marker
```

**Zero-dependency constraint:** Only stdlib imports (`struct`, `json`, `dataclasses`, `typing`).

**Import pattern (both Gateway and VisionIOProcessor):**

```python
from vllm_jepa.ingest.core import MVMHeader, parse_bic_frame, encode_bic_frame
```

### Bitstream Ingest Contract (BIC)

Binary framing pattern for zero-copy payload handling:

```text
┌──────────────────┬─────────────────────────┬────────────────────────────────┐
│  4 bytes (LE)    │  Variable length        │  Variable length               │
│  Header Length   │  JSON Metadata          │  Binary Payload                │
├──────────────────┼─────────────────────────┼────────────────────────────────┤
│  uint32          │  UTF-8 JSON             │  Raw bytes (codec-specific)    │
│  e.g., 0x80      │  128 bytes of metadata  │  H.264 NAL units, PCM, etc.    │
└──────────────────┴─────────────────────────┴────────────────────────────────┘
```

### Minimum Viable Metadata (MVM) Schema

**Stable API contract:** These keys are frozen and MUST NOT change without a version bump.

| Field | Type | Required | Description |
| ----- | ---- | -------- | ----------- |
| `session_id` | string | ✓ | UUID for session lifecycle |
| `seq` | uint64 | ✓ | Monotonically increasing packet index |
| `timestamp_us` | int64 | ✓ | Microsecond-resolution session clock (1kHz+ safe) |
| `type` | string | ✓ | `video`, `action`, `audio`, `config`, `control` |
| `sensor_id` | string | | Source identifier (e.g., `cam_left`, `cam_right`) |
| `encoding` | string | | Payload format (`h264`, `hevc`, `raw`, `pcm`) |
| `modality` | string | | Architectural hint (`vision`, `control`, `audio`, `proprioception`) |

**Action-conditioning fields (for `type: "video"` with embedded action):**

| Field | Type | Description |
| ----- | ---- | ----------- |
| `action_dim` | int | Dimensionality of action vector |
| `action_offset` | int | Byte offset in payload where action tensor starts |

**Control packet fields (for `type: "control"`):**

| Field | Type | Description |
| ----- | ---- | ----------- |
| `control_cmd` | string | Command: `rate_limit`, `pause`, `resume`, `ack` |
| `target_fps` | int | Requested framerate (for `rate_limit`) |
| `target_bitrate_kbps` | int | Requested bitrate in kbps (for `rate_limit`) |

### Unified Endpoint: `/v1/omni/streams`

**Design principle:** Single logical endpoint, multiple transports. The BIC framing is the unifying interface — transport selection happens at connection time, not via different paths.

| Transport | Connection Method | Phase |
| --------- | ----------------- | ----- |
| WebSocket | `GET /v1/omni/streams` + `Upgrade: websocket` | A |
| WebTransport | `GET /v1/omni/streams` + HTTP/3 CONNECT | Future |
| MoQ | QUIC connection, BIC over MoQ streams | Future |
| RTSP | `rtsp://host/v1/omni/streams` (same path semantics) | Future |
| SRT | Direct socket, BIC framing on wire | Future |

**Phase A scope:** WebSocket transport only; same endpoint supports future transports.

**Connection lifecycle:**

1. Client opens WebSocket to `/v1/omni/streams`
2. Server sends `session.created` JSON message with `session_id`
3. Client sends binary BIC frames (video, action, etc.)
4. Server sends JSON prediction events
5. Either side closes connection

**Server → Client events:**

```json
{"event": "session.created", "session_id": "..."}
{"event": "prediction", "seq": 42, "logits": [...], "label": "waving hand"}
{"event": "error", "code": "DECODE_FAILED", "message": "..."}
{"event": "control", "control_cmd": "rate_limit", "target_fps": 15}
```

### Sensor Stacking (Stereo/3D Fusion)

**Problem:** Robotics systems often have stereo cameras (`cam_left`, `cam_right`) that must be fused early for depth reasoning.

**Solution:** The `VisionIOProcessor` implements **timestamp-aligned stacking** for same-timestamp multi-sensor frames.

**Output shape transformation:**

- Single camera: `(C, H, W)` → `(C, H, W)`
- Stereo pair: `cam_left (C, H, W)` + `cam_right (C, H, W)` → `(2*C, H, W)`
- Quad camera: → `(4*C, H, W)`

**Stage 0 adaptation:** The `VJepaEncoder` must accept variable input channels for early-fusion spatial reasoning.

### Control Packets & External Backpressure

**Problem:** Internal "drop oldest frames" is reactive. Robots benefit from proactive rate adjustment at the source.

**Bidirectional signaling flow:**

```text
Robot/Sender                    Gateway                      VisionIOProcessor
     │                             │                                │
     │──── video frames ──────────►│                                │
     │                             │──── BIC frames over UDS ──────►│
     │                             │                                │
     │                             │◄──── control: rate_limit ──────│
     │◄──── control: rate_limit ───│       (buffer > 80%)           │
     │                             │                                │
     │  [reduce fps/bitrate]       │                                │
     │                             │                                │
     │──── video (lower rate) ────►│                                │
```

**Gateway forwards to client:** The Gateway receives control packets over UDS and forwards them as WebSocket JSON events.

### Design Decisions

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| Phase A protocol | WebSocket-only | Simplest path to benchmark; add MoQ/RTSP later |
| Phase A IPC | Unix Domain Socket | Process isolation, simple debugging |
| Phase B IPC | SHM + FD handoff | Zero-copy if UDS latency > 5ms |
| Multi-sensor handling | Timestamp-aligned stacking | Early fusion for stereo/3D depth reasoning |
| Backpressure strategy | Drop + upstream control | Real-time priority + proactive source rate limiting |
| Frame encoding | Length-prefixed JSON + binary | Extensible metadata; zero-copy payload |
| Payload handling | memoryview | No copy to VisionIOProcessor |
| Schema library | `vllm_jepa.ingest.core` | Single source-of-truth, prevents binary drift |

### Integration with Benchmarking

The BIC design enables direct JWMSP span injection:

```python
# In Ingest Gateway
with tracer.start_span("input_receive") as span:
    data = await websocket.receive_bytes()
    metadata, payload = parse_bic_frame(data)
    span.set_attribute("seq", metadata["seq"])

# In VisionIOProcessor
with tracer.start_span("input_decode") as span:
    frames = self.backend.decode_sync(payload, metadata["encoding"])
```

**Benchmark workflow:**

1. Start vLLM-Omni with `--otlp-traces-endpoint`
2. Connect benchmark client via WebSocket
3. Stream video as BIC frames
4. Collect JWMSP spans from Jaeger
5. Calculate L_comp, compare to vjepa2-demo baseline (188ms)

---

## 12. References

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
