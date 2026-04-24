# V-JEPA Multi-Stage Pipeline Design Spec

> **Status:** Architecture Revision (GStreamer-based)  
> **Created:** 2026-04-20  
> **Updated:** 2026-04-24  
> **Current:** GStreamer Pipeline + vLLM-Omni Integration

---

## 0. Research Findings (2026-04-23)

### Non-AR Model Support in vLLM/vLLM-Omni

Research into existing non-autoregressive model patterns reveals:

**vLLM Core Patterns:**

| Protocol | Purpose | Examples |
| -------- | ------- | -------- |
| `IsAttentionFree` | No KV-cache, constant state | Mamba, Terratorch, V-JEPA |
| `is_pooling_model` | Embedding/scoring output | BERT, ColBERT, Terratorch |
| `SupportsMultiModal` | Raw tensor input | Terratorch, V-JEPA |
| `HasInnerState` | Internal state (SSMs) | Mamba, Jamba |

**Runner Types:** `"generate"` (AR), `"pooling"` (embeddings), `"draft"` (speculative)

**Key Reference:** Prithvi/Terratorch geospatial model (`vllm/model_executor/models/terratorch.py`)

- Uses IOProcessor plugin for GeoTIFF preprocessing
- Sets `is_pooling_model = True`, `is_attention_free = True`
- Custom multimodal processor handles band normalization

### vLLM-Omni Stage Architecture

**Worker Types:**

| Type | Scheduler | Use Case |
| ---- | --------- | -------- |
| `"ar"` | OmniARScheduler | Token-by-token, KV-cache |
| `"generation"` | OmniGenerationScheduler | One-shot batch, no KV-cache |

**Recommendation:** Both JEPA stages should use `worker_type: "generation"` since they process entire clips/batches in one forward pass without autoregressive decoding.

### World Model RFC (#1987)

The [World Model Support RFC](https://github.com/vllm-project/vllm-omni/issues/1987) targets:

- **Robotics** (DreamZero, Motus, Pi0, OpenVLA) - 7Hz control loops
- **Interactive video** (Genie 3, HunYuan World, Cosmos WFM)

**Does NOT explicitly mention JEPA**, but architecture aligns well:

- Action conditioning via `input_sources: [0, -1]`
- Stateful sessions for multi-turn inference
- Streaming I/O for real-time control

**V-JEPA 2-AC** (action-conditioned variant) trained on 62 hours of robot data achieves zero-shot Franka arm control - direct relevance to RFC goals.

### World Model RFC (#1987) Deep Dive

**Status:** Active development, DreamZero integration in progress (PR #2162)

**Key Architectural Decisions:**

| Aspect | RFC Proposal | Our Current Design | Alignment |
| ------ | ------------ | ----------------- | --------- |
| Streaming API | `/v1/world/stream` (WebSocket, multi-turn) | GStreamer pipeline + OmniConnector | Different approach (media-native) |
| Wire format | MessagePack + NumPy (OpenPI) | GStreamer buffers + DMA-BUF | Native media handling |
| Session state | Preallocated KV buffer, reset on full | FrameBuffer with stride | Similar sliding window concept |
| Action I/O | First-class modality | `input_sources: [0, -1]` + NTP sync | Aligned |

**Proposed APIs (from RFC):**

1. **OpenPI-style WebSocket** (`/v1/realtime/robot/openpi`)
   - MessagePack binary serialization
   - Observation dict: `{observation/image, observation/state, prompt}`
   - Response: `{actions: [action_horizon, action_dim]}`
   - Already implemented for DreamZero

2. **LeRobot-style API** (planned, @matchyc)
   - HuggingFace ecosystem compatibility
   - Dataset/platform integration

3. **REST API** (`/v1/world/predict`) - P0 MVP

**Stateful Session Management:**

- Multi-turn context accumulation (not single-turn like TTS)
- Sliding window with `local_attn_size` parameter
- Reset when buffer full (model forgets history)
- Could become generic infrastructure for TTS + World Model + future apps

**DreamZero Integration Pattern (PR #2162):**

```text
Stage: diffusion
Worker: CFG parallel (2 GPUs)
Input: robot_obs (multi-view images + state)
Output: action predictions
Endpoint: ws://host:8000/v1/realtime/robot/openpi
```

**Collaboration Opportunities:**

1. **Generic session framework** - RFC discusses making SessionStore reusable across TTS, World Model, and future real-time apps. Our FrameBuffer/session design could contribute.

2. **Action modality** - Our `input_sources: [0, -1]` pattern for action injection aligns with RFC's action I/O requirements.

3. **API compatibility** - Consider supporting OpenPI msgpack format alongside GStreamer ingest, or provide translation layer.

4. **Stage-based pipeline** - RFC mentions "multiple stages or sub-models" for real-time diffusion (comment from @asukaqaq-s), which aligns with our encoder→predictor design.

### API Alignment Strategy

#### Robotics Inference API Landscape

Three major APIs exist for real-time robotics inference:

**1. LeRobot Async Inference (HuggingFace)**

| Aspect | Details |
| ------ | ------- |
| **Endpoint** | `PolicyServer` on configurable host:port (default 8080) |
| **Transport** | gRPC (HTTP/2 + Protocol Buffers) |
| **Architecture** | `PolicyServer` (GPU) ↔ `RobotClient` (robot) |
| **Serialization** | Protocol Buffers (binary, schema-defined) |
| **Latency** | ~5× faster than REST, sub-100ms round-trip |
| **Streaming** | Bidirectional gRPC streaming |
| **Multi-camera** | Handles multiple camera feeds in single request |
| **Models** | π0, π0-FAST, π0.5, GR00T N1.5, SmolVLA, ACT, OpenVLA |

**Observation format:**

```python
observation = {
    "observation.images.front": tensor([C, H, W]),  # uint8, resized
    "observation.images.wrist": tensor([C, H, W]),
    "observation.state": tensor([...]),  # proprioceptive
    "task": "Pick up the red block"
}
```

**Action output:** `(action_horizon, action_dim)` chunks with queue-based execution

**Key innovation:** Decoupled prediction/execution with `chunk_size_threshold` triggering new inference when queue drops below threshold.

**References:**

- [LeRobot Async Docs](https://huggingface.co/docs/lerobot/en/async)
- [Async Robot Inference Blog](https://huggingface.co/blog/async-robot-inference)
- [GitHub (23k+ stars)](https://github.com/huggingface/lerobot)

---

**2. OpenPI (Physical Intelligence)**

| Aspect | Details |
| ------ | ------- |
| **Endpoint** | `serve_policy.py` on configurable port (default 8000) |
| **Transport** | WebSocket |
| **Architecture** | Policy server ↔ WebSocket client |
| **Serialization** | Inferred: numpy arrays via websocket binary frames |
| **Models** | π₀, π₀-FAST, π₀.5 |

**Observation format:**

```python
observation = {
    "observation/image": uint8_array,      # 224×224, resized+padded
    "observation/wrist_image": uint8_array,
    "observation/state": float_array,      # unnormalized, server normalizes
    "prompt": "task instruction"
}
```

**Action output:** `client.infer(observation)["actions"]` → `(action_horizon, action_dim)`

**References:**

- [OpenPI Remote Inference](https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md)
- [GitHub](https://github.com/Physical-Intelligence/openpi)

---

**3. GStreamer / vLLM-Omni (Our Design)**

| Aspect | Details |
| ------ | ------- |
| **Ingest** | GStreamer pipeline (PyGObject) |
| **Sources** | v4l2src, rtspsrc, nvarguscamerasrc, filesrc |
| **Architecture** | GStreamer → VisionIOProcessor → OmniConnector → Stage Graph |
| **HW Acceleration** | NVDEC, VA-API, software fallback (auto-selected) |
| **Zero-copy** | DMA-BUF from appsink → PyTorch CUDA tensor |
| **Models** | V-JEPA 2, V-JEPA 2-AC (action-conditioned) |

**Pipeline flow:**

```text
sources → decodebin (auto HW) → compositor → appsink → DMA-BUF → OmniConnector
```

---

#### Comparison Matrix

| Feature | LeRobot (gRPC) | OpenPI (WebSocket) | GStreamer (Our Design) |
| ------- | -------------- | ----------------- | ---------------------- |
| **Transport** | gRPC/HTTP2 | WebSocket | GStreamer pipeline |
| **Serialization** | Protobuf | Numpy/binary | Native GstBuffer + DMA-BUF |
| **Schema** | `.proto` files | Python dicts | GstMeta for actions |
| **Latency** | ~5× faster than REST | WebSocket-native | Zero-copy native |
| **Video streaming** | Not primary use | Not primary use | **Primary use case** |
| **Multi-modal** | Images + state | Images + state | Video + audio + actions |
| **Action chunking** | Native (queue) | Native (horizon) | Via predictor stage |
| **HW decode** | Re-encodes images | Re-encodes images | Native HW decode (NVDEC/VA-API) |
| **Backpressure** | gRPC flow control | Manual | Native appsink flow control |
| **Ecosystem** | HuggingFace | Physical Intelligence | vLLM-Omni |

---

#### Key Architectural Differences

**LeRobot vs Our Design:**

- LeRobot optimizes for **low-latency control loops** (7Hz robotics)
- We optimize for **video streaming** (30fps, multi-sensor, H.264/HEVC)
- LeRobot's action queue pattern aligns with our FrameBuffer stride concept

**OpenPI vs Our Design:**

- OpenPI uses simple dict-based observations (good for single-frame inference)
- We use session-based streaming with temporal context (16-frame clips)
- OpenPI targets fine-tuned policies; we target foundation model inference at scale

**Camera assumptions (critical difference):**

| Scenario | Camera Type | Encoding | Best API |
| -------- | ----------- | -------- | -------- |
| Direct-attached robot | USB/CSI/ZED | None (raw frames) | LeRobot/OpenPI or GStreamer |
| IP cameras over network | RTSP | H.264/HEVC | GStreamer rtspsrc |
| Video file analysis | Stored media | H.264/HEVC/AV1 | GStreamer filesrc |
| Remote robot over WAN | Network | H.264 (bandwidth) | GStreamer rtspsrc |
| Edge robot (local) | USB/CSI | None | GStreamer v4l2src/nvargus |

LeRobot/OpenPI assume direct-attached cameras (USB webcams, ZED stereo, CSI) that deliver raw frames via V4L2 or vendor SDK. No H.264 encoding involved.

**GStreamer unifies all source types** — v4l2src for USB, nvarguscamerasrc for CSI, rtspsrc for IP cameras, filesrc for stored media. Hardware acceleration is auto-selected via decodebin.

---

#### Decision: GStreamer Primary + Multi-Protocol Frontends (Future)

GStreamer handles all media ingest natively. For robotics API compatibility (Phase C), we'll add protocol adapters:

```text
┌─────────────────────────────────────────────────────────────┐
│                    Protocol Adapters (Phase C)              │
├─────────────┬─────────────┬─────────────────────────────────┤
│ gRPC/LeRobot│ OpenPI/WS   │ Future: WebSocket streaming     │
│ /v1/lerobot/│ /v1/openpi/ │                                 │
│ policy      │ infer       │                                 │
└──────┬──────┴──────┬──────┴─────────────────────────────────┘
       │             │
       └─────────────┘
               │
               ▼
    ┌─────────────────────┐
    │  GStreamer Pipeline │  ← All sources unified here
    │  (VisionIOProcessor)│
    └──────────┬──────────┘
               │
               ▼
    ┌─────────────────────┐
    │  OmniConnector      │  ← To Stage 0
    └─────────────────────┘
```

**Rationale:**

1. **GStreamer is primary** — Native media handling, HW acceleration, all source types
2. **LeRobot compatibility (Phase C)** — gRPC frontend for HuggingFace ecosystem
3. **OpenPI compatibility (Phase C)** — WebSocket frontend for π0 users
4. **Internal unification** — All protocols feed into GStreamer pipeline

#### Phase C: Multi-Protocol Support (Future)

| Task | Description | Priority |
| ---- | ----------- | -------- |
| C.1 | LeRobot gRPC frontend (`/v1/lerobot/policy`) | High |
| C.2 | Map LeRobot observation dict to MVM schema | High |
| C.3 | OpenPI WebSocket frontend (`/v1/openpi/infer`) | Medium |
| C.4 | Action chunk queue (LeRobot pattern) | Medium |
| C.5 | Protocol negotiation at connection time | Low |

### Upstream Contribution Path

Based on RFC alignment analysis, our recommended upstream contribution sequence:

1. **Participate in RFC discussion** - Comment on vllm-project/vllm-omni#1987 with V-JEPA 2-AC capabilities and GStreamer-based design
2. **Contribute session infrastructure** - FrameBuffer/stride-based clip extraction could generalize to TTS + World Model
3. **Add JEPA stage types** - Submit PR adding `jepa_encoder`, `jepa_predictor` to StageType enum
4. **Propose VisionIOProcessor pattern** - GStreamer-based IOProcessor for media ingest could benefit other vision models

### Integration Approach

Based on research, the recommended approach is:

1. **Use existing vLLM-Omni infrastructure** - Don't reinvent; align with existing `jepa_encoder`/`jepa_predictor` stage types
2. **Worker type: `generation`** - Both stages use OmniGenerationScheduler for one-shot batch inference
3. **Model registration** - Add to `_OMNI_MODELS` in `vllm_omni/model_executor/models/registry.py`
4. **Pipeline mapping** - Add `"vjepa2": "vjepa"` to `StageConfigFactory.PIPELINE_MODELS`

### Updated Pipeline Configuration

```yaml
# vllm-omni/vllm_omni/model_executor/models/vjepa/pipeline.yaml
model_type: vjepa2
async_chunk: true

stages:
  - stage_id: 0
    stage_type: jepa_encoder
    model_stage: encoder
    worker_type: generation  # Non-AR one-shot
    scheduler_cls: vllm_omni.core.sched.omni_generation_scheduler.OmniGenerationScheduler
    is_comprehension: true
    engine_args:
      model_arch: VJepaEncoder
      skip_tokenizer_init: true
      enforce_eager: true  # No CUDA graphs for IsAttentionFree
      engine_output_type: latent
      custom_process_next_stage_input_func: vllm_omni.model_executor.stage_input_processors.vjepa.encoder_to_predictor_chunk
    output_connectors:
      to_stage_1: shm_connector

  - stage_id: 1
    stage_type: jepa_predictor
    model_stage: predictor
    worker_type: generation
    scheduler_cls: vllm_omni.core.sched.omni_generation_scheduler.OmniGenerationScheduler
    input_sources: [0, -1]  # 0=latents, -1=action from request
    final_output: true
    final_output_type: prediction
    engine_args:
      model_arch: VJepaPredictor
      skip_tokenizer_init: true
      enforce_eager: true
      engine_output_type: prediction
    input_connectors:
      from_stage_0: shm_connector

connectors:
  shm_connector:
    name: SharedMemoryConnector
    extra:
      shm_threshold_bytes: 131072
      connector_get_sleep_s: 0.001
      connector_get_max_wait: 500
```

### Critical Files to Modify in vLLM-Omni

| File | Change |
| ---- | ------ |
| `vllm_omni/model_executor/models/registry.py` | Add VJepaEncoder, VJepaPredictor to `_OMNI_MODELS` |
| `vllm_omni/config/stage_config.py` | Add `"vjepa2": "vjepa"` to `PIPELINE_MODELS` |
| `vllm_omni/model_executor/models/vjepa/pipeline.yaml` | Update with worker_type, scheduler_cls |
| `vllm_omni/model_executor/models/vjepa/encoder.py` | Full ViT implementation |
| `vllm_omni/model_executor/models/vjepa/predictor.py` | Action conditioning + pooling |
| `vllm_omni/model_executor/stage_input_processors/vjepa.py` | Action extraction for input_sources[-1] |

---

## 1. Context

### Why This Design

Red Hat's vLLM-Omni is the strategic multi-modal inference backbone. This design integrates V-JEPA as a first-class citizen by:

1. **Using GStreamer for media ingest** — Battle-tested, hardware-accelerated, supports all source types
2. **Leveraging `generation` worker type** for non-AR one-shot inference
3. **Moving preprocessing into Stage 0** — FrameBuffer, patchify, normalize co-located with ViT
4. **NTP-synchronized action conditioning** via `input_sources: [0, -1]` pattern

### Key Insight: Camera Assumptions

| Scenario | Camera Type | Encoding | Best Approach |
| -------- | ----------- | -------- | ------------- |
| Direct-attached robot | USB/CSI/ZED | None (raw frames) | GStreamer v4l2src/nvargus |
| IP cameras over network | RTSP | H.264/HEVC | GStreamer rtspsrc + HW decode |
| Video file analysis | Stored media | H.264/HEVC/AV1 | GStreamer filesrc + decodebin |
| Remote robot over WAN | Network | H.264 (bandwidth) | GStreamer + compositor |

GStreamer unifies all source types with automatic hardware acceleration selection.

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
│                    GStreamer Pipeline (Python/PyGObject)                    │
│                                                                             │
│    ┌───────────┐  ┌───────────┐  ┌───────────┐                              │
│    │ v4l2src   │  │ rtspsrc   │  │ nvargus   │  ← Video sources             │
│    │ (USB/CSI) │  │ (IP cam)  │  │ (Jetson)  │                              │
│    └─────┬─────┘  └─────┬─────┘  └─────┬─────┘                              │
│          └──────────────┼──────────────┘                                    │
│                         ▼                                                   │
│                   ┌───────────┐                                             │
│                   │ decodebin │  ← Auto HW: nvv4l2/vaapi/avdec              │
│                   └─────┬─────┘                                             │
│                         ▼                                                   │
│  Low-freq      ┌─────────────────┐                                          │
│  actions ─────►│   compositor    │  ← nvcompositor/vaapicompositor          │
│  (GstMeta)     │ + meta attach   │    (multi-sensor stacking)               │
│                └────────┬────────┘                                          │
│                         ▼                                                   │
│                    ┌─────────┐                                              │
│                    │ appsink │  → DMA-BUF tensor + NTP PTS                  │
│                    └────┬────┘                                              │
└─────────────────────────┼───────────────────────────────────────────────────┘
                          │
              ┌───────────┴───────────┐
              │    OmniConnector      │  ← UMM / DMA-BUF zero-copy
              │    (backpressure)     │
              └───────────┬───────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      Stage 0: JEPA Encoder                                  │
│                                                                             │
│  ┌─────────────┐   ┌───────────┐   ┌───────────┐   ┌─────────────────────┐  │
│  │ FrameBuffer │──►│ Patchify  │──►│ Normalize │──►│ ViT + FlashAttention│  │
│  │ (stride=8)  │   │ (tubelet) │   │           │   │ IsAttentionFree     │  │
│  └─────────────┘   └───────────┘   └───────────┘   └──────────┬──────────┘  │
│                                                               │             │
│  Hi-freq actions ──► ActionBuffer ──► NTP sync ──────────────►│             │
│                      (ring buffer)    alignment               │             │
└───────────────────────────────────────────────────────────────┼─────────────┘
                                                                │
                          ┌─────────────────────────────────────┘
                          │ SharedMemoryConnector (latents)
                          ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                      Stage 1: JEPA Predictor                                │
│                                                                             │
│  input_sources: [0, -1]  →  Predictor  →  Pooler  →  Head  →  Predictions   │
│  (latents + action)                                                         │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Key Design Decisions:**

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| Media ingest | GStreamer (PyGObject) | Battle-tested, HW-accelerated, all source types |
| HW selection | Dynamic factory | `decodebin` auto-selects; compositor per-platform |
| Process model | In-process plugin (PoC) | Easier to upstream; consider standalone producer if GIL contention observed |
| Sensor fusion | GStreamer compositor | `nvcompositor`/`vaapicompositor` for multi-camera |
| Zero-copy | DMA-BUF via appsink | Direct GPU memory to PyTorch tensor |
| Backpressure | GStreamer flow control | appsink blocks → compositor drops → sources throttle |
| Normalization | GStreamer GL shader | HW-accelerated mean/std before handoff to Stage 0 |
| FrameBuffer | Inside Stage 0 | Model-specific stride/clip logic |
| Stride config | Global in pipeline.yaml | Ensures FrameBuffer + async_chunk stay in sync |
| Action sync | NTP timestamps | GstClock + ActionBuffer alignment |
| Stage types | `jepa_encoder`, `jepa_predictor` | Add to upstream StageType enum |
| Orchestration | OmniConnector + async_chunk | Proven Qwen3-TTS patterns |

### GIL Contention Consideration

The `_on_new_sample` callback runs in Python and must acquire the GIL. Under heavy vLLM worker load (KV-cache management, scheduling), the GMainLoop may experience latency when calling `connector.put()`.

**Mitigation options:**

| Approach                        | Pros                                  | Cons                                           |
| ------------------------------- | ------------------------------------- | ---------------------------------------------- |
| **In-Process Plugin (PoC)**     | Easier to upstream, simpler debugging | GIL contention risk under load                 |
| **Standalone Producer Process** | No GIL contention, true isolation     | Additional IPC complexity, harder to upstream  |

**Recommendation:** Start with In-Process Plugin for PoC. If profiling shows >5ms latency spikes in `_on_new_sample`, refactor to Standalone Producer communicating via SharedMemoryConnector.

### Stride Synchronization

The `stride` parameter controls how many frames are advanced between clip yields. It must be consistent across:

1. **FrameBuffer** (Stage 0) — advances by `stride` frames after each clip
2. **async_chunk processor** — expects latents every `stride` frames

**Risk:** If these diverge, predictions will have "temporal tearing" — the predictor receives misaligned temporal context.

**Solution:** Define `stride` as a global parameter in `pipeline.yaml`:

```yaml
# pipeline.yaml
model_type: vjepa2
async_chunk: true

# Global parameters shared across stages
global:
  num_frames: 16      # Frames per clip
  stride: 8           # Frame advance between predictions
  
stages:
  - stage_id: 0
    # FrameBuffer uses global.stride
    ...
```

Both FrameBuffer and the async_chunk processor read from `global.stride`, ensuring they stay in sync.

### GPU-Accelerated Normalization (Optional Optimization)

Normalization must happen in **exactly one place** — either GStreamer or Stage 0, never both. This is controlled by the `gstreamer.normalize_in_pipeline` config flag in `pipeline.yaml`:

| Config Value | Normalization Location | Stage 0 TubeletProcessor |
| ------------ | ---------------------- | ------------------------ |
| `false` (default) | Stage 0 | Patchify + Normalize |
| `true` | GStreamer GL shader | Patchify only |

**PoC approach (normalize_in_pipeline: false):** Normalization in Stage 0's TubeletProcessor. Simpler, model-agnostic, easier to debug.

**Optimized approach (normalize_in_pipeline: true):** Offload normalization to GStreamer's GPU pipeline:

| Platform  | Element                          | Approach                           |
| --------- | -------------------------------- | ---------------------------------- |
| NVIDIA    | `nvvideoconvert` + custom shader | GLSL fragment shader for normalize |
| Intel/AMD | `vaapipostproc` + `glshader`     | GL pipeline for normalize          |
| Fallback  | `videoconvert`                   | CPU (slower)                       |

**Pipeline with normalization enabled:**

```text
sources → decodebin → nvvideoconvert → glshader(normalize) → appsink
                                            ↑
                                   mean=[0.485,0.456,0.406]
                                   std=[0.229,0.224,0.225]
```

**Result when enabled:** Stage 0 receives pre-normalized tensors. TubeletProcessor only handles patchify (spatial/temporal reshaping), reducing Stage 0 GPU compute.

**Trade-off:** Moving normalization to GStreamer couples VisionIOProcessor more tightly to V-JEPA's specific preprocessing. Only enable if profiling shows normalization is a bottleneck.

---

## 3. Component: VisionIOProcessor (GStreamer-based)

The VisionIOProcessor follows the IBM IOProcessor plugin pattern (Prithvi/Terratorch) for upstreamability, but internally uses GStreamer for media handling.

### 3.1 Architecture

```text
┌────────────────────────────────────────────────────────────────┐
│                      VisionIOProcessor                         │
│                  (vLLM IOProcessor plugin)                     │
│                                                                │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              GStreamer Pipeline (PyGObject)              │  │
│  │                                                          │  │
│  │  sources ─► decodebin ─► compositor ─► appsink           │  │
│  │              (auto HW)   (multi-cam)   (DMA-BUF)         │  │
│  └──────────────────────────────┬───────────────────────────┘  │
│                                 │                              │
│                                 ▼                              │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Frame callback: DMA-BUF → PyTorch tensor → Connector    │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────┘
```

### 3.2 Interface (IBM IOProcessor Pattern)

```python
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gst, GstApp

class VisionIOProcessor(IOProcessor[StreamConfig, None]):
    """
    Vision IOProcessor using GStreamer for media ingest.
    
    Follows IBM Prithvi/Terratorch IOProcessor pattern for upstreamability.
    Internally uses GStreamer for hardware-accelerated decode and compositing.
    """
    
    def __init__(self, vllm_config: VllmConfig, renderer: BaseRenderer):
        super().__init__(vllm_config, renderer)
        Gst.init(None)
        self.pipeline: Gst.Pipeline | None = None
        self.hw_target = self._detect_hardware()
        self.connector: OmniConnector | None = None
    
    def _detect_hardware(self) -> str:
        """Auto-detect available hardware acceleration."""
        if self._has_nvdec():
            return "jetson" if self._is_jetson() else "nvidia"
        if self._has_vaapi():
            return "intel" if self._is_intel() else "amd"
        return "cpu"
    
    def configure(self, sources: list[SourceConfig], connector: OmniConnector):
        """Configure pipeline for given sources."""
        self.connector = connector
        self.pipeline = self._build_pipeline(sources)
    
    def _build_pipeline(self, sources: list[SourceConfig]) -> Gst.Pipeline:
        """Build GStreamer pipeline with dynamic element selection."""
        pipeline = Gst.Pipeline.new("vision-ingest")
        
        # Select compositor based on hardware
        compositor_element = {
            "jetson": "nvcompositor",
            "nvidia": "compositor",  # or glvideomixer
            "intel": "vaapicompositor",
            "amd": "vaapicompositor",
            "cpu": "compositor",
        }[self.hw_target]
        
        compositor = Gst.ElementFactory.make(compositor_element, "compositor")
        pipeline.add(compositor)
        
        # Add sources with auto-decode
        for i, src in enumerate(sources):
            source_bin = self._create_source_bin(src, i)
            pipeline.add(source_bin)
            source_bin.link(compositor)
        
        # Output via appsink with DMA-BUF
        appsink = Gst.ElementFactory.make("appsink", "sink")
        appsink.set_property("emit-signals", True)
        appsink.set_property("max-buffers", 2)  # Backpressure
        appsink.set_property("drop", False)  # Block instead of drop
        appsink.connect("new-sample", self._on_new_sample)
        
        pipeline.add(appsink)
        compositor.link(appsink)
        
        # NTP clock sync
        clock = Gst.SystemClock.obtain()
        pipeline.use_clock(clock)
        
        return pipeline
    
    def _create_source_bin(self, src: SourceConfig, index: int) -> Gst.Bin:
        """Create source bin with appropriate elements."""
        bin = Gst.Bin.new(f"source_{index}")
        
        if src.type == "v4l2":
            source = Gst.ElementFactory.make("v4l2src", f"src_{index}")
            source.set_property("device", src.device)
        elif src.type == "rtsp":
            source = Gst.ElementFactory.make("rtspsrc", f"src_{index}")
            source.set_property("location", src.uri)
            source.set_property("latency", 100)
        elif src.type == "csi":
            source = Gst.ElementFactory.make("nvarguscamerasrc", f"src_{index}")
            source.set_property("sensor-id", src.sensor_id)
        elif src.type == "file":
            source = Gst.ElementFactory.make("filesrc", f"src_{index}")
            source.set_property("location", src.path)
        
        # decodebin auto-selects HW decoder
        decodebin = Gst.ElementFactory.make("decodebin", f"decode_{index}")
        
        bin.add(source)
        bin.add(decodebin)
        source.link(decodebin)
        
        return bin
    
    def _on_new_sample(self, appsink: GstApp.AppSink) -> Gst.FlowReturn:
        """Callback when new frame available."""
        sample = appsink.emit("pull-sample")
        buffer = sample.get_buffer()
        
        # Extract NTP timestamp
        pts_ns = buffer.pts
        
        # Import DMA-BUF to PyTorch tensor
        tensor = self._buffer_to_tensor(buffer)
        
        # Extract low-freq action from GstMeta (if present)
        action_meta = self._extract_action_meta(buffer)
        
        # Send to connector (blocks if Stage 0 is slow → backpressure)
        self.connector.put({
            "tensor": tensor,
            "pts_ns": pts_ns,
            "action_meta": action_meta,
        })
        
        return Gst.FlowReturn.OK
    
    def _buffer_to_tensor(self, buffer: Gst.Buffer) -> torch.Tensor:
        """Import GstBuffer (DMA-BUF) to PyTorch CUDA tensor."""
        # Use DMA-BUF FD for zero-copy import
        memory = buffer.peek_memory(0)
        if memory.is_type("dmabuf"):
            fd = memory.get_fd()
            return self._import_dmabuf_to_cuda(fd, memory.size)
        else:
            # Fallback: copy from system memory
            success, map_info = buffer.map(Gst.MapFlags.READ)
            data = np.frombuffer(map_info.data, dtype=np.uint8)
            buffer.unmap(map_info)
            return torch.from_numpy(data).cuda()
    
    def start(self):
        """Start the pipeline."""
        self.pipeline.set_state(Gst.State.PLAYING)
    
    def stop(self):
        """Stop the pipeline."""
        self.pipeline.set_state(Gst.State.NULL)
```

### 3.3 Plugin Registration

```python
# setup.py
entry_points={
    "vllm.io_processor_plugins": [
        "vision = vllm_jepa.io_processor:VisionIOProcessor",
    ],
}

# vllm_jepa/io_processor/__init__.py
def register_vision():
    return VisionIOProcessor
```

### 3.4 Action Injection via GstMeta

```python
# For low-frequency actions (≤30 Hz), attach as metadata to video frames
class ActionMeta(GstMeta):
    """Custom GstMeta for action tensors."""
    action: np.ndarray
    timestamp_ns: int

def attach_action_to_buffer(buffer: Gst.Buffer, action: np.ndarray, ts: int):
    """Attach action tensor as GstMeta to video buffer."""
    meta = ActionMeta(action=action, timestamp_ns=ts)
    buffer.add_meta(meta)
```

---

## 4. Component: Stage 0 (jepa_encoder)

Stage 0 now includes FrameBuffer, patchify, and normalize — previously in VisionIOProcessor but moved here for model-specific alignment and backpressure control.

### 4.1 Pipeline Configuration

```yaml
- stage_id: 0
  stage_type: jepa_encoder
  model_stage: encoder
  worker_type: generation  # Non-AR one-shot
  scheduler_cls: vllm_omni.core.sched.omni_generation_scheduler.OmniGenerationScheduler
  
  engine_args:
    model_arch: VJepaEncoder
    skip_tokenizer_init: true
    enforce_eager: true  # No CUDA graphs for IsAttentionFree
    engine_output_type: latent
    trust_remote_code: true
    
  input_connectors:
    from_vision: omni_connector  # From VisionIOProcessor
    
  output_connectors:
    to_stage_1: shm_connector
```

### 4.2 FrameBuffer (moved from VisionIOProcessor)

```python
class FrameBuffer:
    """
    GPU-resident frame accumulator with stride-based clip yield.
    
    Now inside Stage 0 for:
    - Model-specific stride/clip configuration
    - Direct backpressure to GStreamer pipeline
    - NTP-aligned action synchronization
    """
    
    def __init__(self, num_frames: int = 16, stride: int = 8):
        self.num_frames = num_frames
        self.stride = stride
        self._frames: deque[tuple[torch.Tensor, int]] = deque()  # (tensor, pts_ns)
        self._action_buffer = ActionBuffer(capacity=1000)
    
    def add_frame(self, tensor: torch.Tensor, pts_ns: int, action_meta: dict | None):
        """Add frame with timestamp. Extracts low-freq action if present."""
        self._frames.append((tensor, pts_ns))
        if action_meta is not None:
            self._action_buffer.add(pts_ns, action_meta["action"])
    
    def ready(self) -> bool:
        """Check if enough frames for one clip."""
        return len(self._frames) >= self.num_frames
    
    def consume(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return clip frames + synchronized actions, advance by stride."""
        clip_frames = [self._frames[i][0] for i in range(self.num_frames)]
        clip_pts = [self._frames[i][1] for i in range(self.num_frames)]
        
        # Get actions aligned to frame timestamps
        actions = self._action_buffer.get_for_frames(clip_pts)
        
        # Advance by stride
        for _ in range(self.stride):
            self._frames.popleft()
        
        return torch.stack(clip_frames), actions


class ActionBuffer:
    """Ring buffer for high-frequency actions with NTP timestamp lookup."""
    
    def __init__(self, capacity: int = 1000):
        self.buffer: deque[tuple[int, torch.Tensor]] = deque(maxlen=capacity)
    
    def add(self, timestamp_ns: int, action: torch.Tensor):
        """Add action with NTP timestamp."""
        self.buffer.append((timestamp_ns, action))
    
    def get_for_frames(self, frame_pts: list[int], tolerance_ns: int = 1_000_000) -> torch.Tensor:
        """Get actions closest to each frame PTS."""
        actions = []
        for pts in frame_pts:
            action = self._find_closest(pts, tolerance_ns)
            actions.append(action)
        return torch.stack(actions)
    
    def _find_closest(self, target_ns: int, tolerance_ns: int) -> torch.Tensor:
        """Binary search for closest action within tolerance."""
        # Implementation: bisect on timestamps
        ...
```

### 4.3 Patchify and Normalize

```python
class TubeletProcessor:
    """Patchify frames into tubelets and normalize for V-JEPA."""
    
    def __init__(
        self,
        temporal_size: int = 2,
        spatial_size: tuple[int, int] = (16, 16),
        mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        std: tuple[float, ...] = (0.229, 0.224, 0.225),
    ):
        self.temporal_size = temporal_size
        self.spatial_size = spatial_size
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
    
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Convert frames to tubelets.
        
        Input: (T, C, H, W) - T frames
        Output: (N, C, t, h, w) - N tubelets of size (t=2, h=16, w=16)
        """
        # Normalize
        frames = (frames.float() / 255.0 - self.mean.to(frames.device)) / self.std.to(frames.device)
        
        # Patchify into tubelets
        T, C, H, W = frames.shape
        t, (h, w) = self.temporal_size, self.spatial_size
        
        # Reshape to (T//t, t, C, H//h, h, W//w, w)
        tubelets = frames.view(T // t, t, C, H // h, h, W // w, w)
        tubelets = tubelets.permute(0, 3, 5, 2, 1, 4, 6)  # (T//t, H//h, W//w, C, t, h, w)
        tubelets = tubelets.reshape(-1, C, t, h, w)  # (N, C, t, h, w)
        
        return tubelets
```

### 4.4 Model Implementation

```python
@attn_type("flash")
class VJepaEncoder(nn.Module, IsAttentionFree, SupportsMultiModal):
    """
    V-JEPA Encoder with integrated preprocessing.
    
    Receives raw frames from VisionIOProcessor via OmniConnector.
    Handles FrameBuffer, patchify, normalize internally.
    """
    supports_multimodal_raw_input_only = True
    is_attention_free = True
    is_pooling_model = True
    
    def __init__(self, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.vit = self._load_vit(vllm_config)
        self.frame_buffer = FrameBuffer(num_frames=16, stride=8)
        self.tubelet_processor = TubeletProcessor()
        self.tubelet_embed = TubeletEmbedding(temporal=2, spatial=(16, 16))
    
    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | None:
        """Process frame, accumulate, encode when ready."""
        
        # Add frame to buffer
        self.frame_buffer.add_frame(
            kwargs["tensor"],
            kwargs["pts_ns"],
            kwargs.get("action_meta"),
        )
        
        # Check if we have enough frames
        if not self.frame_buffer.ready():
            return None  # Still accumulating
        
        # Consume clip and actions
        frames, actions = self.frame_buffer.consume()
        
        # Patchify and normalize
        tubelets = self.tubelet_processor(frames)
        
        # Embed and encode
        embeddings = self.tubelet_embed(tubelets)
        latents = self.vit(embeddings)
        
        return {"latents": latents, "actions": actions}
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
| **VisionIOProcessor (GStreamer)** | | |
| VisionIOProcessor | `vllm_jepa/io_processor/vision.py` | GStreamer pipeline wrapper (IOProcessor plugin) |
| Pipeline Builder | `vllm_jepa/io_processor/pipeline.py` | Dynamic GStreamer element selection |
| DMA-BUF Import | `vllm_jepa/io_processor/dmabuf.py` | Zero-copy GPU tensor import |
| **Stage 0: Encoder** | | |
| VJepaEncoder | `vllm_jepa/models/encoder.py` | Stage 0 model + FrameBuffer + patchify |
| FrameBuffer | `vllm_jepa/models/frame_buffer.py` | GPU frame accumulator (moved from IOProcessor) |
| ActionBuffer | `vllm_jepa/models/action_buffer.py` | NTP-synced action ring buffer |
| TubeletProcessor | `vllm_jepa/models/tubelet.py` | Patchify + normalize |
| **Stage 1: Predictor** | | |
| VJepaPredictor | `vllm_jepa/models/predictor.py` | Stage 1 model |
| **Pipeline Config** | | |
| Pipeline YAML | `vllm_jepa/configs/pipeline.yaml` | Stage graph definition |
| Chunk Processor | `vllm_jepa/processors/async_chunk.py` | async_chunk handler |
| **Observability** | | |
| OTel Instrumentation | `vllm_jepa/tracing/jwmsp.py` | JWMSP span decorators |

---

## 9. Implementation Order

### Phase B.1: VisionIOProcessor (GStreamer)

- **VisionIOProcessor** — GStreamer pipeline wrapper following IBM IOProcessor pattern
- **Dynamic pipeline builder** — Auto-select decoder/compositor based on hardware
- **DMA-BUF import** — Zero-copy GstBuffer → PyTorch CUDA tensor
- **OmniConnector integration** — Frame delivery with backpressure

### Phase B.2: Stage 0 Preprocessing

- **FrameBuffer** — Moved to Stage 0, NTP-timestamp aware
- **ActionBuffer** — Ring buffer for high-frequency actions with timestamp lookup
- **TubeletProcessor** — Patchify + normalize co-located with ViT

### Phase B.3: Stage Graph Integration

- **VJepaEncoder** — Full ViT with integrated preprocessing
- **VJepaPredictor** — Action conditioning via `input_sources: [0, -1]`
- **Pipeline YAML** — `worker_type: generation`, OmniGenerationScheduler
- **SharedMemoryConnector** — Inter-stage handoff

### Phase B.4: vLLM-Omni Registration

- **Add JEPA stage types** to `stage_config.py`
- **Register models** in `registry.py`
- **Pipeline mapping** in `StageConfigFactory.PIPELINE_MODELS`

### Phase B.5: Benchmarking

- **JWMSP span instrumentation** — In GStreamer callbacks and Stage 0/1
- **Benchmark harness** — Adapt for GStreamer pipeline
- **Target**: L_comp < 120ms on g6.xlarge (baseline: 188ms)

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

> **Note:** vLLM-Omni will use GStreamer for media ingest (see Section 11). For benchmarking, we'll use GStreamer's `filesrc` to read video files, enabling reproducible measurements.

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
| JWMSP span names | ✅ Full set | ❌ Missing | Add spans to GStreamer + Stage 0/1 |
| Jaeger export | ✅ Native | ✅ Via OTLP | Compatible |
| Video ingest | Multipart POST | GStreamer pipeline | Use filesrc for benchmarks |
| Streaming support | WebSocket binary | GStreamer appsink | Native fit |
| L_comp calculation | ✅ Computed | ❌ Not computed | Benchmark tool handles |
| RTF calculation | ✅ Computed | ❌ Not computed | Benchmark tool handles |

### Recommended Approach: JWMSP Spans in GStreamer + Stages

Add JWMSP-compatible spans at each processing boundary:

```python
# In VisionIOProcessor._on_new_sample (GStreamer callback)
with tracer.start_span("input_receive") as span:
    sample = appsink.emit("pull-sample")
    span.set_attribute("pts_ns", sample.get_buffer().pts)

with tracer.start_span("input_decode") as span:
    # Note: decode happens in GStreamer pipeline, we measure handoff
    tensor = self._buffer_to_tensor(buffer)

# In VJepaEncoder.forward
with tracer.start_span("input_preprocess") as span:
    tubelets = self.tubelet_processor(frames)

with tracer.start_span("jepa_encode") as span:
    latents = self.vit(embeddings)

# In VJepaPredictor.forward  
with tracer.start_span("jepa_predict") as span:
    predicted = self.predictor(latents, action)
    
with tracer.start_span("jepa_pool") as span:
    pooled = self.pooler(predicted)
```

**Benchmark with video files:**

```bash
# Use GStreamer filesrc for reproducible benchmarks
python -m vllm_jepa.benchmark \
    --source file:///path/to/test_video.mp4 \
    --otlp-endpoint http://localhost:4317 \
    --num-iterations 20
```

- Adds latency from adapter
- Harder to attribute time accurately
- Additional infrastructure

### Implementation Tasks

1. **Add JWMSP spans to VisionIOProcessor (GStreamer callbacks)**
   - `input_receive`: In `_on_new_sample` when appsink delivers buffer
   - `input_decode`: Around `_buffer_to_tensor` (decode already happened in GStreamer)
2. **Add JWMSP spans to VJepaEncoder**
   - `input_preprocess`: Around TubeletProcessor
   - `jepa_encode`: Around ViT forward pass
3. **Add JWMSP spans to VJepaPredictor**
   - `jepa_predict`: Around predictor forward
   - `jepa_pool`: Around pooler
   - `output_postprocess`: Around head/logits
4. **Configure Jaeger export**
   - Start vLLM-Omni with `--otlp-traces-endpoint`
   - Verify spans appear in Jaeger UI
5. **Adapt benchmark tooling**
   - Use GStreamer `filesrc` for reproducible video input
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

# Run benchmark (GStreamer filesrc)
python -m vllm_jepa.benchmark \
  --source file:///path/to/test_video.mp4 \
  --otlp-endpoint http://localhost:4317 \
  --num-iterations 20

# Compare results
# Baseline (vjepa2-demo g6.xlarge): L_comp = 188ms
# Target (vllm-omni g6.xlarge): L_comp < 120ms
```

---

## 11. GStreamer Integration Details

### Dynamic Hardware Selection

GStreamer's plugin architecture enables automatic hardware acceleration selection:

```python
def select_decoder(hw_target: str) -> str:
    """Select decoder element based on hardware."""
    return {
        "jetson": "nvv4l2decoder",    # NVIDIA Jetson
        "nvidia": "nvdec",             # Desktop NVIDIA
        "intel": "vaapidecodebin",     # Intel Quick Sync
        "amd": "vaapidecodebin",       # AMD VCN
        "cpu": "avdec_h264",           # Software fallback
    }.get(hw_target, "decodebin")      # Auto-detect

def select_compositor(hw_target: str) -> str:
    """Select compositor element based on hardware."""
    return {
        "jetson": "nvcompositor",      # Fastest for Orin
        "nvidia": "glvideomixer",      # OpenGL mixing
        "intel": "vaapicompositor",
        "amd": "vaapicompositor",
        "cpu": "compositor",
    }.get(hw_target, "compositor")
```

### NTP Clock Synchronization

```python
# Sync GStreamer pipeline clock to NTP for action alignment
def configure_ntp_clock(pipeline: Gst.Pipeline, ntp_server: str = "pool.ntp.org"):
    clock = Gst.NtpClock.new("ntp-clock", ntp_server, 123, 0)
    pipeline.use_clock(clock)
    
    # Wait for clock sync
    clock.wait_for_sync(Gst.CLOCK_TIME_NONE)
```

### Backpressure Flow

GStreamer's native flow control provides backpressure:

```text
appsink (max_buffers=2, drop=False)
         │
         │ blocks when buffer full
         ▼
compositor blocks
         │
         │ upstream elements throttle/drop
         ▼
Source elements reduce rate or drop frames
```

No custom control packets needed — GStreamer handles this natively.

### Multi-Sensor Handling (Stereo/3D)

For robotics systems with stereo cameras, GStreamer's compositor can stack multiple sources:

```python
# Multi-source pipeline with compositor
def _build_stereo_pipeline(self, left_src: SourceConfig, right_src: SourceConfig) -> Gst.Pipeline:
    """Build pipeline that stacks stereo camera feeds."""
    pipeline = Gst.Pipeline.new("stereo-ingest")
    
    # Create sources for both cameras
    left_bin = self._create_source_bin(left_src, 0)
    right_bin = self._create_source_bin(right_src, 1)
    
    # Compositor stacks frames vertically or horizontally
    compositor = Gst.ElementFactory.make(self._select_compositor(), "compositor")
    
    # Configure pad positions for stacking
    # pad_0: left camera at (0, 0)
    # pad_1: right camera at (width, 0) for horizontal stacking
    
    pipeline.add(left_bin)
    pipeline.add(right_bin)
    pipeline.add(compositor)
    
    # ... link elements ...
    
    return pipeline
```

**Output shape transformation:**

- Single camera: `(C, H, W)` → `(C, H, W)`
- Stereo pair (horizontal stack): `(C, H, 2*W)`
- Stereo pair (channel stack): `(2*C, H, W)`

### Integration with Benchmarking

GStreamer enables direct JWMSP span injection:

```python
# In VisionIOProcessor._on_new_sample (GStreamer callback)
with tracer.start_span("input_receive") as span:
    sample = appsink.emit("pull-sample")
    buffer = sample.get_buffer()
    span.set_attribute("pts_ns", buffer.pts)

with tracer.start_span("input_decode") as span:
    # Decode already happened in GStreamer pipeline
    # This span measures DMA-BUF import to PyTorch
    tensor = self._buffer_to_tensor(buffer)
```

**Benchmark workflow:**

1. Start vLLM-Omni with `--otlp-traces-endpoint`
2. Configure VisionIOProcessor with `filesrc` for video file input
3. Run benchmark iterations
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

### GStreamer

- [GStreamer Python (PyGObject)](https://gstreamer.freedesktop.org/documentation/tutorials/python/index.html) — Python bindings
- [GStreamer Plugin Reference](https://gstreamer.freedesktop.org/documentation/plugins_doc.html) — Element documentation
- [NVIDIA DeepStream](https://developer.nvidia.com/deepstream-sdk) — NVIDIA GStreamer plugins (nvv4l2decoder, nvcompositor)
- [VA-API GStreamer](https://gstreamer.freedesktop.org/documentation/vaapi/index.html) — Intel/AMD hardware acceleration

### World Model RFC

- [vLLM-Omni Issue #1987](https://github.com/vllm-project/vllm-omni/issues/1987) — World Model Support RFC
- [vLLM-Omni Issue #2727](https://github.com/vllm-project/vllm-omni/issues/2727) — 3D World Model Support RFC

### Robotics Inference APIs

- [LeRobot Async Inference](https://huggingface.co/docs/lerobot/en/async) — HuggingFace gRPC-based inference
- [OpenPI Remote Inference](https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md) — Physical Intelligence π0 API

---

## 13. Project Status Summary

### Architecture Revision (2026-04-24)

Major architectural change: Adopted GStreamer-based VisionIOProcessor for media ingest.

**Rationale:**

- GStreamer provides battle-tested HW acceleration selection
- Avoids Python GIL issues (GStreamer runs in C)
- Native backpressure via appsink flow control
- Unifies all source types (USB, CSI, RTSP, files)
- FrameBuffer moved to Stage 0 for model-specific alignment

### Phase B: GStreamer + vLLM-Omni Integration (Current)

| Task | Description | Status |
| ---- | ----------- | ------ |
| B.0 | Engage with World Model RFC #1987 discussion | Pending |
| B.1 | VisionIOProcessor with GStreamer (PyGObject) | Pending |
| B.2 | Dynamic pipeline builder (decoder/compositor selection) | Pending |
| B.3 | DMA-BUF zero-copy import to PyTorch | Pending |
| B.4 | FrameBuffer + ActionBuffer in Stage 0 | Pending |
| B.5 | TubeletProcessor (patchify + normalize) | Pending |
| B.6 | Full VJepaEncoder with preprocessing | Pending |
| B.7 | Full VJepaPredictor with action conditioning | Pending |
| B.8 | Add JEPA stage types to vLLM-Omni | Pending |
| B.9 | Integration testing + JWMSP benchmarking | Pending |

### Phase C: Multi-Protocol Support (Future)

| Task | Description | Priority | Status |
| ---- | ----------- | -------- | ------ |
| C.1 | LeRobot gRPC frontend (`/v1/lerobot/policy`) | High | Future |
| C.2 | OpenPI WebSocket frontend (`/v1/openpi/infer`) | Medium | Future |
| C.3 | Action chunk queue (LeRobot pattern) | Medium | Future |
| C.4 | End-to-end robotics control loop testing | High | Future |

### Key Design Decisions

| Decision | Choice | Rationale |
| -------- | ------ | --------- |
| Media ingest | GStreamer (PyGObject) | HW-accelerated, all source types, backpressure |
| VisionIOProcessor | IBM IOProcessor pattern | Upstreamability |
| FrameBuffer location | Stage 0 (not IOProcessor) | Model-specific stride, backpressure control |
| Action sync | NTP timestamps | GstClock alignment with ActionBuffer |
| Stage types | Add to upstream StageType | Align with diffusion pattern |
| Worker type | `generation` (non-AR) | One-shot batch inference |
| Multi-protocol | LeRobot gRPC + OpenPI WS (Phase C) | Robotics ecosystem compatibility |

### Verification Plan

1. **Unit tests**: GStreamer pipeline, FrameBuffer, ActionBuffer
2. **Integration test**: VisionIOProcessor → Stage 0 → Stage 1 pipeline
3. **Benchmark**: JWMSP spans via filesrc, compare to 188ms baseline
4. **Target**: L_comp < 120ms on g6.xlarge
