# Cross-Repository Structural Analysis

> **Generated:** 2026-04-16  
> **Repositories:** vjepa2-demo, vllm, vllm-omni
> **Status:** Reference material — initial exploration. See PLAN.md for refined decisions.

---

## Note

This document captures the initial codebase exploration. Key refinements since:
- PagedAttention/KV-cache sections (1.3) are not applicable to V-JEPA (bidirectional attention)
- Architecture decision: multi-stage (encoder → predictor), not single-stage as proposed here
- Hybrid approach: Stage Graph orchestration + IOProcessor for execution

The interface inventories (Sections 1-3) remain accurate technical references.

---

## Executive Summary

This document analyzes the architectural alignment between three repositories to determine how V-JEPA2 video inference can integrate with vLLM-Omni's multi-stage pipeline architecture.

**Key Finding:** V-JEPA's streaming inference pipeline maps naturally to vllm-omni's DAG-based stage graph. The encoder/predictor architecture can implement vLLM's `VllmModel` protocol, while frame buffering logic fits into `custom_process_input_func` handlers.

---

## 1. vLLM Core Interfaces

### 1.1 Model Protocol Hierarchy

vLLM uses **Protocol-based polymorphism** — models satisfy interfaces rather than inherit from base classes. This enables flexible composition without tight coupling.

| Interface | File | Key Methods | Purpose |
|-----------|------|-------------|---------|
| `VllmModel` | `vllm/model_executor/models/interfaces_base.py:47` | `forward()`, `embed_input_ids()` | Base model contract |
| `VllmModelForTextGeneration` | `vllm/model_executor/models/interfaces_base.py:114` | `compute_logits()` | LLM text generation |
| `VllmModelForPooling` | `vllm/model_executor/models/interfaces_base.py:148` | `pooler` attribute | Embedding/pooling models |
| `SupportsMultiModal` | `vllm/model_executor/models/interfaces.py:94` | `embed_multimodal()`, `get_language_model()` | Multimodal embedding |
| `SupportsPP` | `vllm/model_executor/models/interfaces.py:614` | `make_empty_intermediate_tensors()` | Pipeline parallelism |

### 1.2 Executor Architecture

| Component | File | Key Methods | Purpose |
|-----------|------|-------------|---------|
| `Executor` | `vllm/v1/executor/abstract.py:37` | `execute_model()`, `collective_rpc()` | Distributed orchestration |
| `WorkerBase` | `vllm/v1/worker/worker_base.py:38` | `execute_model()`, `load_model()` | Per-device execution |
| `GPUModelRunner` | `vllm/v1/worker/gpu_model_runner.py` | `execute_model()`, `sample_tokens()` | GPU batch inference |

### 1.3 KV Cache Interface

| Component | File | Purpose |
|-----------|------|---------|
| `KVCacheSpec` | `vllm/v1/kv_cache_interface.py:69` | Cache layout specification |
| `AttentionSpec` | `vllm/v1/kv_cache_interface.py:114` | Attention layer cache config |
| `FullAttentionSpec` | `vllm/v1/kv_cache_interface.py:148` | Full attention with sliding window |

---

## 2. vLLM-Omni Stage/Connector Architecture

### 2.1 Stage Definitions

| Component | File | Key Fields | Purpose |
|-----------|------|------------|---------|
| `StageConfig` | `vllm_omni/config/stage_config.py:51` | `stage_id`, `input_sources`, `stage_type`, `final_output` | Stage definition |
| `ModelPipeline` | `vllm_omni/config/stage_config.py:153` | `stages`, `connectors`, `edges` | Pipeline topology |
| `StageMetadata` | `vllm_omni/engine/stage_init_utils.py:132` | `custom_process_input_func`, `engine_input_source` | Runtime stage attributes |

**StageConfig Key Fields:**
```python
@dataclass
class StageConfig:
    stage_id: int                    # Unique identifier
    model_stage: str                 # Processing stage name
    stage_type: StageType            # LLM or DIFFUSION
    input_sources: List[int]         # Upstream stage IDs
    final_output: bool               # Is pipeline terminus
    final_output_type: str           # "text", "audio", "image"
    worker_type: str                 # "ar" or "generation"
    custom_process_input_func: str   # Custom input transformer path
```

### 2.2 OmniConnector Interface

| Component | File | Key Methods | Purpose |
|-----------|------|-------------|---------|
| `OmniConnectorBase` | `vllm_omni/distributed/omni_connectors/connectors/base.py:12` | `put()`, `get()`, `cleanup()` | Inter-stage data transfer |
| `OmniConnectorFactory` | `vllm_omni/distributed/omni_connectors/factory.py:24` | `register_connector()`, `create()` | Connector instantiation |
| `ConnectorSpec` | `vllm_omni/distributed/omni_connectors/utils/config.py:12` | `name`, `extra` | Connector configuration |

**OmniConnectorBase Interface:**
```python
class OmniConnectorBase:
    def put(from_stage: str, to_stage: str, put_key: str, data: Any) 
        -> tuple[bool, int, dict[str, Any] | None]
    
    def get(from_stage: str, to_stage: str, get_key: str, metadata: dict | None) 
        -> tuple[Any, int] | None
    
    def cleanup(request_id: str) -> None
    def health() -> dict
    def close() -> None
```

**Available Connectors:**
| Connector | Use Case |
|-----------|----------|
| `SharedMemoryConnector` | Local POSIX shared memory (fast, same-node) |
| `MooncakeStoreConnector` | Object store for large payloads |
| `MooncakeTransferEngineConnector` | RDMA-based high-performance transfer |
| `YuanrongConnector` | Additional transport backend |

### 2.3 Orchestrator

| Component | File | Key Methods | Purpose |
|-----------|------|-------------|---------|
| `Orchestrator` | `vllm_omni/engine/orchestrator.py:108` | `_orchestration_loop()`, `_forward_to_next_stage()` | Request flow coordination |
| `StageEngineCoreClient` | `vllm_omni/engine/stage_engine_core_client.py:28` | `process_engine_inputs()`, `set_engine_outputs()` | Per-stage engine wrapper |

---

## 3. V-JEPA2 Demo Components

### 3.1 Core Components

| Component | File | Key Methods | Data Flow |
|-----------|------|-------------|-----------|
| `VJepa2Model` | `vjepa2-demo/app/model.py:74` | `predict()` | Inference wrapper |
| `AutoVideoProcessor` | `vjepa2-demo/app/model.py:76` | (internal) | Patchification (16×16) |
| `vjepa2.encoder` | `vjepa2-demo/app/model.py:106` | (traced span) | Pixel → Latent embeddings |
| `vjepa2.predictor` | `vjepa2-demo/app/model.py:106` | (traced span) | Latent prediction |
| `FrameBuffer` | `vjepa2-demo/app/pipeline.py:19` | `add_frame()`, `get_clip()` | Sliding window buffering |
| `iter_clips` | `vjepa2-demo/app/video.py:11` | yields `Clip` | Video decoding/streaming |

### 3.2 Inference Pipeline Data Flow

```
Video File (H.264/H.265)
  ↓ [app/video.py iter_clips()]
Raw frames: list of np.ndarray
  Shape: (256, 256, 3) uint8 per frame
  ↓ [app/pipeline.py FrameBuffer]
Clip.frames: np.ndarray
  Shape: (16, 256, 256, 3) uint8
  ↓ [app/model.py AutoVideoProcessor]
pixel_values: torch.Tensor
  Shape: (1, 16, 3, 256, 256) float32
  ↓ [vjepa2.encoder]
Context latent embeddings
  Shape: (1, T, 768)
  ↓ [vjepa2.predictor]
Predicted latent embeddings
  Shape: (1, T, 768)
  ↓ [pooler + classification head]
Logits → Top-K predictions
  Output: List[Prediction(label, score)]
```

### 3.3 OpenTelemetry Tracing Spans

```
video_inference (root span)
├── input_receive
├── input_open
├── input_decode
├── clip_inference (per clip)
│   ├── input_preprocess
│   ├── jepa_encode      ← ENCODER
│   ├── jepa_predict     ← PREDICTOR
│   ├── jepa_pool        ← POOLING
│   └── output_postprocess
└── stream_inference (WebSocket)
```

---

## 4. Architecture Alignment

### 4.1 Visual Mapping

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        ARCHITECTURAL ALIGNMENT                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  V-JEPA2 Demo                    vLLM-Omni Stage Graph                      │
│  ─────────────                   ────────────────────                       │
│                                                                             │
│  ┌──────────────┐               ┌─────────────────────┐                     │
│  │ iter_clips() │ ─────────────►│ Stage 0: VideoInput │                     │
│  │ (video.py)   │               │ stage_type: ENCODER │                     │
│  └──────────────┘               │ input_sources: []   │                     │
│         │                       └──────────┬──────────┘                     │
│         ▼                                  │ OmniConnector                  │
│  ┌──────────────┐               ┌──────────▼──────────┐                     │
│  │ FrameBuffer  │ ─────────────►│ Stage 1: Patchify   │                     │
│  │ (pipeline.py)│               │ (custom_process_    │                     │
│  └──────────────┘               │  input_func)        │                     │
│         │                       └──────────┬──────────┘                     │
│         ▼                                  │                                │
│  ┌──────────────┐               ┌──────────▼──────────┐                     │
│  │ JEPA Encoder │ ─────────────►│ Stage 2: JEPAEncode │                     │
│  │ (ViT-L/G)    │               │ stage_type: LLM     │                     │
│  └──────────────┘               │ (VllmModel protocol)│                     │
│         │                       └──────────┬──────────┘                     │
│         ▼                                  │                                │
│  ┌──────────────┐               ┌──────────▼──────────┐                     │
│  │JEPA Predictor│ ─────────────►│ Stage 3: JEPAPredict│                     │
│  │ (latent gen) │               │ input_sources: [2]  │                     │
│  └──────────────┘               └──────────┬──────────┘                     │
│         │                                  │                                │
│         ▼                                  ▼                                │
│  ┌──────────────┐               ┌─────────────────────┐                     │
│  │ Classification│ ─────────────►│ Stage 4: ActionHead │                     │
│  │ (pooler+head)│               │ final_output: true  │                     │
│  └──────────────┘               │ output_type: text   │                     │
│                                 └─────────────────────┘                     │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4.2 Integration Mapping Table

| V-JEPA Component | vLLM-Omni Target | Integration Strategy | Connector Type |
|------------------|------------------|---------------------|----------------|
| `iter_clips()` | Stage 0 (entry point) | Wrap as async generator yielding `OmniTokensPrompt` with video frames | N/A (entry) |
| `FrameBuffer` | `custom_process_input_func` | Implement sliding window buffering as stage input processor | N/A (internal) |
| `AutoVideoProcessor` (patchify) | Stage 1 or merged into Stage 2 | Separate preprocessing stage OR embed in encoder's `embed_input_ids()` | `SharedMemoryConnector` |
| `vjepa2.encoder` | Stage 2: JEPAEncode | Implement `VllmModel` protocol; `forward()` returns latent embeddings | `SharedMemoryConnector` |
| `vjepa2.predictor` | Stage 3: JEPAPredict | Can merge with encoder OR separate stage; `forward()` predicts future latents | `MooncakeTransferEngine` |
| `pooler + classifier` | Stage 4: ActionHead | `final_output: true`, `final_output_type: "text"` (action labels) | N/A (output) |
| Streaming WebSocket | `Orchestrator` async loop | Use `async_chunk: true` in pipeline YAML for frame-level streaming | Async chunk transfer |

---

## 5. Proposed Pipeline Configuration

### 5.1 Pipeline YAML

```yaml
# vllm_omni/model_executor/models/vjepa2/pipeline.yaml
model_type: vjepa2_action
async_chunk: true

stages:
  - stage_id: 0
    model_stage: vjepa2_encoder
    stage_type: llm
    input_sources: []                  # Entry point
    worker_type: ar
    custom_process_input_func: "vllm_omni.model_executor.stage_input_processors.vjepa2:frame_buffer_to_patches"
    output_connectors:
      to_stage_1: connector_shm
    
  - stage_id: 1
    model_stage: vjepa2_predictor
    stage_type: llm
    input_sources: [0]
    worker_type: ar
    input_connectors:
      from_stage_0: connector_shm
    output_connectors:
      to_stage_2: connector_shm
    
  - stage_id: 2
    model_stage: vjepa2_classifier
    stage_type: llm
    input_sources: [1]
    final_output: true
    final_output_type: text            # Action labels
    input_connectors:
      from_stage_1: connector_shm

connectors:
  connector_shm:
    name: SharedMemoryConnector
    extra:
      shm_threshold_bytes: 1048576     # 1MB threshold for latent tensors

edges:
  - from: 0
    to: 1
    window_size: -1
  - from: 1
    to: 2
    window_size: -1
```

### 5.2 Data Shape Flow Through Stages

```
Stage 0 (Entry: JEPAEncode)
  Input:  video frames as bytes or file path
  Process: Patchification via custom_process_input_func
  Output: pixel_values tensor (1, 16, 3, 256, 256)
          ↓ via SharedMemoryConnector

Stage 1 (JEPAPredict)  
  Input:  context_latents (1, T, 768) from encoder
  Process: Latent prediction network
  Output: predicted_latents (1, T, 768)
          ↓ via SharedMemoryConnector

Stage 2 (Classifier)
  Input:  predicted_latents (1, T, 768)
  Process: Attentive pooling + classification head
  Output: action_labels: list[str]
          ↓ final_output to client
```

---

## 6. Interface Implementations Required

### 6.1 Model Protocol Implementations

| Interface to Implement | Base Protocol | Methods Required |
|-----------------------|---------------|------------------|
| `VJepa2Encoder` | `VllmModel` | `__init__(vllm_config)`, `forward(pixel_values, positions)`, `embed_input_ids()` |
| `VJepa2Predictor` | `VllmModel` | `forward(latent_context)` → predicted latents |
| `VJepa2Classifier` | `VllmModelForPooling` | `forward()` + pooler head, returns action logits |

### 6.2 Stage Input Processor

```python
# vllm_omni/model_executor/stage_input_processors/vjepa2.py

def frame_buffer_to_patches(
    stage_list: list[Any],
    engine_input_source: list[int],
    prompt: Any = None,
    requires_multimodal_data: bool = False
) -> list[OmniTokensPrompt]:
    """
    Transform accumulated video frames into patchified tensor input.
    
    Implements FrameBuffer sliding window logic:
    1. Accumulate frames until clip_length (16) reached
    2. Apply AutoVideoProcessor patchification
    3. Return OmniTokensPrompt with pixel_values tensor
    """
    ...
```

### 6.3 Async Chunk Function (for streaming)

```python
def vjepa2_async_chunk(
    transfer_manager,
    pooling_output,
    request,
    is_finished: bool
) -> dict[str, Any] | None:
    """
    Handle frame-by-frame streaming inference.
    
    Called per-frame during WebSocket streaming:
    1. Accumulate frame in transfer_manager buffer
    2. When clip ready, return connector metadata
    3. Trigger downstream stage execution
    """
    ...
```

---

## 7. Key Design Considerations

### 7.1 Encoder/Predictor Split Decision

**Option A: Merged (Single Stage)**
- Combine encoder + predictor into one `VllmModel`
- Simpler pipeline, fewer connector hops
- Best for latency-sensitive inference

**Option B: Separate (Multi-Stage)**
- Encoder and predictor as distinct stages
- Enables intermediate caching/reuse
- Better for multi-query scenarios (same video, different predictions)

**Recommendation:** Start with merged (Option A), refactor to separate if caching benefits emerge.

### 7.2 Connector Selection

| Data Type | Size | Recommended Connector |
|-----------|------|----------------------|
| Video frames (raw) | ~3MB per clip | `SharedMemoryConnector` |
| Latent embeddings | ~1MB | `SharedMemoryConnector` |
| Cross-node transfer | Any | `MooncakeTransferEngineConnector` (RDMA) |
| Large batches | >10MB | `MooncakeStoreConnector` (object store) |

### 7.3 Streaming Architecture

Enable `async_chunk: true` for WebSocket-compatible inference:

```yaml
async_chunk: true
```

This triggers:
1. Frame-by-frame accumulation via `custom_process_input_func`
2. Async chunk transfer when clip complete
3. Orchestrator polls all stages non-blocking
4. Results streamed to client as available

---

## 8. Next Steps

1. **Create model directory:** `vllm_omni/model_executor/models/vjepa2/`
2. **Implement `VJepa2ForActionRecognition`** satisfying `VllmModel` protocol
3. **Write `frame_buffer_to_patches`** input processor
4. **Register model** in vLLM-Omni's model registry
5. **Add pipeline.yaml** with stage configuration
6. **Test with single-clip inference** before enabling streaming

---

## Appendix: File References

### vLLM
- `vllm/model_executor/models/interfaces_base.py` - Base model protocols
- `vllm/model_executor/models/interfaces.py` - Extended capability protocols
- `vllm/model_executor/models/registry.py` - Model registration
- `vllm/v1/executor/abstract.py` - Executor interface
- `vllm/v1/worker/worker_base.py` - Worker interface
- `vllm/v1/worker/gpu_model_runner.py` - GPU model runner

### vLLM-Omni
- `vllm_omni/config/stage_config.py` - Stage configuration
- `vllm_omni/distributed/omni_connectors/connectors/base.py` - Connector interface
- `vllm_omni/distributed/omni_connectors/factory.py` - Connector factory
- `vllm_omni/engine/orchestrator.py` - Pipeline orchestrator
- `vllm_omni/engine/stage_engine_core_client.py` - Stage engine client
- `vllm_omni/model_executor/stage_input_processors/` - Input processor examples

### V-JEPA2 Demo
- `vjepa2-demo/app/model.py` - VJepa2Model wrapper
- `vjepa2-demo/app/pipeline.py` - FrameBuffer and streaming
- `vjepa2-demo/app/video.py` - Video decoding
- `vjepa2-demo/app/main.py` - API endpoints
