# V-JEPA 2 Enterprise Adoption on vLLM-Omni

**Date:** 2026-05-20
**Status:** Design — brainstorming complete, not yet implementing
**Supersedes:** 2026-05-13-jepa-architecture-model-support-design.md

## Context

This design describes how enterprise users can serve V-JEPA 2 models on vLLM-Omni for video understanding, world model simulation, and robotics control. It focuses on practical adoption paths rather than upstream contribution: model registration, multi-head serving, session management, and alignment with upstream developments.

### What Changed Since the May 13 Design

Research into upstream vLLM/vLLM-Omni revealed several corrections and new developments:

| Prior Assumption | Correction |
| --- | --- |
| RFC #2115 is "Composable Layer" for inter-stage handoff | RFC #2115 is the TTS Development Roadmap — no composable layer RFC exists |
| RFC #2336 is "Multi-stage serving" | Issue #2336 does not exist |
| PR #41843 (DeepStream) is in vLLM-Omni | PR #41843 is in vLLM core — a `VideoBackend` for NVDEC file decode, not a full VisionIOProcessor |
| Session management is being designed | RFC #1987 lists it as a P0 roadmap item but no design exists. RFC #3745 (Full-Duplex Session Architecture) now proposes the actual session primitive |
| A NonAREngine / FeedForwardEngine exists or is planned | No dedicated non-AR engine. RFC #2727 (ReconstructionEngine) is for 3D reconstruction (VGGT), not JEPA |
| RFC #2870 (plugin extensibility) is in-flight | RFC #2870 is closed/merged — `DiffusionModelRegistry` exists |

**New key developments:**

- **RFC #3745** (Full-Duplex Session Architecture) — generic session primitive with Phase 5 explicitly targeting World Models (#1987). `DuplexSession` holds session state, KV lease, input ring buffer, and TTL-based GC.
- **PR #2162** (DreamZero) — OpenPI WebSocket serving at `/v1/realtime/robot/openpi` for robotics.
- **RFC #3553** (GR00T) — output extensibility for per-action-key dict output.
- **RFC #1770** (Model Runner V2) — modular `OmniModelState` hooks replacing monolithic GPUModelRunner.
- **vLLM plugin system** — `entry_points` for out-of-tree model registration, merged.
- **HF V-JEPA 2** — `VJEPA2Model` and `VJEPA2ForVideoClassification` in HF transformers (v4.53+). V-JEPA 2.1 not yet supported (HF issue #45496).

### Focus: Enterprise Adoption, Not Upstream Contribution

This design optimizes for enterprise users deploying JEPA models on vLLM-Omni:

- How to bring custom JEPA models (HF Hub, plugin system, OCI artifacts)
- How to serve multiple classification heads on a shared backbone
- How to process continuous video streams with session state
- How to extend to action-conditioned prediction and robotics

## Three-Tier Use Case Model

### Tier 1 — Video Understanding (V-JEPA 2 Encoder)

- **Input:** Video file or live stream (RTSP, V4L2, CSI, WebRTC/MoQ)
- **Output:** Per-clip classifications or feature embeddings
- **API:** `/v1/world/*` (session-based streaming predictions via SSE)
- **Engine:** `LLM_GENERATION` (one-shot forward pass per clip)
- **Enterprise value:** Activity recognition, quality inspection, surveillance analytics, content understanding
- **No RFC dependency** — works today with existing vLLM-Omni infrastructure

**Temporal scope:** Each prediction covers a 16-frame clip (~2.7s at 6fps with stride 8). Predictions are independent — the encoder has no cross-clip memory. For multi-clip temporal reasoning, an external agent or application accumulates predictions over time and reasons about the sequence.

**Tier 1 upgrade path:** When RFC #3745's session state lease generalizes beyond KV cache (Phase 5), encoder latent caching can move into the engine layer, enabling cross-clip latent reuse without re-encoding overlapping frames.

### Tier 2 — World Model Simulation (V-JEPA 2-AC Predictor)

- **Input:** Video + batched candidate action sequences
- **Output:** Predicted future latent states per action sequence
- **API:** `/v1/world/predict` (batched action evaluation)
- **Pipeline:** Encoder (Stage 0) → Predictor (Stage 1) via OmniConnector
- **Enterprise value:** MPC planning, sim-to-real transfer, what-if analysis
- **Depends on:** Multi-stage pipeline support (existing in vLLM-Omni)

**Batched prediction architecture:** The encoder runs once per clip. The predictor evaluates N candidate action sequences in parallel (batch dimension). The encoder's latent output is shared across all N evaluations via the OmniConnector's SharedMemoryConnector (GPU-resident, no PCIe round-trip).

```text
Serving layer → Encoder (Stage 0, run once) → latents
                    ↓
              → Predictor (Stage 1, batched N actions) → N predicted trajectories
                    ↓
              → Return N scored trajectories to client
```

**Planning loop:** Application-layer concern. The client (or a separate planning service) runs CEM/MPC iterations, calling the prediction endpoint multiple times with refined action batches. The encoder output is cached across iterations.

### Tier 3 — Robotics Control (V-JEPA 2-AC + Planning)

- **Input:** Continuous observation stream + robot state
- **Output:** Optimal action trajectory
- **API:** OpenPI-compatible WebSocket at `/v1/realtime/robot/openpi` (adopted from PR #2162/#3673)
- **Architecture:** Tier 2 prediction + application-layer planning loop
- **Enterprise value:** Robot control at 7Hz+
- **Depends on:** Tier 2 + OpenPI serving (PR #2162/#3673)

**OpenPI alignment:** PR #2162 implements OpenPI WebSocket serving for DreamZero (action generation). V-JEPA 2-AC is a predictor (latent prediction), not a policy (action generation). The OpenPI endpoint would return predicted latent states rather than raw actions. A client-side planning layer (MPC/CEM) converts predicted latents to action selection.

## Key Design Decisions

### 1. Engine: Stay on `LLM_GENERATION`

V-JEPA 2's encoder runs a single forward pass per clip. The `LLM_GENERATION` execution type with `OmniGenerationScheduler` handles this correctly: one-shot, no KV cache, no iterative decode loop.

**Why not ReconstructionEngine (#2727)?** The ReconstructionEngine is designed for 3D reconstruction models (VGGT) with sliding-window KV cache and chunked computation. JEPA has no KV cache (`is_attention_free`) and processes complete clips, not chunked sequences.

**Why not a dedicated JEPAEngine?** Premature. `LLM_GENERATION` works. If vLLM-Omni adds a generic FeedForwardEngine later, migration is straightforward (same one-shot forward pass pattern).

**Session state lives in the serving layer:** FrameBuffer, ActionBuffer, and session lifecycle are managed in `serving_world.py`. The engine sees independent forward-pass requests. This is a clean separation — engine does compute, serving layer does state management.

### 2. Session Management: RFC #3745-Compatible, Serving-Layer Implementation

RFC #3745 (Full-Duplex Session Architecture) proposes the `DuplexSession` primitive with explicit Phase 5 support for World Models. We adopt the stable patterns now and plan migration when Phase 5 lands.

**Adopt now (low risk, unlikely to change):**

- Session lifecycle vocabulary: `open_session` / `push_chunk` / `close_session`
- Opaque typed chunk payload (`DuplexChunk`) — modality-agnostic by design
- TTL-based session garbage collection
- Session as the unit of work (not request)

**Don't couple to (high risk, likely to change):**

- `OmniDuplexScheduler` — deep scheduler changes around KV lease and coalescing window
- `DUPLEX_VAD` stage type — debated (optional vs. required), audio-specific
- Barge-in epoch mechanism — implementation detail of flush protocol

**Migration path when RFC #3745 Phase 5 lands:**

- `serving_world.py` sessions become `DuplexSession` instances
- FrameBuffer state becomes a session state lease (generalized from KV lease)
- VisionIOProcessor frames become `DuplexChunk` payloads delivered via SHM ingress ring
- Session GC uses `DuplexSession`'s TTL-based mechanism

### 3. Video Ingest: Keep VisionIOProcessor

Our VisionIOProcessor (GStreamer-based) supports file, RTSP, V4L2, CSI, and WebRTC/MoQ sources with hardware-accelerated decode (NVDEC, VA-API, CPU fallback), FrameBuffer with stride overlap, backpressure, and OmniConnector integration.

vLLM core's DeepStream PR (#41843) is a `VideoBackend` for NVDEC file decode — narrower scope, focused on replacing OpenCV for multimodal LLMs. It delivers 1.88× throughput and 4.4× lower TPOT for file decode.

**Decision:** Keep VisionIOProcessor. Adopt NVDEC decode patterns from DeepStream for the decode stage. Our VisionIOProcessor is a superset — it handles live streams, frame buffering, and backpressure that DeepStream's `VideoBackend` does not.

### 4. Model Registration: Foundation Model + Swappable Heads

V-JEPA 2's architecture separates cleanly into encoder and head:

```python
VJEPA2ForVideoClassification:
    self.vjepa2 = VJEPA2Model(config)        # encoder (~304M params, 81%)
    self.pooler = VJEPA2AttentivePooler(config)  # pooler (~10M params)
    self.classifier = nn.Linear(hidden_size, num_labels)  # head (~0.2M params)
```

Zero weight intertwining. The only coupling is `hidden_size` (1024 for ViT-L, 1536 for ViT-G).

**Multi-head serving:** One frozen encoder backbone, multiple classification heads loaded at startup. Requests specify which head via an adapter parameter. Heads are small (~50-60M params each) — 10 heads add ~600MB, negligible vs. the encoder's ~1.2GB.

**Head constraints:**

- Heads are tied to a specific backbone (`hidden_size` must match)
- Heads trained on V-JEPA 2 ViT-L do not transfer to ViT-G (different `hidden_size`)
- Heads trained on V-JEPA 2.0 may lose accuracy on V-JEPA 2.1 (different learned representations)
- vLLM validates `hidden_size` match before loading a head

**Enterprise model distribution paths:**

| Path | Mechanism | Best For |
| --- | --- | --- |
| HuggingFace Hub + `trust_remote_code` | Publish HF model repo with `config.json` (`model_type: "vjepa2"`) + weights. `vllm serve my-org/my-vjepa --trust-remote-code --omni` | Default path for most users |
| vLLM plugin system (`entry_points`) | Python package registers model in `ModelRegistry` via `vllm.general_plugins` entry point | On-prem, no HF Hub dependency |
| OCI artifact distribution | HF-format model packaged as OCI artifact with SBOMs and signing. Distributed via container registries (quay.io, ECR) | Airgapped / regulated environments |

### 5. Upstream RFC Engagement

| RFC | Strategy | Rationale |
| --- | --- | --- |
| **#3745 Duplex Sessions** | **Adopt patterns, monitor** | Phase 5 targets world models. Align session API surface now. |
| **#1987 World Model** | **Monitor** | Roadmap only — no concrete session design. Superseded by #3745 for session management. |
| **#2162 DreamZero / OpenPI** | **Adopt for Tier 3** | OpenPI WebSocket protocol for robotics. |
| **#41843 DeepStream** | **Adopt patterns** | NVDEC decode in VisionIOProcessor. |
| **#1770 Model Runner V2** | **Monitor** | Prepare for `OmniModelState` migration. |
| **#3427 Embedding Sharing** | **Future** | Encoder output deduplication for multi-session. |
| **#2727 Reconstruction** | **Not adopted** | Different use case (3D reconstruction, not JEPA). |

## Architecture

### Component Mapping

```text
┌─────────────────────────────────────────────────────────────┐
│ API Layer                                                    │
│                                                              │
│  /v1/world/session     - Session lifecycle (create/delete)   │
│  /v1/world/upload      - Video file upload                   │
│  /v1/world/predictions - SSE prediction stream               │
│  /v1/world/predict     - Batched action evaluation (Tier 2)  │
│  /v1/realtime/robot/   - OpenPI WebSocket (Tier 3)           │
│                                                              │
├─────────────────────────────────────────────────────────────┤
│ Serving Layer (serving_world.py)                             │
│                                                              │
│  Session Manager                                             │
│  ├── Session lifecycle (open/push_chunk/close)               │
│  ├── TTL-based GC                                            │
│  ├── Per-session FrameBuffer (stride=8, overlap)             │
│  ├── Per-session ActionBuffer (NTP-synced, Tier 2+)          │
│  └── Head router (adapter name → classification head)        │
│                                                              │
├─────────────────────────────────────────────────────────────┤
│ VisionIOProcessor                                            │
│                                                              │
│  Transport: File / RTSP / V4L2 / CSI / WebRTC / MoQ         │
│  Decode: NVDEC / VA-API / CPU (GStreamer)                    │
│  Output: GPU-resident tensors via OmniConnector              │
│  Backpressure: connector-level flow control                  │
│                                                              │
├─────────────────────────────────────────────────────────────┤
│ Engine Layer                                                 │
│                                                              │
│  Stage 0: V-JEPA 2 Encoder (LLM_GENERATION)                 │
│  ├── Frozen backbone (ViT-L/H/G)                            │
│  ├── Head A: SSv2 classifier (174 classes)                   │
│  ├── Head B: EK100 classifier (3806 classes)                 │
│  └── Head C: Custom enterprise classifier                    │
│                                                              │
│  Stage 1: V-JEPA 2-AC Predictor (Tier 2, LLM_GENERATION)    │
│  ├── Action encoder                                          │
│  ├── Latent predictor (block-causal transformer)             │
│  └── Batched action evaluation (N candidates in parallel)    │
│                                                              │
│  Connector: OmniConnector (SharedMemoryConnector)            │
│  └── GPU-resident latent tensors, no PCIe round-trip         │
│                                                              │
├─────────────────────────────────────────────────────────────┤
│ Observability                                                │
│                                                              │
│  OpenTelemetry spans: input_receive, input_decode,           │
│  input_preprocess, jepa_encode, jepa_predict, jepa_pool,     │
│  output_postprocess                                          │
│  Target: L_comp < 120ms on g6.xlarge                         │
└─────────────────────────────────────────────────────────────┘
```

### Tier 1 Data Flow

```text
Video source → VisionIOProcessor (GStreamer decode)
                    ↓ (GPU tensor via OmniConnector)
              FrameBuffer (accumulate 16 frames, stride 8)
                    ↓ (clip ready)
              V-JEPA 2 Encoder (one-shot forward pass)
                    ↓
              Head router → selected classification head
                    ↓
              SSE prediction stream → client / agent
```

### Tier 2 Data Flow

```text
Video source → Encoder (Stage 0, run once per clip) → latents
                    ↓ (OmniConnector, SharedMemory)
Client actions → Predictor (Stage 1, batched N actions) → N trajectories
                    ↓
              Return scored trajectories → client planning loop
```

## Incremental Delivery

### Phase 1: Single-Head Serving (no dependency)

Register V-JEPA 2 as a standard vLLM-Omni model using HF checkpoints:

- `is_pooling_model=True`, `is_attention_free=True`
- `vllm serve facebook/vjepa2-vitl-fpc16-256-ssv2 --omni --trust-remote-code`
- Video file upload → classification predictions
- World Model API (`/v1/world/*`) with SSE streaming
- VisionIOProcessor for live stream sources
- OpenTelemetry tracing for latency measurement

### Phase 2: Multi-Head Serving

- Load multiple classification heads at startup
- Request-level routing via adapter parameter
- Head metadata validation (`hidden_size` match)
- Enterprise workflow: publish head weights to HF as separate repo

### Phase 3: Enterprise Model Distribution

- Document `trust_remote_code` path for HF-hosted custom models
- Document vLLM plugin system for on-prem deployment
- Document OCI artifact distribution for airgapped environments
- Validate that user-published V-JEPA 2 models load correctly

### Phase 4: AC Predictor (Tier 2)

- Two-stage pipeline: Encoder (Stage 0) → Predictor (Stage 1)
- Batched action sequence evaluation
- OmniConnector with GPU-resident latent handoff
- V-JEPA 2-AC model loading (when available on HF)

### Phase 5: Robotics API (Tier 3)

- OpenPI-compatible WebSocket endpoint (adopted from PR #2162/#3673)
- Continuous observation stream + action output
- Integration with LeRobot / OpenPI client toolchains

### Phase 6: Session Management Migration

- Migrate serving-layer sessions to RFC #3745 `DuplexSession` (when Phase 5 lands)
- Adopt session state lease for encoder latent caching
- Adopt SHM ingress ring for frame delivery

## Open Questions

1. **vLLM adapter API for module-replacement** — Can vLLM's LoRA/adapter machinery handle full module replacement (AttentivePooler + Linear head swap), or only weight-delta LoRA? If not, multi-head routing is implemented in the model layer: `VJepa2Encoder` holds a `heads: dict[str, nn.Module]` mapping and routes encoder output to the requested head based on a request parameter. This is the expected path — vLLM's LoRA is weight-delta only.

2. **V-JEPA 2-AC availability** — V-JEPA 2-AC is not on HuggingFace. Only in Facebook's `facebook-vjepa2` codebase. Tier 2/3 depend on this model becoming available in a loadable format.

3. **V-JEPA 2.1 architecture changes** — HF issue #45496 tracks V-JEPA 2.1 support. Architectural changes (corrected RoPE, learnable modality embeddings, hierarchical features) may require encoder implementation updates.

4. **RFC #3745 Phase 5 timeline** — Phase 5 (World Model generalization) depends on Phases 1-4 completing. Timeline is uncertain. Our serving-layer sessions must remain viable as the long-term solution if Phase 5 is delayed.

5. **OCI model distribution** — No standard exists for distributing HF-format models as OCI artifacts. Need to define the OCI manifest format, layer structure, and tooling for model push/pull.
