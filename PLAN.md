# JEPA Integration into vLLM-Omni: Goals & Scope

> **Status:** Subgoal 5 Complete — Benchmarking Done, HuggingFace Model Selected
> **Created:** 2026-04-16
> **Updated:** 2026-04-24
> **Next:** Phase B - vLLM-Omni Integration with HuggingFace V-JEPA2

---

## 1. Context & Strategic Rationale

### Why This Project Exists

Red Hat is betting on the vLLM ecosystem (OpenShift AI, RHEL AI, vLLM-Omni) as the unified multi-modal inference backbone. World models represent an emerging AI workload class that will not exist in isolation — they will be composed with LLMs, VLMs, and other modalities in production pipelines. Building on vLLM-Omni ensures these components share memory, scheduling, and orchestration from day one.

### The Integration Thesis

Future AI systems will combine world models with language models:

- **VL-JEPA**: Vision-language JEPA predicting continuous text embeddings
- **Cosmos-Reason**: LLM (Qwen3-VL) providing physical reasoning over world model predictions  
- **MLLM-WM fusion**: LLMs for semantics + world models for physics in unified architectures

By centering on vLLM-Omni, we ensure world models and LLMs share a single memory pool and orchestration logic. This avoids the latency penalties of moving tensors between separate serving platforms — critical for real-time applications where world model predictions feed into LLM reasoning or vice versa.

### Why vLLM-Omni Specifically

| Capability | Benefit for World Models |
| ---------- | ------------------------ |
| **Stage Graph architecture** | Disaggregated execution enables sub-10ms latent tensor handoffs between encoder, predictor, and downstream LLM stages |
| **Shared memory pool** | World model latents and LLM KV-cache coexist without cross-process serialization |
| **Flash Attention** | 30-50% latency reduction for ViT-style bidirectional attention (jepa_encode is 65% of compute) |
| **Continuous batching** | Concurrent clip processing; Prithvi-EO-2.0 achieved 4.43x throughput via vLLM scheduling |
| **Production infrastructure** | HTTP/gRPC endpoints, metrics, monitoring — enterprise-ready without custom serving code |
| **Upstream precedent** | IBM/Red Hat successfully integrated Prithvi-EO-2.0 (non-AR ViT) via IOProcessor pattern |
| **Roadmap alignment** | vLLM's planned weight-update APIs will enable online adaptation of world models in future phases |

### Value Proposition

> **Enable world models as composable components in vLLM-Omni pipelines** — leveraging shared memory, unified scheduling, and kernel optimizations to achieve low-latency inference that can feed into or consume from LLM stages without platform boundaries.

---

## 2. Decisions Made (Q1-Q5)

| Question | Decision | Rationale |
| -------- | -------- | --------- |
| **Q1: Inference vs Infrastructure** | Inference serving first | vLLM-Omni is strategic backbone; world model workflows (state, planning, RL) in later phases |
| **Q2: First-Class Citizen** | Evolve upstream, not masquerade | Contribute native JEPA primitives via IOProcessor pattern; IBM/Prithvi precedent shows path |
| **Q3: Cross-Request State** | Within-session for PoC | async_chunk + FrameBuffer handles Stride=8 within single WebSocket; cross-reconnection in Phase B/C |
| **Q4: Online RL** | Frozen for PoC; vLLM chosen for roadmap | Current: inference-only. Future: vLLM's planned weight-update APIs enable online adaptation |
| **Q5: Action-Conditioning** | Multi-stage with action stub | Stage 0 = encoder, Stage 1 = predictor with action input (zeros initially); proves plumbing early |

---

## 3. PoC Success Metric

**Primary metric**: Reduce computational latency (L_comp) from 188ms to **<120ms** on g6.xlarge (L4 GPU)

**Secondary**: Profile on production-class hardware (A100/H100) for deployment targets

### Baseline Breakdown (HuggingFace V-JEPA2 on M4 Pro/MPS)

See `docs/benchmark-results-2026-04-24.md` for full investigation.

| Stage | Time (ms) | % of L_comp | Optimization Path |
| ----- | --------- | ----------- | ----------------- |
| input_decode | 16.6 | 2.6% | NVDEC GPU decode |
| input_preprocess | 3.3 | 0.5% | Already fast |
| **model_forward** | 558 | 87.2% | Flash Attention on CUDA |
| output_postprocess | 0.003 | ~0% | — |
| **Total L_comp** | 640 | 100% | Target: <400ms on L4 |

**Note:** g6.xlarge (L4 GPU) numbers from vjepa2-demo were 188ms but measured on different hardware. M4 Pro/MPS baseline is 640ms. Primary optimization target is CUDA with Flash Attention.

### Key Finding: Use HuggingFace Model Directly

Investigation revealed our custom encoder used `nn.MultiheadAttention` (3x slower than SDPA). Rather than reimplement, we'll wrap HuggingFace's optimized model:

```python
from transformers import AutoModelForVideoClassification
model = AutoModelForVideoClassification.from_pretrained("facebook/vjepa2-vitl-fpc16-256-ssv2")
```

**Rationale:** PoC goal is platform integration, not encoder reimplementation.

---

## 4. Architecture

### Design Philosophy

**Do not port vjepa2-demo — redesign for vLLM-Omni.**

The vjepa2-demo serves as a reference for understanding V-JEPA's computational requirements, but our implementation should optimize from first principles for:

1. **Low-latency inference**: GPU-accelerated video decode, pipelined preprocessing, Flash Attention
2. **Architectural fit**: Native Stage Graph integration, IOProcessor pattern, SharedMemoryConnector
3. **Shared infrastructure**: Vision IOProcessor serves multiple vision encoders (V-JEPA, CLIP/SigLIP), not a V-JEPA-specific path

### Hybrid Design: Stage Graph + IOProcessor

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                      vLLM-Omni Stage Graph                              │
│                     (System Orchestrator)                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────────────┐                                                │
│  │  Vision IOProcessor │ ─── tubelets ──►  Stage 0: V-JEPA Encoder      │
│  │  (shared infra)     │ ─── frames ────►  Stage 0: CLIP/SigLIP         │
│  └─────────────────────┘                                                │
│           │                                                             │
│   ┌───────────────────┐    SharedMemory     ┌──────────────────────┐    │
│   │  Stage 0: Encoder │    Connector        │  Stage 1: Predictor  │    │
│   │  (ViT-L + Flash)  │ ──────────────────► │  (+ Pooler + Head)   │    │
│   └───────────────────┘    (<10ms)          └──────────────────────┘    │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

See `docs/diagrams/` for detailed architecture visualizations.

### Responsibility Split

**Stage Graph provides:**

- Request routing and scheduling
- Inter-stage communication via connectors
- Pipeline orchestration (async_chunk for within-request streaming)
- Production serving (HTTP/gRPC endpoints, metrics, monitoring)

**Vision IOProcessor provides:**

- Hardware-accelerated video decode (pluggable backends)
- Frame buffering with configurable stride/overlap
- Patchification and normalization (GPU-accelerated)
- Output post-processing (logits → predictions)

### Vision IOProcessor: Pluggable Decode Backends

```text
Video Stream → Decode → FrameBuffer (N frames, stride=S) → Patchify & Normalize → tubelets
                 │
                 ├── NVDEC + CV-CUDA  (optimal GPU path, NVIDIA)
                 ├── VA-API + OpenCL  (cross-platform GPU, AMD/Intel)
                 └── FFmpeg + OpenCV  (CPU fallback)
```

The Vision IOProcessor is **shared infrastructure** — it can feed both V-JEPA encoders (tubelets) and traditional vision encoders like CLIP/SigLIP (frames), enabling incremental adoption without duplicating preprocessing logic.

### Zero-Copy GPU Memory Handoff

While L_comp is our optimization target, a frequently overlooked **hidden bottleneck** is VRAM-to-VRAM copies between the decoder and the model's expected tensor format.

**Requirements:**

- NVDEC outputs directly to GPU memory — do not round-trip through CPU
- CV-CUDA processes frames in-place on GPU
- Use **zero-copy handles** (CUDA Interop or DMA-BUF) to pass tubelets to Stage 0
- FrameBuffer should hold GPU tensor references, not CPU arrays

```text
NVDEC → [GPU Memory] → CV-CUDA patchify → [GPU Tensor] → Stage 0 encoder
              │                                  │
              └──────── zero-copy (same VRAM) ───┘
```

This ensures the entire decode → preprocess → encode pipeline stays on-device without PCIe round-trips.

---

## 5. What the PoC Proves

| Claim | How PoC Validates |
| ----- | ----------------- |
| Stage Graph works for non-AR vision encoders | V-JEPA runs successfully in stage_type: llm |
| IOProcessor handles video without tokenization | Frames processed via FrameBuffer, no dummy tokens |
| Multi-stage architecture ready for action inputs | Stage 1 accepts action input (zeros stub) |
| Flash Attention reduces encoder latency | jepa_encode < 85ms (vs 123ms baseline) |
| SharedMemoryConnector achieves sub-10ms handoff | Measured inter-stage transfer time |
| Stride=8 within-session streaming works | async_chunk + FrameBuffer delivers predictions every ~94ms |

---

## 6. What the PoC Defers

| Capability | Deferred To | Notes |
| ---------- | ----------- | ----- |
| Cross-reconnection state | Phase B | Requires custom session layer outside vLLM-Omni |
| Actual action-conditioned inference | Phase B | Stub is ready; needs V-JEPA 2-AC model integration |
| Online weight updates | Phase C | Awaiting vLLM roadmap (weight-update APIs) |
| Planning loops (CEM/MPPI) | Phase C | Requires solver integration outside inference path |
| Continuous cross-request streaming | Phase B/C | Beyond single-WebSocket scope |

---

## 7. Phased Roadmap

### Phase A: Inference PoC (Complete)

1. ✓ Goals & Scope Review
2. ✓ Visualization of architecture (see `docs/diagrams/`)
3. ✓ Multi-stage pipeline design (see `docs/superpowers/specs/2026-04-20-vjepa-pipeline-design.md`)
4. ✓ Vision IOProcessor design (integrated with Step 3)
5. ✓ Implementation of Steps 3+4 (encoder → predictor with action stub)
6. ✓ Benchmarking vs vjepa2-demo (see `docs/benchmark-results-2026-04-24.md`)
   - Discovered GPU sync bug in timing code
   - Custom encoder 2.7x slower than HuggingFace (nn.MHA vs SDPA)
   - **Decision:** Use HuggingFace model directly for vLLM-Omni integration

### Phase B: Expand Inference

6. V-JEPA 2-AC integration (action inputs replace stub)
7. Cross-reconnection session layer
8. Connector optimization for batched throughput
9. ViT-G support with tensor parallelism

### Phase C: World Model Workflows

10. Integration with vLLM weight-update APIs (when available)
11. Planning loop orchestration (CEM/MPPI solvers)
12. Continuous streaming ingestion layer

---

## 8. Hardware Targets

| Hardware | Purpose |
| -------- | ------- |
| **g6.xlarge (L4)** | Primary benchmark target for apples-to-apples comparison with vjepa2-demo baseline |
| **A100/H100** | Production deployment profiling; larger Flash Attention gains expected |

---

## 9. Key References

### vLLM Patterns to Follow

- `vllm/tests/plugins/prithvi_io_processor_plugin/` — IOProcessor example (IBM/NASA)
- `vllm/model_executor/models/terratorch.py` — Encoder-only with multimodal
- `vllm/model_executor/models/interfaces.py` — SupportsMultiModal, IsAttentionFree protocols

### vLLM-Omni Patterns to Follow

- `vllm_omni/model_executor/models/qwen3_tts/` — Multi-stage pipeline example
- `vllm_omni/distributed/omni_connectors/` — SharedMemoryConnector usage
- `vllm_omni/model_executor/stage_input_processors/` — custom_process_input_func examples

### V-JEPA Reference

- `vjepa2-demo/app/model.py:74-178` — Current inference implementation
- `vjepa2-demo/app/pipeline.py:19-82` — FrameBuffer pattern
- `vjepa2-demo/benchmark/results/` — Baseline latency measurements

---

## 10. Architecture Diagrams (Subgoal 2 ✓)

Detailed D2 diagrams created in `docs/diagrams/`:

| Diagram | Purpose |
| ------- | ------- |
| `00-nomenclature` | Visual language spec and color palette |
| `01-vllm-architecture` | vLLM + vLLM-Omni baseline (stage-based view) |
| `02-vllm-jepa-architecture` | V-JEPA extensions with Vision IOProcessor |
| `03-timing-diagram` | Stride=8 overlap strategy with async_chunk |
| `04-component-mapping` | vjepa2-demo → vLLM-Omni migration reference |
| `05-interface-boundaries` | Stage Graph vs IOProcessor responsibilities |

Key findings from visualization:

- **Vision IOProcessor** is shared infrastructure (serves V-JEPA and CLIP/SigLIP)
- **Pluggable decode backends** enable GPU acceleration (NVDEC, VA-API) with CPU fallback
- **Tubelets** terminology better reflects spatio-temporal patches (B, N, C, H, W)

---

## 11. Implementation Summary (Subgoal 4 ✓)

### vllm_jepa Plugin (Main Repo)

| Component | Path | Status |
| --------- | ---- | ------ |
| Plugin scaffolding | `vllm_jepa/` | ✓ Complete |
| PatchProfile | `vllm_jepa/io_processor/patch_profile.py` | ✓ Complete |
| FrameBuffer | `vllm_jepa/io_processor/frame_buffer.py` | ✓ Complete |
| DecodeBackend + FFmpeg | `vllm_jepa/backends/` | ✓ Complete |
| Backend Registry | `vllm_jepa/backends/__init__.py` | ✓ Complete |
| VisionIOProcessor | `vllm_jepa/io_processor/vision.py` | ✓ Complete |
| Integration Tests | `tests/test_integration.py` | ✓ 24 tests passing |

### vllm-omni Extensions (feature/jepa-stages branch)

| Component | Path | Status |
| --------- | ---- | ------ |
| Stage Types | `vllm_omni/config/stage_config.py` | ✓ JEPA_ENCODER, JEPA_PREDICTOR |
| V-JEPA Models | `vllm_omni/model_executor/models/vjepa/` | ✓ Encoder, Predictor, pipeline.yaml |
| async_chunk Processor | `vllm_omni/model_executor/stage_input_processors/vjepa.py` | ✓ Complete |

### Key Implementation Details

- **Profile-aware patching**: V-JEPA tubelets (t=2, h=w=16) vs CLIP patches (t=1, h=w=14)
- **Pluggable backends**: FFmpegBackend working, NVDEC/VA-API stubs ready
- **Per-request buffering**: FrameBuffer with stride=8 overlap for streaming
- **Zero-copy ready**: DMA-BUF abstraction designed, CPU fallback implemented

### Next Steps (Phase B)

1. ✓ ~~Run benchmarks~~ — Complete (see `docs/benchmark-results-2026-04-24.md`)
2. Wrap HuggingFace V-JEPA2 model for vLLM-Omni Stage Graph
3. Implement GStreamer-based VisionIOProcessor (per plan in `.claude/plans/`)
4. Implement NVDEC backend for GPU decode
5. Benchmark on g6.xlarge (L4 GPU) with Flash Attention
