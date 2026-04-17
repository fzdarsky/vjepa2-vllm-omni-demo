# JEPA Integration into vLLM-Omni: Goals & Scope

> **Status:** Subgoal 1 Complete — Scope Agreed
> **Created:** 2026-04-16
> **Updated:** 2026-04-17
> **Next:** Subgoal 2 - Visualization of Architecture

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

### Baseline Breakdown (vjepa2-demo on g6.xlarge)

| Stage | Time (ms) | % of L_comp | Optimization Path |
| ----- | --------- | ----------- | ----------------- |
| input_receive | 0.6 | 0.3% | — |
| input_open | 3.1 | 1.6% | — |
| input_decode | 10.2 | 5.4% | Pipelined in async_chunk |
| **input_preprocess** | 34.8 | 18.5% | IOProcessor on GPU, pipelined |
| **jepa_encode** | 123.2 | 65.7% | Flash Attention 3/4, CUDA graphs |
| jepa_pool | 15.4 | 8.2% | Fuse with predictor stage |
| output_postprocess | 0.2 | 0.1% | — |
| **Total L_comp** | 187.6 | 100% | Target: <120ms |

### Expected Gains

- **jepa_encode** (123ms → ~60-85ms): Flash Attention historically gives 30-50% reduction on ViT-style attention
- **input_preprocess** (35ms → ~10-15ms): GPU-based preprocessing, pipelined with async_chunk
- **jepa_pool**: Fused into predictor stage, eliminating handoff

---

## 4. Architecture

### Hybrid Design: Stage Graph + IOProcessor

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      vLLM-Omni Stage Graph                              │
│                     (System Orchestrator)                               │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   ┌───────────────────┐    SharedMemory     ┌───────────────────┐      │
│   │     Stage 0       │    Connector        │     Stage 1       │      │
│   │     Encoder       │ ──────────────────► │    Predictor      │      │
│   └───────────────────┘    (<10ms)          └───────────────────┘      │
│           │                                         │                   │
│           │ IOProcessor                             │ IOProcessor       │
│           ▼                                         ▼                   │
│   ┌───────────────────┐                     ┌───────────────────┐      │
│   │ • FrameBuffer     │                     │ • Action input    │      │
│   │   (Stride=8)      │                     │   (zeros stub)    │      │
│   │ • Patchify        │                     │ • Latent predict  │      │
│   │ • ViT-L encode    │                     │ • Pool + classify │      │
│   │ • Flash Attention │                     │                   │      │
│   └───────────────────┘                     └───────────────────┘      │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

### Responsibility Split

**Stage Graph provides:**
- Request routing and scheduling
- Inter-stage communication via connectors
- Pipeline orchestration (async_chunk for within-request streaming)
- Production serving (HTTP/gRPC endpoints, metrics, monitoring)

**IOProcessor provides:**
- Video frame preprocessing (FrameBuffer, patchification)
- Tensor handling without tokenization
- Output post-processing (logits → predictions)
- Model-specific I/O transformations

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

### Phase A: Inference PoC (Current)

1. ✓ Goals & Scope Review
2. Visualization of architecture
3. Multi-stage pipeline design (encoder → predictor with action stub)
4. IOProcessor implementation for video frames
5. Benchmarking vs vjepa2-demo (target: L_comp < 120ms)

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

## 10. Open Items for Visualization (Subgoal 2)

Before implementation, we need detailed diagrams showing:

1. **Data flow**: Frame → patches → latents → predictions (with tensor shapes)
2. **Timing diagram**: Stride=8 overlap strategy with async_chunk
3. **Component mapping**: vjepa2-demo components → vLLM-Omni equivalents
4. **Interface boundaries**: What IOProcessor handles vs. what Stage Graph handles
