# JEPA-Architecture Model Support in vLLM-Omni

**Date:** 2026-05-13
**Status:** Design — brainstorming complete, not yet implementing
**Builds on:** 2026-04-20-vjepa-pipeline-design.md (Phase A design, still valid)

## Context

Six upstream vLLM/vLLM-Omni RFCs/PRs are in-flight that collectively enable infrastructure for JEPA-architecture models:

| RFC/PR | Focus | JEPA Relevance |
|--------|-------|----------------|
| #1987 World Model | Stateful sessions, action I/O | Session lifecycle for FrameBuffer/ActionBuffer |
| #2727 Reconstruction Engine | Chunked feed-forward computation | Validates chunking pattern for non-AR models |
| #2115 Composable Layer | Stage graph, inter-stage handoff | Encoder→predictor composition |
| #3427 Embedding Sharing | Content-addressed latent cache | Encoder output deduplication |
| #1951 Streaming Input | Chunked HTTP, incremental ingestion | Real-time video + action streams |
| #41843 DeepStream Backend | Zero-copy NVDEC GPU decode | GPU-resident frame pipeline |

This design captures how V-JEPA 2 and V-JEPA 2-AC support would be implemented assuming these RFCs land, which to engage during design, and how to introduce the pieces incrementally.

## Key Design Decisions

### 1. V-JEPA 2 is a Foundation Model, Not (Just) a World Model

V-JEPA 2's encoder (ViT-L/H/G, ~304M params, 81% of total) is a shared foundation that serves multiple downstream use cases via swappable heads:

- **Light heads as adapters** (~50M params each): SSv2 classification (174 classes), EK100 (3806 classes) — AttentivePooler + Linear. Map to vLLM's adapter/LoRA machinery.
- **AC predictor as separate stage** (~22M+ params): Action-conditioned transformer with action_encoder + state_encoder. Too large for an adapter — a second model that consumes encoder output + action input. Maps to Composable Layer (RFC #2115).

**Two-tier integration:**
- **Tier 1** (no RFC dependency): Encoder as standard vLLM pooling model + light heads as adapters
- **Tier 2** (RFC-dependent): AC predictor as composable stage + world model sessions

**Rationale:** RFC #1987 equates "world model" with "action-conditioned." V-JEPA 2 (without AC) satisfies the broader ML definition of a world model (learns representations, maintains state, predicts future states, enables simulation) but doesn't require action input. V-JEPA 2-AC does. Treating the encoder as a foundation model and the AC predictor as a world model head resolves this taxonomy mismatch without fighting the RFC's scope.

### 2. RFC Engagement Strategy: Hybrid — Pick Battles

| RFC | Strategy | Rationale |
|-----|----------|-----------|
| #1987 World Model | **Engage** — request extensibility | JEPA's latent-space prediction differs from assumed pixel-space output |
| #2115 Composable Layer | **Engage** — validate dense tensors + fan-in | Encoder→predictor needs GPU-resident tensor handoff + dual inputs |
| #2727 Reconstruction | Monitor | Chunking pattern overlaps, validate compatibility |
| #1951 Streaming Input | Monitor | Check dual-stream (video + actions) support |
| #3427 Embedding Sharing | Adopt | Performance optimization, no structural dependency |
| #41843 DeepStream | Adopt | Zero-copy GPU decode, adopt GStreamer patterns |

### 3. RFC Contributions: Extensibility, Not Scope Expansion

Framing: "Don't expand scope — don't design it out." Six zero-cost extensibility asks.

**RFC #1987 asks:**
1. **Extensible session type** — string `type`/`mode` field (not enum) in session creation. Allows future RFCs to add non-action-conditioned world model types without schema changes.
2. **Discriminated union for predictions** — `{"type": "action"|"video"|..., "data": {...}}` envelope pattern. Allows latent/embedding output types in future without API versioning.
3. **Composable model specification** — don't hardcode `model` as single monolithic ID. Allow optional composition metadata (reserved field) for foundation+head patterns.
4. **Optional action input** — schema accepts but doesn't require actions. Server-side validation per model type, not schema-level mandate.

**RFC #2115 asks:**
5. **Data-agnostic connectors** — document that `OmniConnectorBase.put()/get()` supports dense GPU-resident tensors (CUDA IPC), not just sparse token payloads. SharedMemoryConnector must support GPU tensors without PCIe roundtrip.
6. **Fan-in topology** — explicitly document whether `input_sources: [0, -1]` (stage consuming from upstream + external client input) is supported. Clarify synchronization semantics for inputs arriving at different rates.

**Pitch:** "We're integrating V-JEPA 2 into vLLM-Omni and found RFC #1987 aligns well with our action-conditioned variant. V-JEPA 2 also supports non-action-conditioned use cases that share session lifecycle infrastructure. Rather than expanding scope, we suggest small extensibility affordances — optional fields, extensible type discriminators, data-agnostic connectors — so a future RFC can add other world model types without breaking changes."

### 4. Stable Integration Surface

The external API stays the same from Phase 1 (monolithic model) through Phase 3 (decomposed foundation + AC predictor). Four design choices ensure this:

1. **Output format is head-agnostic** — prediction responses support class logits, latent states, and raw embeddings from day 1
2. **Session creation accepts optional `head` parameter** — ignored in Phase 1, selects adapter in Phase 2+
3. **Action input is optional** — API accepts it, Phase 1 ignores it, Phase 3 requires it
4. **Model registration uses generic "vjepa2" family** — head/probe is configuration, not a separate model name

### 5. HuggingFace Model Ecosystem

HF models are monolithic (encoder+predictor+pooler+classifier in one checkpoint) but cleanly decomposable at runtime — zero weight intertwining. Each component is a separate `nn.Module` coupled only through output dimension (1024 for ViT-L).

Current state:
- V-JEPA 2-AC is **not on HuggingFace** — only in facebook-vjepa2 codebase
- No encoder-only checkpoints on HF — all include SSv2 probe weights
- Facebook's native format is compositional — separate state_dict keys

Strategy: Start with monolithic HF checkpoints (users post-train encoder+probe or encoder+AC-predictor for their use case). Decomposition into foundation + adapter comes later without breaking the integration surface.

## Incremental Introduction Path

### Phase 1: Encoder as vLLM Model (no RFC dependency)

Register V-JEPA 2 as a standard vLLM model using existing HF checkpoints. `is_pooling_model=True`, `is_attention_free=True`. Delivers video understanding via `/v1/embeddings`.

**Open question:** vLLM scheduler behavior for non-AR models needs investigation.

### Phase 2: Sessions + State (needs #1987)

Adopt World Model RFC's session lifecycle. Session holds frame history, action history, encoder latent cache. Prediction output supports multiple types.

### Phase 3: Encoder-Predictor Split (needs #2115)

Split V-JEPA 2-AC into two composable stages. Stage 0: Encoder (shared foundation). Stage 1: AC Predictor (action-conditioned). Dense latent tensor connector with fan-in (encoder latents + client actions).

### Phase 4: Real-time Streaming (needs #1951 + #41843)

GStreamer → NVDEC → GPU tensors → FrameBuffer. Dual-stream ingestion (video + actions). SSE/WebSocket continuous predictions.

### Phase 5: Encoder Caching (needs #3427)

Content-addressed EmbeddingCache for encoder output deduplication. Single-flight coalescing. Cross-node sharing.

**Key property:** Tier 1 (Phases 1-2) and Tier 2 (Phases 3-5) develop in parallel. Each phase delivers value independently.

## Open Questions

1. **vLLM scheduler for non-AR models** — how does vLLM schedule a model with no KV cache and a single forward pass? Need to investigate `is_pooling_model` and `is_attention_free` code paths.
2. **Adapter API for vision heads** — vLLM's LoRA is weight-delta for text models. Can it handle module-replacement (pooler + linear head swap)? May need adapter API extension.
3. **Transport mismatch** — RFC #1987 assumes MessagePack serialization. VisionIOProcessor uses GStreamer buffers. Are these orthogonal (pluggable transport layer) or competing approaches?
4. **Encoder sharing across sessions** — is this RFC #2115's concern (shared stages) or #3427's (embedding cache)? Boundary needs clarification.
