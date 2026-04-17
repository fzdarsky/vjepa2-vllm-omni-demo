# JEPA Integration into vLLM-Omni

Research project exploring V-JEPA 2 integration with vLLM-Omni's multi-stage pipeline.

## Project Structure

- `docs/` — Committed documentation (cross-repo-analysis.md)
- `notes/` — Working notes (gitignored)
- `vllm/`, `vllm-omni/`, `vjepa2-demo/` — Child repos (gitignored, cloned separately)
- `research` — Symlink to external research repo (gitignored)

## Key Decisions (Q1-Q5)

- Inference serving first (not world model workflows)
- Evolve upstream via IOProcessor pattern (IBM/Prithvi precedent)
- Within-session state for PoC (async_chunk + FrameBuffer)
- Frozen weights for PoC (vLLM weight-update APIs in future)
- Multi-stage with action stub (encoder → predictor, zeros initially)

## Architecture

Hybrid: Stage Graph (orchestration) + IOProcessor (execution)

- Stage 0: Encoder (FrameBuffer, patchify, ViT-L, Flash Attention)
- Stage 1: Predictor (action input stub, latent prediction, pooling)
- Connector: SharedMemoryConnector (<10ms handoff)

## Success Metric

L_comp < 120ms on g6.xlarge (baseline: 188ms from vjepa2-demo)

## Key References

- `.claude/plans/` — Full scope document (PLAN.md)
- `docs/cross-repo-analysis.md` — Interface inventory
- `vjepa2-demo/benchmark/results/` — Baseline measurements
