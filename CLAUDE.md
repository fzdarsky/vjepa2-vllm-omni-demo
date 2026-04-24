# JEPA Integration into vLLM-Omni

Research project exploring V-JEPA 2 integration with vLLM-Omni's multi-stage pipeline.

## Project Structure

- `docs/` — Committed documentation (cross-repo-analysis.md)
- `docs/diagrams/` — D2 architecture diagrams (see README.md for inventory)
- `notes/` — Working notes (gitignored)
- `vllm/`, `vllm-omni/`, `vjepa2-demo/` — Child repos (gitignored, cloned separately)
- `research` — Symlink to external research repo (gitignored)

## Key Decisions (Q1-Q5)

- Inference serving first (not world model workflows)
- Evolve upstream via IOProcessor pattern (IBM/Prithvi precedent)
- Within-session state for PoC (async_chunk + FrameBuffer)
- Frozen weights for PoC (vLLM weight-update APIs in future)
- Multi-stage with action stub (encoder → predictor, zeros initially)

## Design Philosophy

**Redesign for vLLM-Omni, not port vjepa2-demo.** Optimize for low-latency and architectural fit.

## Architecture

Hybrid: Stage Graph (orchestration) + Vision IOProcessor (preprocessing)

- Vision IOProcessor: Decode (NVDEC/VA-API/FFmpeg) → FrameBuffer → Patchify & Normalize
- Stage 0: Encoder (ViT-L + Flash Attention)
- Stage 1: Predictor (action input stub, latent prediction, pooling)
- Connector: SharedMemoryConnector (<10ms handoff)

**Critical:** Zero-copy GPU memory handoff — use CUDA Interop/DMA-BUF, no PCIe round-trips.

## Success Metric

L_comp < 120ms on g6.xlarge (baseline: 188ms from vjepa2-demo)

## Development Environment

**Setup:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Running tests:**

```bash
pytest tests/ -v
```

**Note:** `pytest.ini` is pre-configured with `asyncio_mode = auto`.

## Key References

- `PLAN.md` — Full scope document with roadmap
- `docs/diagrams/README.md` — **Read before editing diagrams** (D2 build commands, visual language)
- `docs/cross-repo-analysis.md` — Interface inventory
- `vjepa2-demo/benchmark/results/` — Baseline measurements
