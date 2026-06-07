# ~~StageEngineCoreProc CPU overhead causes bimodal inference latency on ARM (DGX Spark)~~

> **UPDATE 2026-06-07:** This issue report was based on incorrect assumptions.
> The `/v2/models/vjepa2/infer` benchmark endpoint bypasses vLLM-Omni's engine
> entirely — it loads a second HF model and calls it directly. The measured
> bimodality comes from CPU-side preprocessing overhead (PyAV decode, HF
> VideoProcessor, numpy operations) in our serving code, not from
> `StageEngineCoreProc`. The fix is to route all inference through the engine
> via a new `FeedForwardEngine`, which also eliminates the duplicate model.
> See `docs/superpowers/plans/2026-06-07-feedforward-engine.md` for the plan.

## Summary

vLLM-Omni's `StageEngineCoreProc` introduces 75–118 ms of CPU-side overhead per request on ARM (NVIDIA DGX Spark / GB10), resulting in bimodal end-to-end latency for non-autoregressive models with fast forward passes. Stock vLLM's `EngineCore` on the same hardware shows only ~10 ms overhead per request.

## Affected workloads

The issue affects **non-autoregressive, single-forward-pass models** served through vLLM-Omni's multi-stage pipeline where:

- GPU compute per request is short (< 200 ms), making CPU overhead a significant fraction of total latency
- Requests are serialized (concurrency = 1), so inter-request CPU gaps are not hidden by overlap

Observed with V-JEPA 2 (ViT-L, 375M params, ~64 ms GPU compute). Any vision encoder, MAE, or other pooling model with similar compute would be affected.

Autoregressive LLM workloads are **not affected** because their per-step GPU compute is memory-bandwidth-bound (~1–2 ms per decode step), and the scheduler overhead is amortized across hundreds of steps per request.

## Affected hardware

- **NVIDIA DGX Spark (GB10)**: ARM Cortex-X925 / Cortex-A725 CPU, confirmed affected
- Other **ARM-based NVIDIA platforms** (Jetson, Grace Hopper GH200) likely affected — the overhead is CPU-side Python processing, not GPU or memory specific
- **x86 platforms** (AWS g6.xlarge with AMD EPYC): **not affected** — vLLM-Omni latency is stable (encode std = 1.4 ms)

## Reproduction

### Setup

- NVIDIA DGX Spark (GB10, 128 GB unified memory, ARM Cortex-X925/A725)
- vLLM-Omni container (`quay.io/fzdarsky/vllm-omni-jepa-cuda:latest`) serving `facebook/vjepa2-vitl-fpc16-256-ssv2`
- `--enforce-eager --gpu-memory-utilization 0.2`

### Observed behavior

Sequential single-clip inference requests via `POST /v2/models/vjepa2/infer` show bimodal latency:

```
  [req   0]   341ms    [req  10]   141ms
  [req   1]   334ms    [req  11]   166ms
  [req   2]   368ms    [req  12]   165ms
  [req   3]   327ms    [req  13]   165ms
  [req   4]   331ms    [req  14]   166ms
  [req   5]   134ms    [req  15]   166ms
  [req   6]   136ms    [req  16]   371ms
  [req   7]   140ms    [req  17]   367ms
  [req   8]   132ms    [req  18]   360ms
  [req   9]   133ms    [req  19]   374ms
```

Encode stage from Jaeger traces: mean = 163 ms, **std = 101 ms**, p50 = 252 ms, p95 = 272 ms.

### Expected behavior

The same model loaded via plain PyTorch (`from_pretrained` + `.to("cuda")`) on the same GB10 hardware produces **stable** latency: mean = 180 ms, **std = 1.0 ms**.

Stock vLLM with GTE-large (335M params, similar architecture) via `LLM.embed()` on the same GB10: mean = 15 ms, **std = 0.7 ms**.

### Control: x86 (g6.xlarge, L4)

Same vLLM-Omni server, same model, same benchmark on AWS g6.xlarge (AMD EPYC, NVIDIA L4): encode mean = 61 ms, **std = 1.4 ms** — perfectly stable.

## Root cause analysis

### nsys profiling

Profiling the vLLM-Omni process with `nsys profile --trace=cuda` (wrapping the `vllm serve` process, not system-wide) reveals:

| Metric | Value |
|--------|-------|
| `cudaLaunchKernel` | 87.6% of CUDA API time (fast, consistent) |
| `cudaMemcpyAsync` | 1.0% of CUDA API time (max 0.4 ms per call) |
| GPU utilization | **21%** |
| Total GPU kernel time | 1285 ms for 20 requests (64 ms / request) |
| Inter-kernel-launch gaps > 50 ms | **19 gaps** (75–118 ms each) |

The 19 gaps > 50 ms map exactly to the 19 inter-request boundaries. Each gap is a period where the GPU is idle, waiting for the CPU to process the next request through the scheduler, IPC, and model runner pipeline.

### Breakdown

```
Per-request on GB10 (ARM):
  GPU compute (GEMM, attention, etc.):  ~64 ms  (stable, std = 0.12 ms)
  CPU overhead (scheduler, IPC, staging): 75–118 ms  (variable)
  Total end-to-end:                     139–182 ms  (bimodal)

Per-request on g6.xlarge (x86):
  GPU compute:                          ~61 ms  (stable)
  CPU overhead:                         ~25 ms  (stable)
  Total end-to-end:                     ~86 ms  (stable)
```

### What was ruled out

Extensive investigation ruled out these alternative hypotheses:

| Hypothesis | How tested | Result |
|------------|-----------|--------|
| Unified memory page migration | `cudaMemAdvise` + `cudaMemPrefetchAsync` | No effect |
| PyTorch caching allocator | Pre-alloc 20 GB + free | Stable |
| Double weight loading | Skip `load_weights()` copy | Stable |
| NCCL distributed init | Subprocess + `init_process_group` | Stable |
| Thread pool execution | `concurrent.futures.ThreadPoolExecutor` | Stable |
| Container environment | Same tests inside and outside container | Both stable |
| `cudaMemcpyAsync` directly | Pure PyTorch copy benchmark | Stable once warm |
| Model loading path | HF repo ID, local dir, safetensors iterator | All stable |
| `output_hidden_states=True` | Removed | Not used in inference path |

All of these were tested in isolation on the GB10 — every one is stable. The bimodality only appears through vLLM-Omni's full `StageEngineCoreProc` pipeline.

### Difference from stock vLLM

`StageEngineCoreProc` inherits from vLLM's `EngineCoreProc` and adds:
- Orchestrator for multi-stage coordination
- `OmniGenerationScheduler` (vs stock scheduler)
- Inter-stage IPC via `OmniConnector`
- Additional request lifecycle management

On ARM, the combined overhead of these additions creates 75–118 ms CPU gaps between kernel launches, starving the GPU.

## Impact

| Server | Hardware | Model | L_comp | RTF | Encode std |
|--------|----------|-------|--------|-----|------------|
| vllm-omni | GB10 (ARM) | ViT-L | 136 ms | 3.92 | **101 ms** |
| vllm-omni | L4 (x86) | ViT-L | 86 ms | 6.20 | **1.4 ms** |
| vjepa2-demo | GB10 (ARM) | ViT-L | 229 ms | 2.33 | 6 ms |
| Stock vLLM | GB10 (ARM) | GTE-large | 15 ms | — | 0.7 ms |

vLLM-Omni on ARM (GB10) is **2.2x faster than vjepa2-demo** on average, but the p99 latency is worse due to bimodality. The 75–118 ms CPU overhead is not visible on x86 because it runs faster (~25 ms).

## Suggested investigation

1. Profile `StageEngineCoreProc`'s request processing loop on ARM to identify which Python operations dominate the 75–118 ms inter-request gap
2. Compare with `EngineCoreProc`'s loop to identify the specific additions that cause the overhead
3. Consider pipelining: begin staging the next request's inputs while the current one is computing on GPU
