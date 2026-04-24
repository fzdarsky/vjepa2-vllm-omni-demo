# Benchmark Results: V-JEPA Implementation Analysis

> **Date:** 2026-04-24  
> **Hardware:** Apple M4 Pro (MPS backend)  
> **Video:** ucf101-archery.mp4, 16 frames @ 256x256

---

## Executive Summary

Initial benchmarks showed a suspicious 25x speedup over the vjepa2-demo baseline. Investigation revealed a **GPU synchronization bug** in our timing code — async GPU operations were completing after timing stopped. After fixing the bug:

| Implementation | L_comp (ms) | RTF | Status |
|----------------|-------------|-----|--------|
| vjepa2-demo baseline | 641 | 0.83 | Reference |
| HuggingFace V-JEPA2 | 640 | 0.83 | Matches baseline |
| vllm-jepa (nn.MHA) | 1712 | 0.31 | 2.7x slower |

**Root cause:** Our encoder used `nn.MultiheadAttention` instead of `F.scaled_dot_product_attention` (SDPA). SDPA is 3.06x faster on MPS.

**Decision:** Use HuggingFace model directly for vLLM-Omni integration rather than maintaining custom ViT implementation.

---

## Investigation Timeline

### Phase 1: Initial (Incorrect) Results

```
| Stage             | vllm-jepa | vjepa2-demo | Speedup |
|-------------------|-----------|-------------|---------|
| input_decode      | 16.6ms    | 10.2ms      | 0.6x    |
| input_preprocess  | 0.27ms    | 34.8ms      | 129x    |
| jepa_encode       | 6.68ms    | 123.2ms     | 18x     |
| jepa_predict      | 1.94ms    | —           | —       |
| L_comp            | 25.8ms    | 187.6ms     | 7.3x    |
```

**Red flag:** 18x speedup on jepa_encode was implausible for similar ViT architectures.

### Phase 2: GPU Synchronization Bug

The `jwmsp_span` context manager measured wall-clock time without waiting for GPU operations to complete. On MPS/CUDA, operations are queued asynchronously.

**Before fix:**
```python
start_time = time.perf_counter_ns()
# ... GPU operations queued but not complete
end_time = time.perf_counter_ns()  # Measures queue time, not execution
```

**After fix:**
```python
def _sync_gpu():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()

_sync_gpu()  # Wait for GPU to be idle
start_time = time.perf_counter_ns()
# ... GPU operations
_sync_gpu()  # Wait for completion
end_time = time.perf_counter_ns()  # Measures actual execution
```

### Phase 3: Corrected Results

After GPU sync fix, actual timings:

```
| Stage             | vllm-jepa | HuggingFace | vjepa2-demo |
|-------------------|-----------|-------------|-------------|
| input_decode      | 16.6ms    | 16.6ms      | 10.2ms      |
| input_preprocess  | 0.27ms    | 3.3ms       | 34.8ms      |
| jepa_encode       | 1325ms    | 558ms       | 558ms*      |
| jepa_predict      | 369ms     | —**         | —           |
| output_postprocess| 0.05ms    | 0.003ms     | 0.2ms       |
| L_comp            | 1712ms    | 640ms       | 641ms       |
| RTF               | 0.31      | 0.83        | 0.83        |
```

*vjepa2-demo uses HuggingFace model internally  
**HuggingFace model_forward includes predictor

---

## Root Cause: Attention Implementation

Isolated attention mechanism benchmark:

| Implementation | Time/call | Relative |
|----------------|-----------|----------|
| `F.scaled_dot_product_attention` | 17.41ms | 1.0x |
| `nn.MultiheadAttention` | 53.25ms | 3.06x |

**Why SDPA is faster:**
- Automatically selects optimal kernel (FlashAttention, Memory-Efficient, cuDNN)
- On MPS, uses Metal Performance Shaders
- Fused QKV projection and attention in single kernel

Both Facebook's native V-JEPA2 and HuggingFace implementations use SDPA:

```python
# facebook-vjepa2/src/models/utils/modules.py:103
if attn_mask is not None or self.use_sdpa:
    with torch.backends.cuda.sdp_kernel():
        x = F.scaled_dot_product_attention(q, k, v, ...)
```

Our implementation used `nn.MultiheadAttention` which lacks these optimizations.

---

## Decision: Use HuggingFace Model

For vLLM-Omni PoC, use HuggingFace model directly:

**Rationale:**
1. Matches vjepa2-demo baseline exactly (640ms vs 641ms)
2. Pretrained weights load seamlessly via `from_pretrained()`
3. Already optimized with SDPA
4. Less custom code to maintain
5. PoC goal is platform integration, not encoder reimplementation

**Model ID:** `facebook/vjepa2-vitl-fpc16-256-ssv2`

---

## Updated Optimization Targets

Original targets assumed our implementation matched baseline. With HuggingFace as baseline:

| Stage | Current (ms) | Target (ms) | Optimization |
|-------|--------------|-------------|--------------|
| input_decode | 16.6 | ~2 | NVDEC GPU decode |
| input_preprocess | 3.3 | ~3 | Already fast |
| model_forward | 558 | ~350 | Flash Attention on CUDA |
| L_comp | 640 | <400 | Combined optimizations |

**Note:** MPS backend doesn't benefit from Flash Attention. Primary gains expected on CUDA (g6.xlarge L4 GPU).

---

## Files Modified

- `vllm_jepa/tracing/jwmsp.py` — Added `_sync_gpu()` and `sync_gpu` parameter
- `vllm_jepa/benchmark/whitebox_hf.py` — New HuggingFace-based benchmark
- `benchmark_results.json` — Raw results (pre-fix, for reference)

---

## Verification Commands

```bash
# Run HuggingFace benchmark (reference)
python -m vllm_jepa.benchmark.whitebox_hf \
    --video vjepa2-demo/benchmark/videos/ucf101-archery.mp4 \
    --warmup 5 --iterations 20

# Compare with vjepa2-demo
cd vjepa2-demo && python -m benchmark.benchmark_whitebox \
    --video benchmark/videos/ucf101-archery.mp4
```

---

## Lessons Learned

1. **Always sync GPU before timing** — Async operations make naive timing meaningless
2. **Validate against known baselines** — 25x speedup should trigger investigation
3. **Use reference implementations** — HuggingFace/Facebook implementations are production-optimized
4. **PoC != reimplementation** — Platform integration is the goal, not custom encoders
