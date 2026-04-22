# vllm_jepa/benchmark/__init__.py
"""Benchmarking tools for V-JEPA inference.

Provides tooling for measuring and comparing V-JEPA inference latency
against the vjepa2-demo baseline using JWMSP methodology.

Components:
- BICBenchmarkClient: WebSocket client for streaming BIC frames
- BenchmarkRunner: Orchestrates benchmark runs and collects metrics
- LatencyReport: Generates L_comp reports for comparison

Usage:
    from vllm_jepa.benchmark import BenchmarkRunner

    runner = BenchmarkRunner(endpoint="ws://localhost:8000/v1/omni/streams")
    results = await runner.run(video_path="test.mp4", num_requests=20)
    print(f"L_comp: {results.l_comp_mean_ms:.1f}ms (target: <120ms)")
"""
from vllm_jepa.benchmark.client import BICBenchmarkClient, StreamResult
from vllm_jepa.benchmark.runner import BenchmarkRunner, BenchmarkResults

__all__ = [
    "BICBenchmarkClient",
    "StreamResult",
    "BenchmarkRunner",
    "BenchmarkResults",
]
