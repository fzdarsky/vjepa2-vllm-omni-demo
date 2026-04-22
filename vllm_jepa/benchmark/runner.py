# vllm_jepa/benchmark/runner.py
"""Benchmark runner for V-JEPA inference latency measurement.

Orchestrates benchmark runs and produces L_comp reports compatible
with vjepa2-demo's JWMSP methodology.
"""
from __future__ import annotations

import json
import logging
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vllm_jepa.benchmark.client import BICBenchmarkClient, StreamResult
from vllm_jepa.tracing.jwmsp import JWMSPCollector, JWMSPMetrics

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResults:
    """Aggregated benchmark results with L_comp statistics.

    Provides JWMSP-compatible metrics for comparison with vjepa2-demo.
    """
    num_requests: int
    stream_results: list[StreamResult] = field(default_factory=list)
    jwmsp_metrics: list[JWMSPMetrics] = field(default_factory=list)

    # Computed statistics (populated after run)
    l_comp_mean_ms: float = 0.0
    l_comp_median_ms: float = 0.0
    l_comp_p95_ms: float = 0.0
    l_comp_p99_ms: float = 0.0
    l_comp_min_ms: float = 0.0
    l_comp_max_ms: float = 0.0
    l_comp_stdev_ms: float = 0.0

    # Per-span breakdown
    span_stats: dict[str, dict[str, float]] = field(default_factory=dict)

    # Throughput
    total_frames: int = 0
    total_time_ms: float = 0.0
    fps: float = 0.0

    def compute_statistics(self) -> None:
        """Compute aggregate statistics from results."""
        if not self.stream_results:
            return

        # Compute L_comp from stream results
        l_comps = [r.total_time_ms for r in self.stream_results]

        if l_comps:
            self.l_comp_mean_ms = statistics.mean(l_comps)
            self.l_comp_median_ms = statistics.median(l_comps)
            self.l_comp_min_ms = min(l_comps)
            self.l_comp_max_ms = max(l_comps)

            if len(l_comps) > 1:
                self.l_comp_stdev_ms = statistics.stdev(l_comps)

            # Percentiles
            if len(l_comps) >= 20:
                sorted_lcomps = sorted(l_comps)
                p95_idx = int(len(sorted_lcomps) * 0.95)
                p99_idx = int(len(sorted_lcomps) * 0.99)
                self.l_comp_p95_ms = sorted_lcomps[p95_idx]
                self.l_comp_p99_ms = sorted_lcomps[p99_idx]

        # Throughput
        self.total_frames = sum(r.num_frames_sent for r in self.stream_results)
        self.total_time_ms = sum(r.total_time_ms for r in self.stream_results)
        if self.total_time_ms > 0:
            self.fps = self.total_frames / (self.total_time_ms / 1000)

        # Per-span statistics from JWMSP metrics
        if self.jwmsp_metrics:
            self._compute_span_stats()

    def _compute_span_stats(self) -> None:
        """Compute per-span statistics from JWMSP metrics."""
        from vllm_jepa.tracing.jwmsp import JWMSP_SPANS

        for span_name in JWMSP_SPANS:
            durations = []
            for m in self.jwmsp_metrics:
                span = m.get_span(span_name)
                if span:
                    durations.append(span.duration_ms)

            if durations:
                self.span_stats[span_name] = {
                    "mean": statistics.mean(durations),
                    "median": statistics.median(durations),
                    "min": min(durations),
                    "max": max(durations),
                }

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "num_requests": self.num_requests,
            "l_comp_ms": {
                "mean": self.l_comp_mean_ms,
                "median": self.l_comp_median_ms,
                "p95": self.l_comp_p95_ms,
                "p99": self.l_comp_p99_ms,
                "min": self.l_comp_min_ms,
                "max": self.l_comp_max_ms,
                "stdev": self.l_comp_stdev_ms,
            },
            "throughput": {
                "total_frames": self.total_frames,
                "total_time_ms": self.total_time_ms,
                "fps": self.fps,
            },
            "span_stats": self.span_stats,
        }

    def to_report(self, baseline_ms: float = 188.0) -> str:
        """Generate human-readable L_comp report.

        Args:
            baseline_ms: Baseline L_comp for comparison (default: vjepa2-demo g6.xlarge).

        Returns:
            Formatted report string.
        """
        target_ms = 120.0
        improvement = ((baseline_ms - self.l_comp_mean_ms) / baseline_ms) * 100

        lines = [
            "=" * 60,
            "V-JEPA Benchmark Results (JWMSP)",
            "=" * 60,
            "",
            f"Requests:        {self.num_requests}",
            f"Total Frames:    {self.total_frames}",
            f"Throughput:      {self.fps:.1f} fps",
            "",
            "L_comp (Computational Latency):",
            f"  Mean:          {self.l_comp_mean_ms:.1f} ms",
            f"  Median:        {self.l_comp_median_ms:.1f} ms",
            f"  P95:           {self.l_comp_p95_ms:.1f} ms",
            f"  P99:           {self.l_comp_p99_ms:.1f} ms",
            f"  Min:           {self.l_comp_min_ms:.1f} ms",
            f"  Max:           {self.l_comp_max_ms:.1f} ms",
            f"  Stdev:         {self.l_comp_stdev_ms:.1f} ms",
            "",
            f"Target:          <{target_ms:.0f} ms",
            f"Baseline:        {baseline_ms:.0f} ms (vjepa2-demo g6.xlarge)",
            f"Improvement:     {improvement:+.1f}%",
            "",
        ]

        # Target check
        if self.l_comp_mean_ms < target_ms:
            lines.append(f"Status:          PASS (mean < {target_ms:.0f}ms)")
        else:
            lines.append(f"Status:          FAIL (mean >= {target_ms:.0f}ms)")

        # Per-span breakdown if available
        if self.span_stats:
            lines.extend(["", "Per-Span Breakdown:"])
            for span_name, stats in self.span_stats.items():
                lines.append(f"  {span_name:20} {stats['mean']:>6.1f} ms (median: {stats['median']:.1f})")

        lines.append("=" * 60)
        return "\n".join(lines)


class BenchmarkRunner:
    """Orchestrates V-JEPA benchmark runs.

    Connects to /v1/omni/streams endpoint, streams video, and
    collects JWMSP metrics for L_comp measurement.

    Usage:
        runner = BenchmarkRunner(endpoint="ws://localhost:8000/v1/omni/streams")
        results = await runner.run(video_path="test.mp4", num_requests=20)
        print(results.to_report())
    """

    def __init__(
        self,
        endpoint: str = "ws://localhost:8000/v1/omni/streams",
        sensor_id: str = "benchmark_cam",
    ):
        """Initialize benchmark runner.

        Args:
            endpoint: WebSocket endpoint URL.
            sensor_id: Sensor identifier for BIC frames.
        """
        self.endpoint = endpoint
        self.sensor_id = sensor_id
        self.collector = JWMSPCollector()

    async def run(
        self,
        video_path: str | Path | None = None,
        num_requests: int = 20,
        num_frames: int = 16,
        frame_size: tuple[int, int, int] = (3, 256, 256),
        warmup_requests: int = 3,
    ) -> BenchmarkResults:
        """Run benchmark and collect metrics.

        Args:
            video_path: Path to video file (None for synthetic).
            num_requests: Number of inference requests.
            num_frames: Frames per request (synthetic only).
            frame_size: Frame dimensions (synthetic only).
            warmup_requests: Warmup iterations (not counted).

        Returns:
            BenchmarkResults with L_comp statistics.
        """
        results = BenchmarkResults(num_requests=num_requests)

        # Warmup
        logger.info(f"Warming up ({warmup_requests} requests)...")
        for _ in range(warmup_requests):
            async with BICBenchmarkClient(self.endpoint, self.sensor_id) as client:
                if video_path:
                    await client.stream_video(video_path)
                else:
                    await client.stream_synthetic(num_frames, frame_size)

        # Benchmark runs
        logger.info(f"Running benchmark ({num_requests} requests)...")
        for i in range(num_requests):
            request_id = f"bench_{i:04d}"

            # Start JWMSP metrics collection
            metrics = self.collector.start_request(request_id)

            async with BICBenchmarkClient(self.endpoint, self.sensor_id) as client:
                if video_path:
                    stream_result = await client.stream_video(video_path)
                else:
                    stream_result = await client.stream_synthetic(num_frames, frame_size)

            # End metrics collection
            self.collector.end_request(request_id)

            results.stream_results.append(stream_result)
            results.jwmsp_metrics.append(metrics)

            if (i + 1) % 5 == 0:
                logger.info(f"  Completed {i + 1}/{num_requests} requests")

        # Compute statistics
        results.compute_statistics()
        logger.info(f"Benchmark complete. L_comp mean: {results.l_comp_mean_ms:.1f}ms")

        return results

    async def run_comparison(
        self,
        video_paths: list[Path],
        num_requests_per_video: int = 10,
    ) -> dict[str, BenchmarkResults]:
        """Run benchmarks on multiple videos for comparison.

        Args:
            video_paths: List of video files to benchmark.
            num_requests_per_video: Requests per video.

        Returns:
            Dict mapping video path to results.
        """
        comparison = {}

        for video_path in video_paths:
            logger.info(f"Benchmarking: {video_path}")
            results = await self.run(
                video_path=video_path,
                num_requests=num_requests_per_video,
            )
            comparison[str(video_path)] = results

        return comparison

    def save_results(
        self,
        results: BenchmarkResults,
        output_path: str | Path,
    ) -> None:
        """Save benchmark results to JSON file.

        Args:
            results: Benchmark results to save.
            output_path: Output file path.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(results.to_dict(), f, indent=2)

        logger.info(f"Results saved to: {output_path}")
