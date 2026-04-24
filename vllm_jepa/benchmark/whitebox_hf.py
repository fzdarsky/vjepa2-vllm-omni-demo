#!/usr/bin/env python3
"""
Whitebox Benchmark using HuggingFace V-JEPA2 Model

This benchmark uses the exact same HuggingFace model as vjepa2-demo
to provide an apples-to-apples comparison with our vllm-jepa implementation.

Usage:
    python -m vllm_jepa.benchmark.whitebox_hf --video samples/sample.mp4
    python -m vllm_jepa.benchmark.whitebox_hf --video samples/sample.mp4 --device mps
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class StageStats:
    """Statistics for a single pipeline stage."""
    name: str
    samples: list[float] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.samples)

    @property
    def mean_ms(self) -> float:
        return statistics.mean(self.samples) if self.samples else 0.0

    @property
    def std_ms(self) -> float:
        return statistics.stdev(self.samples) if len(self.samples) > 1 else 0.0

    def percentile_ms(self, p: float) -> float:
        if not self.samples:
            return 0.0
        sorted_samples = sorted(self.samples)
        idx = int(len(sorted_samples) * p / 100)
        idx = min(idx, len(sorted_samples) - 1)
        return sorted_samples[idx]


def decode_video(video_path: str, num_frames: int, target_size: tuple[int, int]) -> np.ndarray:
    """Decode video file to numpy frames using PyAV."""
    import av

    container = av.open(video_path)

    frames = []
    for frame in container.decode(video=0):
        if len(frames) >= num_frames:
            break
        img = frame.to_ndarray(format="rgb24")
        from PIL import Image
        img = Image.fromarray(img).resize(target_size, Image.BILINEAR)
        frames.append(np.array(img))

    container.close()

    while len(frames) < num_frames:
        frames.append(frames[-1] if frames else np.zeros((*target_size, 3), dtype=np.uint8))

    return np.stack(frames[:num_frames])


def select_device(device: str | None = None) -> str:
    """Auto-detect best available device."""
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync_device(device: str) -> None:
    """Synchronize device for accurate timing."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


class HuggingFaceBenchmark:
    """Benchmark harness using HuggingFace V-JEPA2 model."""

    def __init__(
        self,
        model_id: str = "facebook/vjepa2-vitl-fpc16-256-ssv2",
        device: str | None = None,
        num_frames: int = 16,
        image_size: tuple[int, int] = (256, 256),
    ):
        self.device = select_device(device)
        self.num_frames = num_frames
        self.image_size = image_size
        self.model_id = model_id

        print(f"Initializing HuggingFace V-JEPA2 benchmark...")
        print(f"  Model: {model_id}")
        print(f"  Device: {self.device}")
        print(f"  Frames: {num_frames}")
        print(f"  Image size: {image_size}")

        from transformers import AutoModelForVideoClassification, AutoVideoProcessor

        print("Loading model and processor...")
        self.processor = AutoVideoProcessor.from_pretrained(model_id)
        self.model = AutoModelForVideoClassification.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.train(False)

        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"  Parameters: {total_params/1e6:.2f}M")
        print("Model initialized.")

    def run_single(self, video_path: str) -> dict[str, float]:
        """Run a single inference pass with timing."""
        timings = {}

        # Input decode
        sync_device(self.device)
        t0 = time.perf_counter()
        frames = decode_video(video_path, self.num_frames, self.image_size)
        sync_device(self.device)
        timings["input_decode"] = (time.perf_counter() - t0) * 1000

        # Input preprocess (HuggingFace processor)
        sync_device(self.device)
        t0 = time.perf_counter()
        inputs = self.processor(list(frames), return_tensors="pt")
        key = "pixel_values_videos" if "pixel_values_videos" in inputs else "pixel_values"
        pixel_values = inputs[key].to(self.device)
        sync_device(self.device)
        timings["input_preprocess"] = (time.perf_counter() - t0) * 1000

        # Full model forward (encoder + predictor + pooler + classifier)
        sync_device(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model(pixel_values)
        sync_device(self.device)
        timings["model_forward"] = (time.perf_counter() - t0) * 1000

        # Output postprocess
        sync_device(self.device)
        t0 = time.perf_counter()
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        top_scores, top_indices = torch.topk(probs, k=3)
        sync_device(self.device)
        timings["output_postprocess"] = (time.perf_counter() - t0) * 1000

        return timings

    def run(
        self,
        video_path: str,
        warmup: int = 5,
        iterations: int = 20,
    ) -> dict[str, Any]:
        """Run complete benchmark with warmup and timed iterations."""
        stages = {
            "input_decode": StageStats("input_decode"),
            "input_preprocess": StageStats("input_preprocess"),
            "model_forward": StageStats("model_forward"),
            "output_postprocess": StageStats("output_postprocess"),
        }

        total_runs = warmup + iterations

        print(f"\nRunning {warmup} warmup + {iterations} timed iterations...")

        for i in range(total_runs):
            is_warmup = i < warmup
            prefix = "warmup" if is_warmup else "iter"
            iter_num = i if is_warmup else i - warmup

            timings = self.run_single(video_path)

            if not is_warmup:
                for name, duration_ms in timings.items():
                    stages[name].samples.append(duration_ms)

            l_comp = sum(timings.values())
            l_algo = (self.num_frames / 30.0) * 1000
            rtf = l_algo / l_comp if l_comp > 0 else 0
            print(
                f"  [{prefix} {iter_num:2d}] "
                f"L_comp={l_comp:7.1f}ms "
                f"RTF={rtf:5.2f}"
            )

        # Compute summary
        l_comp_ms = sum(s.mean_ms for s in stages.values())
        l_algo_ms = (self.num_frames / 30.0) * 1000

        return {
            "config": {
                "model_id": self.model_id,
                "device": self.device,
                "video_path": video_path,
                "num_frames": self.num_frames,
                "image_size": list(self.image_size),
                "warmup_iterations": warmup,
                "iterations": iterations,
            },
            "summary": {
                "l_comp_ms": round(l_comp_ms, 3),
                "l_algo_ms": round(l_algo_ms, 3),
                "rtf": round(l_algo_ms / l_comp_ms, 3) if l_comp_ms > 0 else 0,
            },
            "stages": {
                name: {
                    "mean_ms": round(s.mean_ms, 3),
                    "std_ms": round(s.std_ms, 3),
                    "p50_ms": round(s.percentile_ms(50), 3),
                    "p95_ms": round(s.percentile_ms(95), 3),
                }
                for name, s in stages.items()
            },
            "metadata": {
                "torch_version": torch.__version__,
                "params_m": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 2),
            },
        }


def print_results(result: dict[str, Any]) -> None:
    """Print formatted benchmark results."""
    print("\n" + "=" * 75)
    print("BENCHMARK RESULTS (HuggingFace V-JEPA2)")
    print("=" * 75)

    print(f"\nConfig:")
    print(f"  Model:      {result['config']['model_id']}")
    print(f"  Device:     {result['config']['device']}")
    print(f"  Video:      {result['config']['video_path']}")
    print(f"  Frames:     {result['config']['num_frames']}")
    print(f"  Image size: {result['config']['image_size']}")
    print(f"  Params:     {result['metadata']['params_m']}M")

    print(f"\nLatency Breakdown (ms):")
    print(f"  {'Stage':<20} {'Mean':>8} {'Std':>8} {'P50':>8} {'P95':>8}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    for name, stats in result['stages'].items():
        print(
            f"  {name:<20} "
            f"{stats['mean_ms']:>8.2f} "
            f"{stats['std_ms']:>8.2f} "
            f"{stats['p50_ms']:>8.2f} "
            f"{stats['p95_ms']:>8.2f}"
        )

    print(f"  {'-'*20} {'-'*8}")
    print(f"  {'L_comp (total)':<20} {result['summary']['l_comp_ms']:>8.2f}")

    print(f"\nMetrics:")
    print(f"  L_comp:      {result['summary']['l_comp_ms']:>8.2f} ms")
    print(f"  L_algo:      {result['summary']['l_algo_ms']:>8.2f} ms")
    print(f"  RTF:         {result['summary']['rtf']:>8.2f}")

    print(f"\nComparison:")
    baseline_ms = 641.0  # vjepa2-demo m4-pro/mps baseline
    print(f"  vjepa2-demo baseline (m4-pro/mps): {baseline_ms}ms")
    if result['summary']['l_comp_ms'] < baseline_ms:
        speedup = baseline_ms / result['summary']['l_comp_ms']
        print(f"  This benchmark: {result['summary']['l_comp_ms']:.1f}ms ({speedup:.1f}x faster)")
    else:
        print(f"  This benchmark: {result['summary']['l_comp_ms']:.1f}ms")


def main():
    parser = argparse.ArgumentParser(
        description="Whitebox benchmark using HuggingFace V-JEPA2 model",
    )
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--model", default="facebook/vjepa2-vitl-fpc16-256-ssv2", help="HuggingFace model ID")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], help="Device")
    parser.add_argument("--num-frames", type=int, default=16, help="Frames per clip")
    parser.add_argument("--image-size", type=int, default=256, help="Image size")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    parser.add_argument("--iterations", type=int, default=20, help="Timed iterations")
    parser.add_argument("--output", "-o", help="Save results to JSON file")

    args = parser.parse_args()

    if not Path(args.video).exists():
        print(f"Error: Video file not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    benchmark = HuggingFaceBenchmark(
        model_id=args.model,
        device=args.device,
        num_frames=args.num_frames,
        image_size=(args.image_size, args.image_size),
    )

    result = benchmark.run(
        video_path=args.video,
        warmup=args.warmup,
        iterations=args.iterations,
    )

    print_results(result)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
