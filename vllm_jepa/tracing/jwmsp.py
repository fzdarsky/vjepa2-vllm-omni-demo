# vllm_jepa/tracing/jwmsp.py
"""JWMSP span instrumentation for V-JEPA benchmarking.

JWMSP (JEPA World Model Streaming Performance) defines a standard set of
spans for measuring video inference latency. This module provides decorators
and utilities for instrumenting V-JEPA inference with OpenTelemetry.

The spans match vjepa2-demo's methodology for apples-to-apples comparison.
"""
from __future__ import annotations

import functools
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Generator

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# JWMSP span names (must match vjepa2-demo for comparison)
JWMSP_SPANS = [
    "input_receive",
    "input_decode",
    "input_preprocess",
    "jepa_encode",
    "jepa_predict",
    "jepa_pool",
    "output_postprocess",
]

# Global tracer instance (lazy-initialized)
_tracer = None
_tracing_enabled = False


@dataclass
class TracingConfig:
    """Configuration for JWMSP tracing."""
    enabled: bool = True
    otlp_endpoint: str | None = None
    service_name: str = "vllm-jepa"
    service_version: str = "0.1.0"
    export_to_console: bool = False

    # Sampling
    sample_rate: float = 1.0  # 1.0 = trace everything

    # Span attributes
    include_tensor_shapes: bool = True
    include_timing_details: bool = True


@dataclass
class SpanTiming:
    """Timing data for a single span."""
    name: str
    start_time_ns: int
    end_time_ns: int
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        """Duration in milliseconds."""
        return (self.end_time_ns - self.start_time_ns) / 1_000_000

    @property
    def duration_us(self) -> float:
        """Duration in microseconds."""
        return (self.end_time_ns - self.start_time_ns) / 1_000


@dataclass
class JWMSPMetrics:
    """Collected JWMSP metrics for a single inference request."""
    request_id: str
    spans: list[SpanTiming] = field(default_factory=list)
    start_time_ns: int = 0
    end_time_ns: int = 0

    @property
    def l_comp_ms(self) -> float:
        """Total computational latency (L_comp) in milliseconds.

        L_comp = sum of all span durations
        """
        return sum(span.duration_ms for span in self.spans)

    @property
    def total_latency_ms(self) -> float:
        """Total end-to-end latency in milliseconds."""
        if self.end_time_ns == 0 or self.start_time_ns == 0:
            return 0.0
        return (self.end_time_ns - self.start_time_ns) / 1_000_000

    def get_span(self, name: str) -> SpanTiming | None:
        """Get a specific span by name."""
        for span in self.spans:
            if span.name == name:
                return span
        return None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "request_id": self.request_id,
            "l_comp_ms": self.l_comp_ms,
            "total_latency_ms": self.total_latency_ms,
            "spans": {
                span.name: {
                    "duration_ms": span.duration_ms,
                    "attributes": span.attributes,
                }
                for span in self.spans
            },
        }


def compute_lcomp(spans: list[SpanTiming]) -> float:
    """Compute L_comp from a list of span timings.

    Args:
        spans: List of SpanTiming objects.

    Returns:
        L_comp in milliseconds.
    """
    return sum(span.duration_ms for span in spans)


def compute_rtf(l_algo_ms: float, l_comp_ms: float) -> float:
    """Compute Real-Time Factor.

    RTF = L_algo / L_comp

    Args:
        l_algo_ms: Algorithmic time (video duration).
        l_comp_ms: Computational latency.

    Returns:
        RTF (>= 1.0 means real-time capable).
    """
    if l_comp_ms == 0:
        return float("inf")
    return l_algo_ms / l_comp_ms


def init_tracing(config: TracingConfig | None = None) -> None:
    """Initialize OpenTelemetry tracing.

    Args:
        config: Tracing configuration. If None, uses defaults.
    """
    global _tracer, _tracing_enabled

    config = config or TracingConfig()
    _tracing_enabled = config.enabled

    if not config.enabled:
        logger.info("JWMSP tracing disabled")
        return

    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.resources import Resource

        resource = Resource.create({
            "service.name": config.service_name,
            "service.version": config.service_version,
        })

        provider = TracerProvider(resource=resource)

        # Configure exporters
        if config.otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            exporter = OTLPSpanExporter(endpoint=config.otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info(f"OTLP exporter configured: {config.otlp_endpoint}")

        if config.export_to_console:
            from opentelemetry.sdk.trace.export import (
                ConsoleSpanExporter,
                SimpleSpanProcessor,
            )

            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
            logger.info("Console exporter configured")

        trace.set_tracer_provider(provider)
        _tracer = trace.get_tracer(config.service_name, config.service_version)

        logger.info("JWMSP tracing initialized")

    except ImportError as e:
        logger.warning(f"OpenTelemetry not available, tracing disabled: {e}")
        _tracing_enabled = False


def get_tracer():
    """Get the JWMSP tracer instance.

    Returns:
        OpenTelemetry tracer or None if tracing disabled.
    """
    return _tracer


class _NoOpSpan:
    """No-op span for when tracing is disabled."""

    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def add_event(self, name: str, attributes: dict | None = None) -> None:
        pass

    def record_exception(self, exception: Exception) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def _sync_gpu() -> None:
    """Synchronize GPU for accurate timing."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.synchronize()
    except ImportError:
        pass


@contextmanager
def jwmsp_span(
    name: str,
    attributes: dict[str, Any] | None = None,
    metrics: JWMSPMetrics | None = None,
    sync_gpu: bool = True,
) -> Generator[Any, None, None]:
    """Context manager for JWMSP-instrumented spans.

    Args:
        name: Span name (should be one of JWMSP_SPANS).
        attributes: Optional span attributes.
        metrics: Optional JWMSPMetrics to record timing.
        sync_gpu: If True, synchronize GPU before recording end time.
                  Required for accurate timing of GPU operations.

    Yields:
        Span object (OpenTelemetry span or no-op).

    Example:
        with jwmsp_span("jepa_encode", metrics=metrics) as span:
            latents = encoder(tubelets)
            span.set_attribute("num_patches", latents.shape[1])
    """
    # Sync GPU before starting to ensure clean state
    if sync_gpu:
        _sync_gpu()

    start_time = time.perf_counter_ns()

    if _tracing_enabled and _tracer is not None:
        with _tracer.start_as_current_span(name) as span:
            if attributes:
                for key, value in attributes.items():
                    span.set_attribute(key, value)
            try:
                yield span
            finally:
                # Sync GPU before recording end time
                if sync_gpu:
                    _sync_gpu()
                end_time = time.perf_counter_ns()
                if metrics is not None:
                    metrics.spans.append(SpanTiming(
                        name=name,
                        start_time_ns=start_time,
                        end_time_ns=end_time,
                        attributes=attributes or {},
                    ))
    else:
        # No-op span when tracing disabled
        span = _NoOpSpan()
        try:
            yield span
        finally:
            # Sync GPU before recording end time
            if sync_gpu:
                _sync_gpu()
            end_time = time.perf_counter_ns()
            if metrics is not None:
                metrics.spans.append(SpanTiming(
                    name=name,
                    start_time_ns=start_time,
                    end_time_ns=end_time,
                    attributes=attributes or {},
                ))


def instrument(span_name: str):
    """Decorator for instrumenting functions with JWMSP spans.

    Args:
        span_name: Name of the span to create.

    Example:
        @instrument("jepa_encode")
        def encode(self, tubelets):
            return self.vit(tubelets)
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with jwmsp_span(span_name):
                return func(*args, **kwargs)
        return wrapper
    return decorator


class JWMSPCollector:
    """Collects JWMSP metrics for multiple requests.

    Useful for benchmarking runs where you want to aggregate
    metrics across many inference requests.
    """

    def __init__(self):
        self._requests: dict[str, JWMSPMetrics] = {}

    def start_request(self, request_id: str) -> JWMSPMetrics:
        """Start tracking a new request."""
        metrics = JWMSPMetrics(
            request_id=request_id,
            start_time_ns=time.perf_counter_ns(),
        )
        self._requests[request_id] = metrics
        return metrics

    def end_request(self, request_id: str) -> JWMSPMetrics | None:
        """Mark a request as complete."""
        if request_id in self._requests:
            metrics = self._requests[request_id]
            metrics.end_time_ns = time.perf_counter_ns()
            return metrics
        return None

    def get_metrics(self, request_id: str) -> JWMSPMetrics | None:
        """Get metrics for a specific request."""
        return self._requests.get(request_id)

    def get_all_metrics(self) -> list[JWMSPMetrics]:
        """Get all collected metrics."""
        return list(self._requests.values())

    def compute_statistics(self) -> dict[str, Any]:
        """Compute aggregate statistics across all requests.

        Returns:
            Dictionary with mean, median, p95, p99 for L_comp and per-span.
        """
        import statistics

        all_metrics = self.get_all_metrics()
        if not all_metrics:
            return {}

        l_comps = [m.l_comp_ms for m in all_metrics]

        stats = {
            "num_requests": len(all_metrics),
            "l_comp_ms": {
                "mean": statistics.mean(l_comps),
                "median": statistics.median(l_comps),
                "stdev": statistics.stdev(l_comps) if len(l_comps) > 1 else 0,
                "min": min(l_comps),
                "max": max(l_comps),
            },
            "spans": {},
        }

        # Per-span statistics
        for span_name in JWMSP_SPANS:
            span_durations = []
            for m in all_metrics:
                span = m.get_span(span_name)
                if span:
                    span_durations.append(span.duration_ms)

            if span_durations:
                stats["spans"][span_name] = {
                    "mean": statistics.mean(span_durations),
                    "median": statistics.median(span_durations),
                    "min": min(span_durations),
                    "max": max(span_durations),
                }

        # Compute percentiles if enough data
        if len(l_comps) >= 20:
            sorted_lcomps = sorted(l_comps)
            p95_idx = int(len(sorted_lcomps) * 0.95)
            p99_idx = int(len(sorted_lcomps) * 0.99)
            stats["l_comp_ms"]["p95"] = sorted_lcomps[p95_idx]
            stats["l_comp_ms"]["p99"] = sorted_lcomps[p99_idx]

        return stats

    def clear(self) -> None:
        """Clear all collected metrics."""
        self._requests.clear()
