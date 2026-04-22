# tests/test_tracing.py
"""Tests for JWMSP tracing instrumentation."""
import time

import pytest

from vllm_jepa.tracing import (
    JWMSP_SPANS,
    JWMSPMetrics,
    TracingConfig,
    compute_lcomp,
    init_tracing,
    jwmsp_span,
)
from vllm_jepa.tracing.jwmsp import (
    JWMSPCollector,
    SpanTiming,
    compute_rtf,
)


class TestSpanTiming:
    """Tests for SpanTiming dataclass."""

    def test_duration_ms(self):
        """Test duration calculation in milliseconds."""
        span = SpanTiming(
            name="test_span",
            start_time_ns=0,
            end_time_ns=10_000_000,  # 10ms
        )
        assert span.duration_ms == 10.0

    def test_duration_us(self):
        """Test duration calculation in microseconds."""
        span = SpanTiming(
            name="test_span",
            start_time_ns=0,
            end_time_ns=1_000_000,  # 1ms = 1000us
        )
        assert span.duration_us == 1000.0

    def test_with_attributes(self):
        """Test span with custom attributes."""
        span = SpanTiming(
            name="jepa_encode",
            start_time_ns=0,
            end_time_ns=50_000_000,
            attributes={"num_patches": 4097, "batch_size": 1},
        )
        assert span.duration_ms == 50.0
        assert span.attributes["num_patches"] == 4097


class TestJWMSPMetrics:
    """Tests for JWMSPMetrics dataclass."""

    def test_l_comp_calculation(self):
        """Test L_comp is sum of span durations."""
        metrics = JWMSPMetrics(request_id="test_001")
        metrics.spans = [
            SpanTiming("input_decode", 0, 10_000_000),      # 10ms
            SpanTiming("input_preprocess", 10_000_000, 20_000_000),  # 10ms
            SpanTiming("jepa_encode", 20_000_000, 100_000_000),  # 80ms
        ]
        assert metrics.l_comp_ms == 100.0

    def test_total_latency(self):
        """Test total latency calculation."""
        # Use non-zero start_time_ns since 0 is treated as unset
        metrics = JWMSPMetrics(
            request_id="test_002",
            start_time_ns=1,
            end_time_ns=150_000_001,  # 150ms
        )
        assert metrics.total_latency_ms == 150.0

    def test_total_latency_unset(self):
        """Test total latency when times not set."""
        metrics = JWMSPMetrics(request_id="test_003")
        assert metrics.total_latency_ms == 0.0

    def test_get_span(self):
        """Test getting span by name."""
        metrics = JWMSPMetrics(request_id="test_004")
        metrics.spans = [
            SpanTiming("jepa_encode", 0, 50_000_000),
            SpanTiming("jepa_predict", 50_000_000, 80_000_000),
        ]
        span = metrics.get_span("jepa_encode")
        assert span is not None
        assert span.duration_ms == 50.0

        assert metrics.get_span("nonexistent") is None

    def test_to_dict(self):
        """Test JSON serialization."""
        metrics = JWMSPMetrics(request_id="test_005")
        metrics.spans = [
            SpanTiming("jepa_encode", 0, 100_000_000),
        ]
        d = metrics.to_dict()
        assert d["request_id"] == "test_005"
        assert d["l_comp_ms"] == 100.0
        assert "jepa_encode" in d["spans"]


class TestJWMSPSpan:
    """Tests for jwmsp_span context manager."""

    def test_span_records_timing(self):
        """Test that span records timing to metrics."""
        metrics = JWMSPMetrics(request_id="test_span_001")

        with jwmsp_span("jepa_encode", metrics=metrics):
            time.sleep(0.01)  # 10ms

        assert len(metrics.spans) == 1
        span = metrics.spans[0]
        assert span.name == "jepa_encode"
        assert span.duration_ms >= 10.0  # At least 10ms

    def test_span_with_attributes(self):
        """Test span with custom attributes."""
        metrics = JWMSPMetrics(request_id="test_span_002")

        with jwmsp_span("jepa_encode", attributes={"batch_size": 4}, metrics=metrics):
            pass

        span = metrics.spans[0]
        assert span.attributes["batch_size"] == 4

    def test_span_without_metrics(self):
        """Test span works without metrics object."""
        # Should not raise
        with jwmsp_span("jepa_encode") as span:
            span.set_attribute("test", "value")

    def test_multiple_spans(self):
        """Test recording multiple JWMSP spans."""
        metrics = JWMSPMetrics(request_id="test_span_003")

        for span_name in ["input_decode", "input_preprocess", "jepa_encode"]:
            with jwmsp_span(span_name, metrics=metrics):
                time.sleep(0.001)

        assert len(metrics.spans) == 3
        assert [s.name for s in metrics.spans] == [
            "input_decode",
            "input_preprocess",
            "jepa_encode",
        ]


class TestJWMSPCollector:
    """Tests for JWMSPCollector."""

    def test_request_lifecycle(self):
        """Test starting and ending requests."""
        collector = JWMSPCollector()

        metrics = collector.start_request("req_001")
        assert metrics.request_id == "req_001"
        assert metrics.start_time_ns > 0

        time.sleep(0.01)
        ended = collector.end_request("req_001")
        assert ended is not None
        assert ended.end_time_ns > ended.start_time_ns

    def test_get_metrics(self):
        """Test retrieving metrics by request ID."""
        collector = JWMSPCollector()
        collector.start_request("req_002")

        metrics = collector.get_metrics("req_002")
        assert metrics is not None
        assert metrics.request_id == "req_002"

        assert collector.get_metrics("nonexistent") is None

    def test_get_all_metrics(self):
        """Test retrieving all metrics."""
        collector = JWMSPCollector()
        collector.start_request("req_a")
        collector.start_request("req_b")
        collector.start_request("req_c")

        all_metrics = collector.get_all_metrics()
        assert len(all_metrics) == 3
        assert {m.request_id for m in all_metrics} == {"req_a", "req_b", "req_c"}

    def test_compute_statistics(self):
        """Test aggregate statistics computation."""
        collector = JWMSPCollector()

        # Create 25 requests with varying L_comp
        for i in range(25):
            metrics = collector.start_request(f"req_{i:03d}")
            # Add spans with varying durations
            metrics.spans = [
                SpanTiming("jepa_encode", 0, (50 + i) * 1_000_000),  # 50-74ms
            ]
            collector.end_request(f"req_{i:03d}")

        stats = collector.compute_statistics()
        assert stats["num_requests"] == 25
        assert "mean" in stats["l_comp_ms"]
        assert "median" in stats["l_comp_ms"]
        assert "p95" in stats["l_comp_ms"]
        assert "p99" in stats["l_comp_ms"]

    def test_clear(self):
        """Test clearing collected metrics."""
        collector = JWMSPCollector()
        collector.start_request("req_001")
        collector.start_request("req_002")

        collector.clear()
        assert len(collector.get_all_metrics()) == 0


class TestComputeFunctions:
    """Tests for compute_lcomp and compute_rtf."""

    def test_compute_lcomp(self):
        """Test L_comp calculation."""
        spans = [
            SpanTiming("a", 0, 10_000_000),   # 10ms
            SpanTiming("b", 0, 20_000_000),   # 20ms
            SpanTiming("c", 0, 70_000_000),   # 70ms
        ]
        assert compute_lcomp(spans) == 100.0

    def test_compute_lcomp_empty(self):
        """Test L_comp with no spans."""
        assert compute_lcomp([]) == 0.0

    def test_compute_rtf(self):
        """Test Real-Time Factor calculation."""
        # L_algo = 1000ms (1 second of video), L_comp = 100ms
        # RTF = 1000 / 100 = 10 (10x faster than real-time)
        assert compute_rtf(1000.0, 100.0) == 10.0

    def test_compute_rtf_realtime(self):
        """Test RTF at exactly real-time."""
        # L_algo = L_comp = 100ms => RTF = 1.0
        assert compute_rtf(100.0, 100.0) == 1.0

    def test_compute_rtf_slower_than_realtime(self):
        """Test RTF slower than real-time."""
        # L_algo = 100ms, L_comp = 200ms => RTF = 0.5
        assert compute_rtf(100.0, 200.0) == 0.5

    def test_compute_rtf_zero_lcomp(self):
        """Test RTF with zero L_comp."""
        assert compute_rtf(100.0, 0.0) == float("inf")


class TestTracingConfig:
    """Tests for TracingConfig."""

    def test_default_config(self):
        """Test default configuration."""
        config = TracingConfig()
        assert config.enabled is True
        assert config.service_name == "vllm-jepa"
        assert config.sample_rate == 1.0

    def test_custom_config(self):
        """Test custom configuration."""
        config = TracingConfig(
            enabled=False,
            otlp_endpoint="http://localhost:4317",
            service_name="test-service",
        )
        assert config.enabled is False
        assert config.otlp_endpoint == "http://localhost:4317"

    def test_init_tracing_disabled(self):
        """Test initializing with tracing disabled."""
        config = TracingConfig(enabled=False)
        init_tracing(config)
        # Should not raise


class TestJWMSPSpans:
    """Tests for JWMSP span constants."""

    def test_required_spans_present(self):
        """Test all required JWMSP spans are defined."""
        required = [
            "input_receive",
            "input_decode",
            "input_preprocess",
            "jepa_encode",
            "jepa_predict",
            "jepa_pool",
            "output_postprocess",
        ]
        for span in required:
            assert span in JWMSP_SPANS, f"Missing required span: {span}"
