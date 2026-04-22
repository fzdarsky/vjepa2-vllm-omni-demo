# tests/test_benchmark.py
"""Tests for V-JEPA benchmark tooling."""
import json

import pytest

from vllm_jepa.benchmark import BenchmarkResults, StreamResult
from vllm_jepa.benchmark.client import BICBenchmarkClient
from vllm_jepa.tracing.jwmsp import JWMSPMetrics, SpanTiming


class TestStreamResult:
    """Tests for StreamResult dataclass."""

    def test_total_time_ms(self):
        """Test total time calculation."""
        result = StreamResult(
            session_id="test_001",
            num_frames_sent=16,
            num_predictions=1,
            start_time_ns=0,
            end_time_ns=100_000_000,  # 100ms
        )
        assert result.total_time_ms == 100.0

    def test_fps_calculation(self):
        """Test FPS calculation."""
        result = StreamResult(
            session_id="test_002",
            num_frames_sent=30,
            num_predictions=1,
            start_time_ns=0,
            end_time_ns=1_000_000_000,  # 1000ms = 1 second
        )
        assert result.fps == 30.0

    def test_fps_zero_time(self):
        """Test FPS with zero time."""
        result = StreamResult(
            session_id="test_003",
            num_frames_sent=16,
            num_predictions=0,
            start_time_ns=0,
            end_time_ns=0,
        )
        assert result.fps == 0.0


class TestBenchmarkResults:
    """Tests for BenchmarkResults dataclass."""

    def test_compute_statistics(self):
        """Test aggregate statistics computation."""
        results = BenchmarkResults(num_requests=5)

        # Add stream results with varying times
        for i in range(5):
            results.stream_results.append(
                StreamResult(
                    session_id=f"test_{i:03d}",
                    num_frames_sent=16,
                    num_predictions=1,
                    start_time_ns=0,
                    end_time_ns=(90 + i * 5) * 1_000_000,  # 90-110ms
                )
            )

        results.compute_statistics()

        assert results.l_comp_mean_ms == 100.0  # (90+95+100+105+110)/5
        assert results.l_comp_median_ms == 120.0
        assert results.l_comp_min_ms == 100.0
        assert results.l_comp_max_ms == 140.0
        assert results.total_frames == 80  # 5 * 16

    def test_compute_statistics_with_percentiles(self):
        """Test percentile computation with enough data."""
        results = BenchmarkResults(num_requests=25)

        for i in range(25):
            results.stream_results.append(
                StreamResult(
                    session_id=f"test_{i:03d}",
                    num_frames_sent=16,
                    num_predictions=1,
                    start_time_ns=0,
                    end_time_ns=(100 + i) * 1_000_000,
                )
            )

        results.compute_statistics()

        assert results.l_comp_p95_ms > 0
        assert results.l_comp_p99_ms > 0

    def test_to_dict(self):
        """Test JSON serialization."""
        results = BenchmarkResults(num_requests=1)
        results.stream_results.append(
            StreamResult(
                session_id="test_001",
                num_frames_sent=16,
                num_predictions=1,
                start_time_ns=0,
                end_time_ns=100_000_000,
            )
        )
        results.compute_statistics()

        d = results.to_dict()
        assert d["num_requests"] == 1
        assert "l_comp_ms" in d
        assert "throughput" in d
        assert d["l_comp_ms"]["mean"] == 100.0

    def test_to_report(self):
        """Test report generation."""
        results = BenchmarkResults(num_requests=10)

        for i in range(10):
            results.stream_results.append(
                StreamResult(
                    session_id=f"test_{i:03d}",
                    num_frames_sent=16,
                    num_predictions=1,
                    start_time_ns=0,
                    end_time_ns=100_000_000,  # 100ms
                )
            )

        results.compute_statistics()
        report = results.to_report(baseline_ms=188.0)

        assert "V-JEPA Benchmark Results" in report
        assert "L_comp" in report
        assert "100.0 ms" in report
        assert "Target:" in report
        assert "PASS" in report  # 100ms < 120ms target

    def test_to_report_fail(self):
        """Test report shows FAIL when above target."""
        results = BenchmarkResults(num_requests=1)
        results.stream_results.append(
            StreamResult(
                session_id="test_001",
                num_frames_sent=16,
                num_predictions=1,
                start_time_ns=0,
                end_time_ns=150_000_000,  # 150ms > 120ms target
            )
        )

        results.compute_statistics()
        report = results.to_report()

        assert "FAIL" in report

    def test_span_stats_computation(self):
        """Test per-span statistics from JWMSP metrics."""
        results = BenchmarkResults(num_requests=2)

        # Add JWMSP metrics with spans
        for i in range(2):
            metrics = JWMSPMetrics(request_id=f"test_{i}")
            metrics.spans = [
                SpanTiming("jepa_encode", 0, (50 + i * 10) * 1_000_000),
                SpanTiming("jepa_predict", 0, (20 + i * 5) * 1_000_000),
            ]
            results.jwmsp_metrics.append(metrics)
            results.stream_results.append(
                StreamResult(
                    session_id=f"test_{i}",
                    num_frames_sent=16,
                    num_predictions=1,
                    start_time_ns=0,
                    end_time_ns=100_000_000,
                )
            )

        results.compute_statistics()

        assert "jepa_encode" in results.span_stats
        assert "jepa_predict" in results.span_stats
        assert results.span_stats["jepa_encode"]["mean"] == 55.0  # (50+60)/2


class TestBICBenchmarkClient:
    """Tests for BICBenchmarkClient."""

    def test_encode_bic_frame(self):
        """Test BIC frame encoding."""
        client = BICBenchmarkClient("ws://localhost:8000/v1/omni/streams")
        client._session_id = "test_session_123"

        payload = b"\x00" * 100  # 100 bytes
        frame = client._encode_bic_frame(
            seq=42,
            timestamp_us=1000000,
            payload=payload,
        )

        # Parse header length
        import struct
        header_len = struct.unpack("<I", frame[:4])[0]

        # Parse header
        header_json = frame[4:4 + header_len].decode("utf-8")
        header = json.loads(header_json)

        assert header["session_id"] == "test_session_123"
        assert header["seq"] == 42
        assert header["timestamp_us"] == 1000000
        assert header["type"] == "video"
        assert header["modality"] == "vision"

        # Check payload is appended
        assert frame[4 + header_len:] == payload

    def test_client_requires_context_manager(self):
        """Test client raises error if not using context manager."""
        client = BICBenchmarkClient("ws://localhost:8000/v1/omni/streams")

        with pytest.raises(RuntimeError, match="Not connected"):
            import asyncio
            asyncio.get_event_loop().run_until_complete(
                client.stream_synthetic(num_frames=1)
            )

    def test_stream_result_with_predictions(self):
        """Test StreamResult stores predictions."""
        result = StreamResult(
            session_id="test_001",
            num_frames_sent=16,
            num_predictions=2,
            start_time_ns=0,
            end_time_ns=100_000_000,
            predictions=[
                {"event": "prediction", "label": "walking"},
                {"event": "prediction", "label": "running"},
            ],
        )
        assert len(result.predictions) == 2
        assert result.predictions[0]["label"] == "walking"

    def test_stream_result_with_errors(self):
        """Test StreamResult stores errors."""
        result = StreamResult(
            session_id="test_001",
            num_frames_sent=16,
            num_predictions=0,
            start_time_ns=0,
            end_time_ns=100_000_000,
            errors=["Decode failed", "Timeout"],
        )
        assert len(result.errors) == 2


class TestBenchmarkIntegration:
    """Integration tests for benchmark components."""

    def test_full_results_workflow(self):
        """Test complete workflow from results to report."""
        # Simulate benchmark run
        results = BenchmarkResults(num_requests=20)

        for i in range(20):
            # Add stream result
            results.stream_results.append(
                StreamResult(
                    session_id=f"bench_{i:04d}",
                    num_frames_sent=16,
                    num_predictions=1,
                    start_time_ns=0,
                    end_time_ns=(100 + i % 20) * 1_000_000,
                )
            )

            # Add JWMSP metrics
            metrics = JWMSPMetrics(request_id=f"bench_{i:04d}")
            metrics.spans = [
                SpanTiming("input_decode", 0, 5_000_000),
                SpanTiming("input_preprocess", 0, 10_000_000),
                SpanTiming("jepa_encode", 0, 70_000_000),
                SpanTiming("jepa_predict", 0, 10_000_000),
                SpanTiming("jepa_pool", 0, 5_000_000),
            ]
            results.jwmsp_metrics.append(metrics)

        # Compute statistics
        results.compute_statistics()

        # Verify statistics
        assert results.l_comp_mean_ms > 0
        assert results.l_comp_median_ms > 0
        assert results.total_frames == 320  # 20 * 16
        assert results.fps > 0

        # Verify span stats
        assert len(results.span_stats) > 0
        assert "jepa_encode" in results.span_stats

        # Generate report
        report = results.to_report(baseline_ms=188.0)
        assert "PASS" in report  # All results < 120ms

        # Serialize to JSON
        d = results.to_dict()
        json_str = json.dumps(d)
        assert len(json_str) > 0

    def test_target_latency_check(self):
        """Test that 120ms target is correctly evaluated."""
        # Create results at exactly 120ms
        results = BenchmarkResults(num_requests=1)
        results.stream_results.append(
            StreamResult(
                session_id="test",
                num_frames_sent=16,
                num_predictions=1,
                start_time_ns=0,
                end_time_ns=120_000_000,  # Exactly 120ms
            )
        )
        results.compute_statistics()

        report = results.to_report()
        # At exactly 120ms, should FAIL (target is <120ms)
        assert "FAIL" in report

        # At 119ms, should PASS
        results2 = BenchmarkResults(num_requests=1)
        results2.stream_results.append(
            StreamResult(
                session_id="test",
                num_frames_sent=16,
                num_predictions=1,
                start_time_ns=0,
                end_time_ns=119_000_000,
            )
        )
        results2.compute_statistics()
        report2 = results2.to_report()
        assert "PASS" in report2
