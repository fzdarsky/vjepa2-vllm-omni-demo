# tests/test_jwmsp_integration.py
"""Integration tests for JWMSP tracing across the V-JEPA pipeline.

Tests end-to-end tracing from GStreamer ingest through encoder and predictor,
verifying that all JWMSP spans are recorded correctly for latency measurement.
"""
import time
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_jepa.tracing import (
    JWMSP_SPANS,
    JWMSPCollector,
    JWMSPMetrics,
    compute_lcomp,
    compute_rtf,
    jwmsp_span,
)
from vllm_jepa.models.encoder import VJepaEncoder, EncoderConfig
from vllm_jepa.models.predictor import VJepaPredictor, PredictorConfig


class TestEncoderTracingIntegration:
    """Test JWMSP tracing in VJepaEncoder."""

    def test_encoder_records_preprocess_span(self):
        """Test that encoder records input_preprocess span."""
        metrics = JWMSPMetrics(request_id="test_encoder_001")

        # Create encoder with metrics
        config = EncoderConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            patch_size=(2, 16, 16),
            num_frames=4,
            image_size=(64, 64),
        )
        encoder = VJepaEncoder(config=config, num_frames=4, stride=2, metrics=metrics)

        # Feed frames to trigger encoding
        for i in range(4):
            frame = torch.randn(3, 64, 64)
            result = encoder(tensor=frame, pts_ns=i * 1_000_000)

        # After 4 frames, should have encoded
        assert result is not None

        # Check spans were recorded
        span_names = [s.name for s in metrics.spans]
        assert "input_preprocess" in span_names
        assert "jepa_encode" in span_names

    def test_encoder_records_encode_span(self):
        """Test that encoder records jepa_encode span with correct attributes."""
        metrics = JWMSPMetrics(request_id="test_encoder_002")

        config = EncoderConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            patch_size=(2, 16, 16),
            num_frames=4,
            image_size=(64, 64),
        )
        encoder = VJepaEncoder(config=config, num_frames=4, stride=2, metrics=metrics)

        # Feed frames
        for i in range(4):
            encoder(tensor=torch.randn(3, 64, 64), pts_ns=i * 1_000_000)

        # Find jepa_encode span
        encode_span = metrics.get_span("jepa_encode")
        assert encode_span is not None
        assert encode_span.duration_ms > 0
        assert encode_span.attributes.get("num_layers") == 2
        assert encode_span.attributes.get("embed_dim") == 256

    def test_encoder_batch_mode_records_spans(self):
        """Test that batch mode also records spans."""
        metrics = JWMSPMetrics(request_id="test_encoder_003")

        config = EncoderConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            patch_size=(2, 16, 16),
            num_frames=4,
            image_size=(64, 64),
        )
        encoder = VJepaEncoder(config=config, num_frames=4, stride=2, metrics=metrics)

        # Batch mode with tubelets
        # (B, C, T, H, W) = (1, 3, 4, 64, 64)
        tubelets = torch.randn(1, 3, 4, 64, 64)
        result = encoder(tubelets=tubelets, profile="vjepa")

        assert result is not None
        span_names = [s.name for s in metrics.spans]
        assert "input_preprocess" in span_names
        assert "jepa_encode" in span_names

    def test_encoder_set_metrics_after_construction(self):
        """Test setting metrics after encoder construction."""
        config = EncoderConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            patch_size=(2, 16, 16),
            num_frames=4,
            image_size=(64, 64),
        )
        encoder = VJepaEncoder(config=config, num_frames=4, stride=2)

        # No metrics initially
        assert encoder.metrics is None

        # Set metrics
        metrics = JWMSPMetrics(request_id="test_encoder_004")
        encoder.set_metrics(metrics)

        # Feed frames
        for i in range(4):
            encoder(tensor=torch.randn(3, 64, 64), pts_ns=i * 1_000_000)

        # Spans should be recorded
        assert len(metrics.spans) > 0


class TestPredictorTracingIntegration:
    """Test JWMSP tracing in VJepaPredictor."""

    def test_predictor_records_all_spans(self):
        """Test that predictor records predict, pool, and postprocess spans."""
        metrics = JWMSPMetrics(request_id="test_predictor_001")

        config = PredictorConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            num_classes=10,
        )
        predictor = VJepaPredictor(config=config, metrics=metrics)

        # Mock latents from encoder
        latents = torch.randn(1, 17, 256)  # (B, L, D)
        result = predictor(latents=latents)

        assert result is not None

        # Check all predictor spans were recorded
        span_names = [s.name for s in metrics.spans]
        assert "jepa_predict" in span_names
        assert "jepa_pool" in span_names
        assert "output_postprocess" in span_names

    def test_predictor_span_attributes(self):
        """Test that predictor spans have correct attributes."""
        metrics = JWMSPMetrics(request_id="test_predictor_002")

        config = PredictorConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=3,
            num_classes=400,
            pooler_type="attention",
        )
        predictor = VJepaPredictor(config=config, metrics=metrics)

        latents = torch.randn(2, 17, 256)  # batch size 2
        predictor(latents=latents)

        # Check jepa_predict span
        predict_span = metrics.get_span("jepa_predict")
        assert predict_span is not None
        assert predict_span.attributes.get("num_layers") == 3
        assert predict_span.attributes.get("embed_dim") == 256

        # Check jepa_pool span
        pool_span = metrics.get_span("jepa_pool")
        assert pool_span is not None
        assert pool_span.attributes.get("pooler_type") == "attention"

        # Check output_postprocess span
        postprocess_span = metrics.get_span("output_postprocess")
        assert postprocess_span is not None
        assert postprocess_span.attributes.get("num_classes") == 400

    def test_predictor_set_metrics_after_construction(self):
        """Test setting metrics after predictor construction."""
        config = PredictorConfig(embed_dim=256, num_heads=4, num_layers=2)
        predictor = VJepaPredictor(config=config)

        assert predictor.metrics is None

        metrics = JWMSPMetrics(request_id="test_predictor_003")
        predictor.set_metrics(metrics)

        predictor(latents=torch.randn(1, 17, 256))

        assert len(metrics.spans) == 3  # predict, pool, postprocess


class TestEndToEndPipelineTracing:
    """Test end-to-end JWMSP tracing through encoder → predictor flow."""

    def test_full_pipeline_lcomp_calculation(self):
        """Test L_comp calculation across full pipeline."""
        metrics = JWMSPMetrics(request_id="test_e2e_001")
        metrics.start_time_ns = time.perf_counter_ns()

        # Simulate input spans (would come from GStreamer in production)
        with jwmsp_span("input_receive", metrics=metrics):
            time.sleep(0.001)  # 1ms

        with jwmsp_span("input_decode", metrics=metrics):
            time.sleep(0.002)  # 2ms

        # Encoder spans
        encoder_config = EncoderConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            patch_size=(2, 16, 16),
            num_frames=4,
            image_size=(64, 64),
        )
        encoder = VJepaEncoder(
            config=encoder_config,
            num_frames=4,
            stride=2,
            metrics=metrics,
        )

        # Feed frames to encoder
        for i in range(4):
            encoder(tensor=torch.randn(3, 64, 64), pts_ns=i * 1_000_000)

        # Predictor spans
        predictor_config = PredictorConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
        )
        predictor = VJepaPredictor(config=predictor_config, metrics=metrics)
        latents = torch.randn(1, 17, 256)
        predictor(latents=latents)

        metrics.end_time_ns = time.perf_counter_ns()

        # Verify all JWMSP spans are present
        span_names = {s.name for s in metrics.spans}
        expected_spans = {
            "input_receive",
            "input_decode",
            "input_preprocess",
            "jepa_encode",
            "jepa_predict",
            "jepa_pool",
            "output_postprocess",
        }
        assert expected_spans == span_names

        # Verify L_comp is sum of all spans
        l_comp = metrics.l_comp_ms
        assert l_comp > 0
        assert l_comp == compute_lcomp(metrics.spans)

    def test_collector_aggregates_multiple_requests(self):
        """Test JWMSPCollector aggregates metrics from multiple requests."""
        collector = JWMSPCollector()

        # Simulate 5 inference requests
        for i in range(5):
            metrics = collector.start_request(f"req_{i:03d}")

            # Minimal encoder
            encoder_config = EncoderConfig(
                embed_dim=128,
                num_heads=2,
                num_layers=1,
                patch_size=(2, 8, 8),
                num_frames=4,
                image_size=(32, 32),
            )
            encoder = VJepaEncoder(
                config=encoder_config,
                num_frames=4,
                stride=2,
                metrics=metrics,
            )

            for j in range(4):
                encoder(tensor=torch.randn(3, 32, 32), pts_ns=j * 1_000_000)

            collector.end_request(f"req_{i:03d}")

        # Verify statistics
        stats = collector.compute_statistics()
        assert stats["num_requests"] == 5
        assert "mean" in stats["l_comp_ms"]
        assert "median" in stats["l_comp_ms"]
        assert stats["l_comp_ms"]["mean"] > 0

        # Verify per-span statistics
        assert "input_preprocess" in stats["spans"]
        assert "jepa_encode" in stats["spans"]

    def test_rtf_calculation(self):
        """Test Real-Time Factor calculation for pipeline."""
        # Simulate 1 second of video (16 frames @ 16fps)
        l_algo_ms = 1000.0  # 1 second of video

        # If L_comp = 100ms, RTF = 10 (10x faster than real-time)
        l_comp_ms = 100.0
        rtf = compute_rtf(l_algo_ms, l_comp_ms)
        assert rtf == 10.0

        # Target: L_comp < 120ms means RTF > 8.33 for 1 second of video
        l_comp_target = 120.0
        rtf_target = compute_rtf(l_algo_ms, l_comp_target)
        assert rtf_target > 8.0


class TestGStreamerPipelineTracing:
    """Test JWMSP tracing in GStreamer pipeline (mocked)."""

    def test_gstreamer_pipeline_with_metrics(self):
        """Test GStreamer pipeline records spans when metrics provided."""
        # Mock GStreamer since it may not be available
        with patch.dict("sys.modules", {"gi": MagicMock(), "gi.repository": MagicMock()}):
            # Need to reload module after patching
            from vllm_jepa.io_processor.gstreamer import (
                GStreamerPipeline,
                PipelineConfig,
                SourceConfig,
                GST_AVAILABLE,
            )

            if not GST_AVAILABLE:
                pytest.skip("GStreamer not available")

            metrics = JWMSPMetrics(request_id="test_gst_001")
            frames_received = []

            def on_frame(tensor, pts_ns, action_meta):
                frames_received.append((tensor, pts_ns))

            config = PipelineConfig(
                sources=[SourceConfig(type="file", path="/tmp/test.mp4")],
                target_width=256,
                target_height=256,
            )

            pipeline = GStreamerPipeline(
                config=config,
                on_frame_callback=on_frame,
                metrics=metrics,
            )

            assert pipeline.metrics is metrics

    def test_gstreamer_set_metrics_method(self):
        """Test set_metrics method on GStreamer pipeline."""
        with patch.dict("sys.modules", {"gi": MagicMock(), "gi.repository": MagicMock()}):
            from vllm_jepa.io_processor.gstreamer import (
                GStreamerPipeline,
                PipelineConfig,
                SourceConfig,
                GST_AVAILABLE,
            )

            if not GST_AVAILABLE:
                pytest.skip("GStreamer not available")

            config = PipelineConfig(
                sources=[SourceConfig(type="file", path="/tmp/test.mp4")],
            )

            pipeline = GStreamerPipeline(config=config)
            assert pipeline.metrics is None

            metrics = JWMSPMetrics(request_id="test_gst_002")
            pipeline.set_metrics(metrics)
            assert pipeline.metrics is metrics


class TestTracingDisabled:
    """Test behavior when tracing is disabled or no metrics provided."""

    def test_encoder_without_metrics(self):
        """Test encoder works without metrics (no tracing)."""
        config = EncoderConfig(
            embed_dim=256,
            num_heads=4,
            num_layers=2,
            patch_size=(2, 16, 16),
            num_frames=4,
            image_size=(64, 64),
        )
        encoder = VJepaEncoder(config=config, num_frames=4, stride=2)

        # Should not raise
        for i in range(4):
            result = encoder(tensor=torch.randn(3, 64, 64), pts_ns=i * 1_000_000)

        assert result is not None
        assert "latents" in result

    def test_predictor_without_metrics(self):
        """Test predictor works without metrics (no tracing)."""
        config = PredictorConfig(embed_dim=256, num_heads=4, num_layers=2)
        predictor = VJepaPredictor(config=config)

        # Should not raise
        result = predictor(latents=torch.randn(1, 17, 256))

        assert result is not None
        assert result.logits is not None
