# vllm_jepa/tracing/__init__.py
"""JWMSP (JEPA World Model Streaming Performance) tracing instrumentation.

This module provides OpenTelemetry-based span instrumentation for benchmarking
V-JEPA inference latency. The spans are compatible with the JWMSP methodology
used in vjepa2-demo for apples-to-apples comparison.

JWMSP Spans:
    input_receive: WebSocket frame receipt
    input_decode: Video decode (NVDEC/VA-API/FFmpeg)
    input_preprocess: Patchify + normalize
    jepa_encode: ViT encoder forward pass
    jepa_predict: Predictor forward pass
    jepa_pool: Pooling operation
    output_postprocess: Result formatting

Usage:
    from vllm_jepa.tracing import jwmsp_span, get_tracer

    with jwmsp_span("jepa_encode") as span:
        latents = encoder(tubelets)
        span.set_attribute("num_patches", latents.shape[1])

L_comp Calculation:
    L_comp = sum(span_duration for span in JWMSP_SPANS)
    RTF = L_algo / L_comp (must be >= 1.0 for real-time)
"""
from vllm_jepa.tracing.jwmsp import (
    JWMSP_SPANS,
    JWMSPCollector,
    JWMSPMetrics,
    SpanTiming,
    TracingConfig,
    compute_lcomp,
    compute_rtf,
    get_tracer,
    init_tracing,
    jwmsp_span,
)

__all__ = [
    "JWMSP_SPANS",
    "JWMSPCollector",
    "JWMSPMetrics",
    "SpanTiming",
    "TracingConfig",
    "compute_lcomp",
    "compute_rtf",
    "get_tracer",
    "init_tracing",
    "jwmsp_span",
]
