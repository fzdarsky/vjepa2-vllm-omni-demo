# vllm_jepa/models/__init__.py
"""V-JEPA stage models for vLLM-Omni integration.

Architecture Options:

1. Single-Stage (Recommended for PoC):
    VisionIOProcessor → HFVJepaModel (full HuggingFace model)
    - Uses forward hooks for per-component JWMSP tracing
    - Simpler integration, matches vjepa2-demo approach

2. Two-Stage (Future: Action Conditioning):
    VisionIOProcessor → Stage 0 (Encoder) → Stage 1 (Predictor)
    - Allows action injection between encoder and predictor
    - More complex, needed for V-JEPA 2-AC

All models implement IsAttentionFree to bypass KV-cache scheduling.
"""
from vllm_jepa.models.encoder import VJepaEncoder, EncoderConfig
from vllm_jepa.models.predictor import VJepaPredictor, PredictorConfig, PredictionOutput
from vllm_jepa.models.tubelet import TubeletProcessor, TubeletConfig, TubeletEmbedding
from vllm_jepa.models.hf_vjepa import HFVJepaModel, HFVJepaConfig, TracingHooks
from vllm_jepa.models.registry import (
    StageType,
    ModelRegistration,
    VJEPA_MODELS,
    get_model_class,
    register_with_vllm_omni,
)

__all__ = [
    # HuggingFace wrapper (single-stage, recommended)
    "HFVJepaModel",
    "HFVJepaConfig",
    "TracingHooks",
    # Custom models (two-stage, for action conditioning)
    "VJepaEncoder",
    "EncoderConfig",
    "VJepaPredictor",
    "PredictorConfig",
    "PredictionOutput",
    # Preprocessing
    "TubeletProcessor",
    "TubeletConfig",
    "TubeletEmbedding",
    # Registry
    "StageType",
    "ModelRegistration",
    "VJEPA_MODELS",
    "get_model_class",
    "register_with_vllm_omni",
]
