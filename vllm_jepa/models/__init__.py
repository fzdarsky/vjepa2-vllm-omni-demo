# vllm_jepa/models/__init__.py
"""V-JEPA stage models for vLLM-Omni integration.

Architecture (GStreamer-based):
    GStreamer Pipeline → VisionIOProcessor → OmniConnector
        → Stage 0 (VJepaEncoder with FrameBuffer + TubeletProcessor)
        → Stage 1 (VJepaPredictor with action conditioning)

Stage Graph:
    Stage 0 (jepa_encoder): VJepaEncoder - ViT encoder with integrated preprocessing
    Stage 1 (jepa_predictor): VJepaPredictor - Action-conditioned predictor

Both stages implement IsAttentionFree to bypass KV-cache scheduling.
"""
from vllm_jepa.models.encoder import VJepaEncoder, EncoderConfig
from vllm_jepa.models.predictor import VJepaPredictor, PredictorConfig, PredictionOutput
from vllm_jepa.models.tubelet import TubeletProcessor, TubeletConfig, TubeletEmbedding
from vllm_jepa.models.registry import (
    StageType,
    ModelRegistration,
    VJEPA_MODELS,
    get_model_class,
    register_with_vllm_omni,
)

__all__ = [
    # Models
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
