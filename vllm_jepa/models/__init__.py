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

__all__ = [
    "VJepaEncoder",
    "EncoderConfig",
    "VJepaPredictor",
    "PredictorConfig",
    "PredictionOutput",
    "TubeletProcessor",
    "TubeletConfig",
    "TubeletEmbedding",
]
