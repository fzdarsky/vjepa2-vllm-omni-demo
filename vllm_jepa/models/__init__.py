# vllm_jepa/models/__init__.py
"""V-JEPA stage models for vLLM-Omni integration.

Stage Graph:
    Stage 0 (jepa_encoder): VJepaEncoder - ViT encoder with tubelet embedding
    Stage 1 (jepa_predictor): VJepaPredictor - Action-conditioned predictor

Both stages implement IsAttentionFree to bypass KV-cache scheduling.
"""
from vllm_jepa.models.encoder import VJepaEncoder
from vllm_jepa.models.predictor import VJepaPredictor

__all__ = [
    "VJepaEncoder",
    "VJepaPredictor",
]
