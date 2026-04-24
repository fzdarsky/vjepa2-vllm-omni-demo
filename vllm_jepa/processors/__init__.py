# vllm_jepa/processors/__init__.py
"""Stage input processors for V-JEPA pipeline."""

from vllm_jepa.processors.async_chunk import encoder_to_predictor_chunk

__all__ = ["encoder_to_predictor_chunk"]
