# vllm_jepa/models/registry.py
"""
vLLM-Omni model registration for V-JEPA stages.

This module demonstrates how VJepaEncoder and VJepaPredictor would be
registered in vLLM-Omni's model registry. Since this is a research project
outside the vLLM-Omni repo, this serves as documentation and a pattern
for upstream contribution.

Registration in vLLM-Omni:
    1. Add to _OMNI_MODELS in vllm_omni/model_executor/models/registry.py
    2. Add pipeline mapping in vllm_omni/config/stage_config.py
    3. Register stage types if new ones needed

Example registration (in vllm-omni repo):

    # vllm_omni/model_executor/models/registry.py
    _OMNI_MODELS = {
        ...
        "VJepaEncoder": ("vllm_omni.model_executor.models.vjepa.encoder", "VJepaEncoder"),
        "VJepaPredictor": ("vllm_omni.model_executor.models.vjepa.predictor", "VJepaPredictor"),
    }

    # vllm_omni/config/stage_config.py
    class StageConfigFactory:
        PIPELINE_MODELS = {
            ...
            "vjepa2": "vjepa",
        }
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_jepa.models.encoder import VJepaEncoder
    from vllm_jepa.models.predictor import VJepaPredictor


class StageType(Enum):
    """
    Stage types for V-JEPA pipeline.

    These would be added to vLLM-Omni's StageType enum in:
    vllm_omni/config/stage_config.py
    """
    JEPA_ENCODER = "jepa_encoder"
    JEPA_PREDICTOR = "jepa_predictor"


@dataclass
class ModelRegistration:
    """Model registration entry for vLLM-Omni registry."""
    name: str
    module_path: str
    class_name: str
    stage_type: StageType
    supports_multimodal: bool = True
    is_attention_free: bool = True
    is_pooling_model: bool = True


# Model registry entries for V-JEPA
VJEPA_MODELS = {
    "VJepaEncoder": ModelRegistration(
        name="VJepaEncoder",
        module_path="vllm_jepa.models.encoder",
        class_name="VJepaEncoder",
        stage_type=StageType.JEPA_ENCODER,
        supports_multimodal=True,
        is_attention_free=True,
        is_pooling_model=True,
    ),
    "VJepaPredictor": ModelRegistration(
        name="VJepaPredictor",
        module_path="vllm_jepa.models.predictor",
        class_name="VJepaPredictor",
        stage_type=StageType.JEPA_PREDICTOR,
        supports_multimodal=True,
        is_attention_free=True,
        is_pooling_model=False,  # Predictor outputs predictions, not embeddings
    ),
}


def get_model_class(name: str):
    """
    Get model class by name.

    In vLLM-Omni, this would use the registry's lazy loading pattern.
    Here we import directly for the research project.
    """
    if name == "VJepaEncoder":
        from vllm_jepa.models.encoder import VJepaEncoder
        return VJepaEncoder
    elif name == "VJepaPredictor":
        from vllm_jepa.models.predictor import VJepaPredictor
        return VJepaPredictor
    else:
        raise ValueError(f"Unknown model: {name}")


def register_with_vllm_omni():
    """
    Register V-JEPA models with vLLM-Omni.

    This function would be called during vLLM-Omni initialization if
    V-JEPA support is installed. For now, it documents the registration
    pattern.

    Usage (in vllm-omni):
        from vllm_omni.model_executor.models import registry
        from vllm_jepa.models.registry import register_with_vllm_omni
        register_with_vllm_omni()
    """
    # In actual vLLM-Omni integration:
    #
    # from vllm_omni.model_executor.models.registry import _OMNI_MODELS
    #
    # _OMNI_MODELS.update({
    #     "VJepaEncoder": (
    #         "vllm_jepa.models.encoder",
    #         "VJepaEncoder"
    #     ),
    #     "VJepaPredictor": (
    #         "vllm_jepa.models.predictor",
    #         "VJepaPredictor"
    #     ),
    # })
    pass


# Pipeline configuration template for vLLM-Omni
PIPELINE_CONFIG_TEMPLATE = """
# V-JEPA Pipeline Configuration for vLLM-Omni
# Copy to: vllm_omni/model_executor/models/vjepa/pipeline.yaml

model_type: vjepa2
async_chunk: true

stages:
  - stage_id: 0
    stage_type: jepa_encoder
    model_stage: encoder
    worker_type: generation
    scheduler_cls: vllm_omni.core.sched.omni_generation_scheduler.OmniGenerationScheduler
    is_comprehension: true
    engine_args:
      model_arch: VJepaEncoder
      skip_tokenizer_init: true
      enforce_eager: true
      engine_output_type: latent
      trust_remote_code: true
      custom_process_next_stage_input_func: vllm_jepa.processors.async_chunk.encoder_to_predictor_chunk
    output_connectors:
      to_stage_1: shm_connector

  - stage_id: 1
    stage_type: jepa_predictor
    model_stage: predictor
    worker_type: generation
    scheduler_cls: vllm_omni.core.sched.omni_generation_scheduler.OmniGenerationScheduler
    input_sources: [0, -1]
    final_output: true
    final_output_type: prediction
    engine_args:
      model_arch: VJepaPredictor
      skip_tokenizer_init: true
      enforce_eager: true
      engine_output_type: prediction
      trust_remote_code: true
    input_connectors:
      from_stage_0: shm_connector

connectors:
  shm_connector:
    name: SharedMemoryConnector
    extra:
      shm_threshold_bytes: 131072
      codec_streaming: true
      connector_get_sleep_s: 0.001
      connector_get_max_wait: 500
"""
