"""V-JEPA integration plugin for vLLM-Omni."""

__version__ = "0.1.0"


def register_vision() -> str:
    """Register VisionIOProcessor plugin."""
    return "vllm_jepa.io_processor.vision.VisionIOProcessor"
