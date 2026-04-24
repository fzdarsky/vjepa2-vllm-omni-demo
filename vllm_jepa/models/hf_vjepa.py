# vllm_jepa/models/hf_vjepa.py
"""HuggingFace V-JEPA2 wrapper for vLLM-Omni integration.

This module wraps HuggingFace's pretrained V-JEPA2 model as a single stage.
Uses PyTorch forward hooks for JWMSP tracing (same approach as vjepa2-demo).

Architecture:
    VisionIOProcessor -> FrameBuffer -> HuggingFace V-JEPA2 -> Logits
                                        (hooks for per-component spans)

Forward hooks provide JWMSP spans without splitting the model:
- jepa_encode: model.vjepa2.encoder
- jepa_predict: model.vjepa2.predictor
- jepa_pool: model.pooler

For LoRA support, apply PEFT to the model before loading:
    from peft import LoraConfig, get_peft_model
    peft_model = get_peft_model(model, lora_config)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from vllm_jepa.io_processor.frame_buffer import FrameBuffer, ActionBuffer
from vllm_jepa.tracing import JWMSPMetrics, SpanTiming

if TYPE_CHECKING:
    from transformers import AutoModelForVideoClassification, AutoVideoProcessor


def _sync_device(device: str) -> None:
    """Synchronize device for accurate timing."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


class TracingHooks:
    """Manages JWMSP spans for PyTorch module forward passes.

    Uses paired pre/post hooks to create spans that accurately measure
    submodule execution time, including GPU synchronization.

    Based on vjepa2-demo's TracingHooks pattern.
    """

    def __init__(self, device: str, metrics: JWMSPMetrics | None = None):
        self.device = device
        self.metrics = metrics
        self._active_spans: dict[int, tuple[str, int]] = {}  # module id -> (name, start_ns)
        self._handles: list = []  # Store hook handles for cleanup

    def _make_pre_hook(self, span_name: str):
        """Create a pre-forward hook that starts timing."""
        import time
        def hook(module: nn.Module, args: tuple) -> None:
            _sync_device(self.device)
            start_ns = time.perf_counter_ns()
            self._active_spans[id(module)] = (span_name, start_ns)
        return hook

    def _make_post_hook(self, span_name: str):
        """Create a post-forward hook that ends timing."""
        import time
        def hook(module: nn.Module, args: tuple, output: Any) -> None:
            _sync_device(self.device)
            end_ns = time.perf_counter_ns()

            entry = self._active_spans.pop(id(module), None)
            if entry is not None and self.metrics is not None:
                name, start_ns = entry
                self.metrics.spans.append(SpanTiming(
                    name=name,
                    start_time_ns=start_ns,
                    end_time_ns=end_ns,
                ))
        return hook

    def register(self, module: nn.Module, span_name: str) -> None:
        """Register tracing hooks on a module."""
        pre_handle = module.register_forward_pre_hook(self._make_pre_hook(span_name))
        post_handle = module.register_forward_hook(self._make_post_hook(span_name))
        self._handles.extend([pre_handle, post_handle])

    def set_metrics(self, metrics: JWMSPMetrics | None) -> None:
        """Update the metrics collector."""
        self.metrics = metrics

    def remove_hooks(self) -> None:
        """Remove all registered hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


@dataclass
class HFVJepaConfig:
    """Configuration for HuggingFace V-JEPA2 wrapper."""
    model_id: str = "facebook/vjepa2-vitl-fpc16-256-ssv2"
    num_frames: int = 16
    image_size: tuple[int, int] = (256, 256)
    stride: int = 8
    device: str | None = None  # Auto-detect if None


class HFVJepaModel(nn.Module):
    """HuggingFace V-JEPA2 wrapper for vLLM-Omni.

    Single-stage wrapper that uses the full HuggingFace model with
    forward hooks for JWMSP tracing. Handles FrameBuffer accumulation
    for streaming mode.

    Attributes:
        supports_multimodal_raw_input_only: Accept raw tensors, not tokens
        is_attention_free: No KV-cache needed (non-autoregressive)
        is_pooling_model: Outputs classifications/embeddings

    Usage:
        # Load model
        model = HFVJepaModel.from_pretrained("facebook/vjepa2-vitl-fpc16-256-ssv2")

        # Batch mode (pre-accumulated clip)
        result = model(frames=frames_array)
        logits = result["logits"]

        # Streaming mode (frame-by-frame)
        for frame in video_frames:
            result = model(tensor=frame, pts_ns=timestamp)
            if result is not None:
                logits = result["logits"]

        # With JWMSP metrics
        from vllm_jepa.tracing import JWMSPMetrics
        metrics = JWMSPMetrics(request_id="req-001")
        model.set_metrics(metrics)
        result = model(frames=frames_array)
        print(metrics.to_dict())  # Per-component timings
    """

    supports_multimodal_raw_input_only = True
    is_attention_free = True
    is_pooling_model = True

    def __init__(
        self,
        config: HFVJepaConfig | None = None,
    ):
        super().__init__()
        self.config = config or HFVJepaConfig()

        # Lazy initialization - model loaded on first use or via from_pretrained
        self._model: AutoModelForVideoClassification | None = None
        self._processor: AutoVideoProcessor | None = None
        self._device: torch.device | None = None
        self._device_str: str = "cpu"
        self._tracing_hooks: TracingHooks | None = None

        # Streaming support
        self.frame_buffer = FrameBuffer(
            num_frames=self.config.num_frames,
            stride=self.config.stride,
        )
        self.action_buffer = ActionBuffer(capacity=1000)
        self.frame_buffer.set_action_buffer(self.action_buffer)

    def _ensure_loaded(self) -> None:
        """Ensure model is loaded."""
        if self._model is None:
            self._load_model()

    def _load_model(self) -> None:
        """Load HuggingFace model and processor."""
        from transformers import AutoModelForVideoClassification, AutoVideoProcessor

        self._processor = AutoVideoProcessor.from_pretrained(self.config.model_id)
        self._model = AutoModelForVideoClassification.from_pretrained(
            self.config.model_id
        )

        # Determine device
        if self.config.device:
            self._device_str = self.config.device
        elif torch.cuda.is_available():
            self._device_str = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self._device_str = "mps"
        else:
            self._device_str = "cpu"

        self._device = torch.device(self._device_str)
        self._model.to(self._device)
        self._model.train(False)

        # Register tracing hooks on submodules (like vjepa2-demo)
        self._register_tracing_hooks()

    def _register_tracing_hooks(self) -> None:
        """Register JWMSP tracing hooks on model submodules."""
        self._tracing_hooks = TracingHooks(self._device_str)

        # Map submodule paths to JWMSP span names
        hook_config = [
            ("vjepa2.encoder", "jepa_encode"),
            ("vjepa2.predictor", "jepa_predict"),
            ("pooler", "jepa_pool"),
        ]

        for module_path, span_name in hook_config:
            try:
                # Traverse path to get submodule
                module = self._model
                for part in module_path.split("."):
                    module = getattr(module, part)
                self._tracing_hooks.register(module, span_name)
            except AttributeError:
                # Submodule not found - skip
                pass

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "facebook/vjepa2-vitl-fpc16-256-ssv2",
        num_frames: int = 16,
        stride: int = 8,
        device: str | None = None,
    ) -> "HFVJepaModel":
        """Load pretrained HuggingFace V-JEPA2 model.

        Args:
            model_id: HuggingFace model ID or local path
            num_frames: Frames per clip
            stride: Frame advance between clips
            device: Target device (auto-detect if None)

        Returns:
            Initialized HFVJepaModel with loaded weights
        """
        config = HFVJepaConfig(
            model_id=model_id,
            num_frames=num_frames,
            stride=stride,
            device=device,
        )
        model = cls(config=config)
        model._load_model()
        return model

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> dict[str, Any] | None:
        """Forward pass through HuggingFace model.

        Supports two modes:
        1. Streaming mode: Receives frames via kwargs['tensor'], accumulates
           in FrameBuffer, returns predictions when clip ready
        2. Batch mode: Receives frames via kwargs['frames'] or preprocessed
           clip via kwargs['pixel_values']

        Args:
            input_ids: Ignored (raw input mode)
            positions: Ignored (raw input mode)
            intermediate_tensors: For pipeline parallelism
            inputs_embeds: Ignored
            **kwargs:
                Streaming: 'tensor', 'pts_ns', 'action_meta'
                Batch: 'pixel_values' (preprocessed) or 'frames' (raw numpy)

        Returns:
            dict with 'logits', 'hidden_states' (optional), 'actions' (optional)
            None if still accumulating in streaming mode
        """
        self._ensure_loaded()

        # Check for streaming mode
        tensor = kwargs.get("tensor")
        if tensor is not None:
            return self._forward_streaming(
                tensor=tensor,
                pts_ns=kwargs.get("pts_ns"),
                action_meta=kwargs.get("action_meta"),
            )

        # Batch mode
        return self._forward_batch(**kwargs)

    def _forward_batch(self, **kwargs) -> dict[str, Any]:
        """Process a batch of frames."""
        import time

        pixel_values = kwargs.get("pixel_values")
        frames = kwargs.get("frames")
        metrics = kwargs.get("metrics")

        # Record input_preprocess span
        preprocess_start = time.perf_counter_ns()
        _sync_device(self._device_str)

        if pixel_values is None and frames is not None:
            # Process raw frames through HuggingFace processor
            # frames: numpy array (T, H, W, C) or list
            inputs = self._processor(list(frames), return_tensors="pt")
            key = "pixel_values_videos" if "pixel_values_videos" in inputs else "pixel_values"
            pixel_values = inputs[key].to(self._device)

        if pixel_values is None:
            raise ValueError("Either 'pixel_values' or 'frames' required")

        # Move to device if needed
        if pixel_values.device != self._device:
            pixel_values = pixel_values.to(self._device)

        _sync_device(self._device_str)
        preprocess_end = time.perf_counter_ns()

        # Record preprocess span if metrics provided
        if metrics is not None:
            metrics.spans.append(SpanTiming(
                name="input_preprocess",
                start_time_ns=preprocess_start,
                end_time_ns=preprocess_end,
            ))
            # Update tracing hooks with metrics for this request
            if self._tracing_hooks is not None:
                self._tracing_hooks.set_metrics(metrics)

        # Forward through HuggingFace model
        # Tracing hooks capture jepa_encode, jepa_predict, jepa_pool spans
        with torch.no_grad():
            outputs = self._model(pixel_values)

        # Record output_postprocess span
        postprocess_start = time.perf_counter_ns()
        _sync_device(self._device_str)

        result = {
            "logits": outputs.logits,
            "hidden_states": getattr(outputs, "hidden_states", None),
        }

        _sync_device(self._device_str)
        postprocess_end = time.perf_counter_ns()

        if metrics is not None:
            metrics.spans.append(SpanTiming(
                name="output_postprocess",
                start_time_ns=postprocess_start,
                end_time_ns=postprocess_end,
            ))
            # Clear metrics from hooks after request
            if self._tracing_hooks is not None:
                self._tracing_hooks.set_metrics(None)

        return result

    def _forward_streaming(
        self,
        tensor: torch.Tensor,
        pts_ns: int | None = None,
        action_meta: dict | None = None,
    ) -> dict[str, Any] | None:
        """Process frame in streaming mode.

        Accumulates frames in FrameBuffer, processes through HuggingFace
        model when clip is ready.

        Args:
            tensor: Frame tensor (C, H, W) or (H, W, C)
            pts_ns: Presentation timestamp in nanoseconds
            action_meta: Optional action metadata

        Returns:
            dict with 'logits' and 'actions' if clip ready, None otherwise
        """
        # Add frame to buffer
        self.frame_buffer.add_frame(tensor, pts_ns, action_meta)

        # Check if ready
        if not self.frame_buffer.ready():
            return None

        # Consume clip
        frames, actions = self.frame_buffer.consume()

        # frames: (T, C, H, W) GPU tensor
        # Convert to format expected by HuggingFace processor
        # (T, C, H, W) -> (T, H, W, C) -> numpy
        if frames.dim() == 4 and frames.shape[1] == 3:
            frames_np = frames.permute(0, 2, 3, 1).cpu().numpy()
        else:
            frames_np = frames.cpu().numpy()

        # Process through batch mode
        result = self._forward_batch(frames=frames_np)
        result["actions"] = actions

        return result

    def reset(self) -> None:
        """Reset streaming state."""
        self.frame_buffer.clear()
        self.action_buffer.clear()

    def set_metrics(self, metrics: JWMSPMetrics | None) -> None:
        """Set JWMSP metrics collector for tracing.

        When set, forward hooks will record per-component timings.
        """
        if self._tracing_hooks is not None:
            self._tracing_hooks.set_metrics(metrics)

    @property
    def device(self) -> torch.device:
        """Get model device."""
        self._ensure_loaded()
        return self._device

    @property
    def num_labels(self) -> int:
        """Get number of classification labels."""
        self._ensure_loaded()
        return self._model.config.num_labels

    @property
    def id2label(self) -> dict[int, str]:
        """Get label mapping."""
        self._ensure_loaded()
        return self._model.config.id2label

    def get_encoder(self):
        """Get the underlying encoder (for advanced use)."""
        self._ensure_loaded()
        return self._model.vjepa2.encoder

    def get_predictor(self):
        """Get the underlying predictor (for advanced use)."""
        self._ensure_loaded()
        return self._model.vjepa2.predictor

    def get_pooler(self):
        """Get the underlying pooler (for advanced use)."""
        self._ensure_loaded()
        return self._model.pooler
