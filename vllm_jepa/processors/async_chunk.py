# vllm_jepa/processors/async_chunk.py
"""
Async chunk processor for encoder → predictor streaming.

This module implements the async_chunk pattern from vLLM-Omni for streaming
latents from Stage 0 (encoder) to Stage 1 (predictor).

The processor accumulates latents and delivers predictions every `stride`
frames, enabling real-time streaming inference.

Note:
    The stride must match the FrameBuffer stride in Stage 0 to prevent
    "temporal tearing". Use the global.stride parameter in pipeline.yaml.
"""
from __future__ import annotations

from typing import Any

import torch


def encoder_to_predictor_chunk(
    transfer_manager: Any,  # OmniChunkTransferAdapter
    pooling_output: dict[str, Any] | None,
    request: Any,  # Request
    is_finished: bool = False,
) -> dict[str, Any] | None:
    """
    Async chunk processor for encoder → predictor streaming.

    Accumulates latent outputs from the encoder and delivers them to
    the predictor every `stride` frames.

    Delivery rate: ~94ms at stride=8 and 12fps equivalent

    Args:
        transfer_manager: OmniChunkTransferAdapter for state management
        pooling_output: Output from encoder stage (latents + actions)
        request: Current request object
        is_finished: Whether this is the final chunk

    Returns:
        dict with 'latents' and 'finished' when ready to deliver,
        None when still accumulating

    Note:
        This function is called for each encoder output. It maintains
        per-request state in transfer_manager.request_payload.
    """
    request_id = getattr(request, 'external_req_id', str(id(request)))

    # Initialize per-request payload
    if request_id not in transfer_manager.request_payload:
        transfer_manager.request_payload[request_id] = {
            "latent_buffer": [],
            "action_buffer": [],
            "frames_accumulated": 0,
        }

    payload = transfer_manager.request_payload[request_id]

    # Accumulate latents
    if pooling_output is not None:
        if "latents" in pooling_output:
            payload["latent_buffer"].append(pooling_output["latents"])

        if "actions" in pooling_output and pooling_output["actions"] is not None:
            payload["action_buffer"].append(pooling_output["actions"])

        payload["frames_accumulated"] += 1

    # Check if we should deliver (stride frames accumulated)
    # Note: stride comes from global config, default to 8
    stride = getattr(transfer_manager, 'stride', 8)

    if payload["frames_accumulated"] < stride and not is_finished:
        return None  # Keep accumulating

    # Deliver accumulated latents
    if not payload["latent_buffer"]:
        if is_finished:
            # Clean up
            del transfer_manager.request_payload[request_id]
        return None

    # Concatenate accumulated latents
    latents_batch = torch.cat(payload["latent_buffer"], dim=0)

    # Aggregate actions if available
    actions = None
    if payload["action_buffer"]:
        actions = torch.cat(payload["action_buffer"], dim=0)

    # Clear buffers for next batch
    payload["latent_buffer"].clear()
    payload["action_buffer"].clear()
    payload["frames_accumulated"] = 0

    # Clean up on finish
    if is_finished:
        del transfer_manager.request_payload[request_id]

    return {
        "latents": latents_batch,
        "actions": actions,
        "finished": is_finished,
    }


class AsyncChunkConfig:
    """Configuration for async chunk processing."""

    def __init__(
        self,
        stride: int = 8,
        buffer_size: int = 32,
    ):
        """
        Initialize async chunk config.

        Args:
            stride: Number of frames to accumulate before delivery
            buffer_size: Maximum buffer size before forcing delivery
        """
        self.stride = stride
        self.buffer_size = buffer_size

    @classmethod
    def from_global_config(cls, global_config: dict) -> "AsyncChunkConfig":
        """Create config from pipeline global config."""
        return cls(
            stride=global_config.get("stride", 8),
        )
