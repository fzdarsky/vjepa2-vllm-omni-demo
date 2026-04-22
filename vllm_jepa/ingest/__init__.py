# vllm_jepa/ingest/__init__.py
"""Ingest subsystem for vLLM-JEPA.

Three-layer architecture:
    Layer A (Ingest Gateway): WebSocket terminator → BIC framing
    Layer B (Transport): UDS (Phase A) or SHM (Phase B) IPC
    Layer C (VisionIOProcessor): Decode → FrameBuffer → Patchify

Submodules:
    core: Shared schema library (BICHeader, BIC parsing)
    transport: IPC transports (UDS now, SHM future)
    websocket: WebSocket endpoint handler (/v1/omni/streams)
"""

from vllm_jepa.ingest.websocket import OmniStreamHandler, Session, SessionState

__all__ = [
    "OmniStreamHandler",
    "Session",
    "SessionState",
]
