# vllm_jepa/ingest/transport/__init__.py
"""Transport layer for Gateway ↔ VisionIOProcessor IPC.

Phase A: Unix Domain Socket (UDS) with length-prefixed BIC framing.
Phase B: Shared Memory with FD handoff (if UDS latency > 5ms).
"""

from vllm_jepa.ingest.transport.uds import (
    DEFAULT_SOCKET_PATH,
    UDSClient,
    UDSClientSync,
    UDSConnectionError,
    UDSFrameError,
    UDSServer,
    UDSTransportError,
)

__all__ = [
    # Server
    "UDSServer",
    # Clients
    "UDSClient",
    "UDSClientSync",
    # Errors
    "UDSTransportError",
    "UDSConnectionError",
    "UDSFrameError",
    # Constants
    "DEFAULT_SOCKET_PATH",
]
