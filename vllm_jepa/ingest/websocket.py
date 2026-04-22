# vllm_jepa/ingest/websocket.py
"""WebSocket handler for /v1/omni/streams endpoint.

Phase A transport: WebSocket + BIC framing for real-time multi-modal streaming.
The endpoint supports bidirectional communication:
- Client → Server: Binary BIC frames (video, audio, action data)
- Server → Client: JSON events (session.created, prediction, control, error)

Future transports (WebTransport, MoQ, RTSP) will use the same BIC framing
through this unified endpoint.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable

from vllm_jepa.ingest.core import BICParseError, BICHeader, parse_bic_frame
from vllm_jepa.ingest.transport import UDSClient, UDSConnectionError

if TYPE_CHECKING:
    from asyncio import Task

logger = logging.getLogger(__name__)


class SessionState(Enum):
    """WebSocket session lifecycle states."""
    CREATED = "created"
    ACTIVE = "active"
    CLOSING = "closing"
    CLOSED = "closed"


@dataclass
class Session:
    """Represents an active streaming session."""
    session_id: str
    state: SessionState = SessionState.CREATED
    seq_received: int = 0  # Last received sequence number
    seq_sent: int = 0  # Last sent sequence number (for control packets)
    frames_received: int = 0
    bytes_received: int = 0
    created_at: float = field(default_factory=lambda: __import__("time").time())

    def to_dict(self) -> dict[str, Any]:
        """Convert session info to dict for JSON serialization."""
        return {
            "session_id": self.session_id,
            "state": self.state.value,
            "frames_received": self.frames_received,
            "bytes_received": self.bytes_received,
        }


class OmniStreamHandler:
    """Handler for /v1/omni/streams WebSocket connections.

    This handler manages the lifecycle of streaming sessions and bridges
    WebSocket clients to the VisionIOProcessor via UDS.

    Usage with aiohttp:
        handler = OmniStreamHandler(uds_socket_path="/run/vllm-jepa/ingest.sock")

        async def websocket_handler(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await handler.handle_connection(ws)
            return ws

    Usage with FastAPI/Starlette:
        handler = OmniStreamHandler(uds_socket_path="/run/vllm-jepa/ingest.sock")

        @app.websocket("/v1/omni/streams")
        async def websocket_endpoint(websocket: WebSocket):
            await websocket.accept()
            await handler.handle_connection(websocket)
    """

    def __init__(
        self,
        uds_socket_path: str = "/run/vllm-jepa/ingest.sock",
        on_prediction: Callable[[str, dict], None] | None = None,
    ):
        """Initialize the handler.

        Args:
            uds_socket_path: Path to UDS socket for VisionIOProcessor connection.
            on_prediction: Optional callback for prediction events.
        """
        self.uds_socket_path = uds_socket_path
        self.on_prediction = on_prediction
        self._sessions: dict[str, Session] = {}
        self._uds_clients: dict[str, UDSClient] = {}
        self._control_tasks: dict[str, Task] = {}

    @property
    def active_sessions(self) -> int:
        """Number of currently active sessions."""
        return len(self._sessions)

    async def handle_connection(self, websocket: Any) -> None:
        """Handle a WebSocket connection lifecycle.

        This method manages the complete session lifecycle:
        1. Create session and send session.created event
        2. Connect to VisionIOProcessor via UDS
        3. Process incoming BIC frames
        4. Forward control packets back to client
        5. Clean up on disconnect

        Args:
            websocket: WebSocket connection (aiohttp or Starlette compatible).
        """
        session = self._create_session()
        logger.info(f"New session: {session.session_id}")

        try:
            # Send session.created event
            await self._send_event(websocket, "session.created", {
                "session_id": session.session_id,
            })
            session.state = SessionState.ACTIVE

            # Connect to VisionIOProcessor
            uds_client = await self._connect_uds(session.session_id)

            # Start control packet listener
            control_task = asyncio.create_task(
                self._control_listener(session.session_id, websocket, uds_client)
            )
            self._control_tasks[session.session_id] = control_task

            # Process incoming frames
            await self._process_frames(session, websocket, uds_client)

        except UDSConnectionError as e:
            logger.error(f"UDS connection failed for {session.session_id}: {e}")
            await self._send_event(websocket, "error", {
                "code": "BACKEND_UNAVAILABLE",
                "message": "Vision processor not available",
            })
        except Exception as e:
            logger.exception(f"Session error {session.session_id}: {e}")
            await self._send_event(websocket, "error", {
                "code": "INTERNAL_ERROR",
                "message": str(e),
            })
        finally:
            await self._cleanup_session(session.session_id)

    def _create_session(self) -> Session:
        """Create a new session with unique ID."""
        session_id = str(uuid.uuid4())
        session = Session(session_id=session_id)
        self._sessions[session_id] = session
        return session

    async def _connect_uds(self, session_id: str) -> UDSClient:
        """Connect to VisionIOProcessor via UDS."""
        client = UDSClient(self.uds_socket_path)
        await client.connect()
        self._uds_clients[session_id] = client
        logger.debug(f"Session {session_id} connected to UDS")
        return client

    async def _process_frames(
        self,
        session: Session,
        websocket: Any,
        uds_client: UDSClient,
    ) -> None:
        """Process incoming WebSocket messages (BIC frames)."""
        async for message in self._iter_messages(websocket):
            if isinstance(message, bytes):
                await self._handle_binary_frame(session, message, uds_client, websocket)
            elif isinstance(message, str):
                await self._handle_text_message(session, message, websocket)
            else:
                logger.warning(f"Unknown message type: {type(message)}")

    async def _handle_binary_frame(
        self,
        session: Session,
        data: bytes,
        uds_client: UDSClient,
        websocket: Any,
    ) -> None:
        """Handle incoming binary BIC frame."""
        try:
            header, payload = parse_bic_frame(data)

            # Validate session_id matches (after first frame)
            if session.frames_received > 0 and header.session_id != session.session_id:
                logger.warning(
                    f"Session ID mismatch: expected {session.session_id}, "
                    f"got {header.session_id}"
                )

            # Update session stats
            session.frames_received += 1
            session.bytes_received += len(data)
            session.seq_received = header.seq

            # Forward to VisionIOProcessor
            await uds_client.send_frame(header, bytes(payload))

            logger.debug(
                f"Frame {header.seq} forwarded: type={header.type}, "
                f"size={len(payload)} bytes"
            )

        except BICParseError as e:
            logger.error(f"BIC parse error in session {session.session_id}: {e}")
            await self._send_event(websocket, "error", {
                "code": "PARSE_ERROR",
                "message": str(e),
            })

    async def _handle_text_message(
        self,
        session: Session,
        data: str,
        websocket: Any,
    ) -> None:
        """Handle incoming text message (JSON commands)."""
        try:
            message = json.loads(data)
            action = message.get("action")

            if action == "stop":
                logger.info(f"Session {session.session_id} received stop command")
                session.state = SessionState.CLOSING
            elif action == "ping":
                await self._send_event(websocket, "pong", {
                    "timestamp": message.get("timestamp"),
                })
            else:
                logger.warning(f"Unknown action: {action}")

        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in session {session.session_id}: {e}")

    async def _control_listener(
        self,
        session_id: str,
        websocket: Any,
        uds_client: UDSClient,
    ) -> None:
        """Listen for control packets from VisionIOProcessor and forward to client."""
        try:
            while session_id in self._sessions:
                control = await uds_client.recv_control(timeout=0.1)
                if control is not None:
                    await self._send_event(websocket, "control", {
                        "control_cmd": control.control_cmd,
                        "target_fps": control.target_fps,
                        "target_bitrate_kbps": control.target_bitrate_kbps,
                    })
                    logger.debug(
                        f"Control packet sent to {session_id}: "
                        f"cmd={control.control_cmd}"
                    )
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Control listener error for {session_id}: {e}")

    async def _cleanup_session(self, session_id: str) -> None:
        """Clean up session resources."""
        logger.info(f"Cleaning up session: {session_id}")

        # Cancel control listener
        if session_id in self._control_tasks:
            self._control_tasks[session_id].cancel()
            try:
                await self._control_tasks[session_id]
            except asyncio.CancelledError:
                pass
            del self._control_tasks[session_id]

        # Close UDS connection
        if session_id in self._uds_clients:
            await self._uds_clients[session_id].close()
            del self._uds_clients[session_id]

        # Update session state
        if session_id in self._sessions:
            self._sessions[session_id].state = SessionState.CLOSED
            del self._sessions[session_id]

    async def _send_event(
        self,
        websocket: Any,
        event_type: str,
        data: dict,
    ) -> None:
        """Send a JSON event to the client."""
        message = {"event": event_type, **data}
        json_str = json.dumps(message)

        # Support both aiohttp and Starlette WebSocket APIs
        if hasattr(websocket, "send_str"):
            # aiohttp
            await websocket.send_str(json_str)
        elif hasattr(websocket, "send_text"):
            # Starlette/FastAPI
            await websocket.send_text(json_str)
        else:
            # Generic fallback
            await websocket.send(json_str)

    async def _iter_messages(self, websocket: Any):
        """Iterate over incoming WebSocket messages.

        Supports both aiohttp and Starlette WebSocket APIs.
        """
        # aiohttp style
        if hasattr(websocket, "__aiter__"):
            async for msg in websocket:
                # aiohttp wraps messages
                if hasattr(msg, "data"):
                    yield msg.data
                else:
                    yield msg
        # Starlette style
        elif hasattr(websocket, "receive"):
            while True:
                try:
                    message = await websocket.receive()
                    if message["type"] == "websocket.disconnect":
                        break
                    if "bytes" in message:
                        yield message["bytes"]
                    elif "text" in message:
                        yield message["text"]
                except Exception:
                    break

    async def send_prediction(
        self,
        session_id: str,
        prediction: dict,
        websocket: Any,
    ) -> None:
        """Send a prediction event to the client.

        This is called by the VisionIOProcessor when inference completes.

        Args:
            session_id: Target session ID.
            prediction: Prediction data (logits, label, confidence, etc.).
            websocket: WebSocket connection.
        """
        if session_id in self._sessions:
            session = self._sessions[session_id]
            session.seq_sent += 1
            await self._send_event(websocket, "prediction", {
                "seq": session.seq_sent,
                **prediction,
            })

            if self.on_prediction:
                self.on_prediction(session_id, prediction)
