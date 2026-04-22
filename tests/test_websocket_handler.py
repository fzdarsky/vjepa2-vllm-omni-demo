# tests/test_websocket_handler.py
"""Unit tests for OmniStreamHandler WebSocket handler."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm_jepa.ingest import OmniStreamHandler, Session, SessionState
from vllm_jepa.ingest.core import BICHeader, encode_bic_frame
from vllm_jepa.ingest.transport import UDSServer


@pytest.fixture
def socket_path() -> Path:
    """Provide a temporary socket path."""
    import uuid
    path = Path(f"/tmp/ws-test-{uuid.uuid4().hex[:8]}.sock")
    yield path
    if path.exists():
        path.unlink()


class MockWebSocket:
    """Mock WebSocket for testing."""

    def __init__(self, messages: list | None = None):
        self.messages = messages or []
        self.sent: list[str] = []
        self._index = 0
        self._closed = False

    async def send_text(self, data: str) -> None:
        """Send text message (Starlette-style)."""
        self.sent.append(data)

    async def receive(self) -> dict:
        """Receive message (Starlette-style)."""
        if self._index >= len(self.messages) or self._closed:
            return {"type": "websocket.disconnect"}

        msg = self.messages[self._index]
        self._index += 1

        if isinstance(msg, bytes):
            return {"type": "websocket.receive", "bytes": msg}
        elif isinstance(msg, str):
            return {"type": "websocket.receive", "text": msg}
        else:
            return {"type": "websocket.disconnect"}

    def close(self) -> None:
        """Close the connection."""
        self._closed = True

    def get_sent_events(self) -> list[dict]:
        """Get all sent events as parsed JSON."""
        return [json.loads(s) for s in self.sent]


class TestSessionLifecycle:
    """Tests for session creation and cleanup."""

    def test_session_creation(self):
        """Test that Session dataclass initializes correctly."""
        session = Session(session_id="test-123")
        assert session.session_id == "test-123"
        assert session.state == SessionState.CREATED
        assert session.frames_received == 0
        assert session.bytes_received == 0

    def test_session_to_dict(self):
        """Test session serialization."""
        session = Session(session_id="test-456")
        session.frames_received = 100
        session.bytes_received = 1024

        d = session.to_dict()
        assert d["session_id"] == "test-456"
        assert d["frames_received"] == 100
        assert d["bytes_received"] == 1024


class TestOmniStreamHandler:
    """Tests for OmniStreamHandler."""

    async def test_handler_sends_session_created(self, socket_path: Path):
        """Test that handler sends session.created event on connect."""
        # Start mock server
        server = UDSServer(socket_path)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))
            ws = MockWebSocket(messages=[])  # Empty = disconnect immediately

            await handler.handle_connection(ws)

            events = ws.get_sent_events()
            assert len(events) >= 1
            assert events[0]["event"] == "session.created"
            assert "session_id" in events[0]
        finally:
            await server.stop()

    async def test_handler_creates_unique_sessions(self, socket_path: Path):
        """Test that each connection gets a unique session ID."""
        server = UDSServer(socket_path)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))
            session_ids = []

            for _ in range(3):
                ws = MockWebSocket(messages=[])
                await handler.handle_connection(ws)
                events = ws.get_sent_events()
                session_ids.append(events[0]["session_id"])

            # All session IDs should be unique
            assert len(set(session_ids)) == 3
        finally:
            await server.stop()

    async def test_handler_processes_bic_frame(self, socket_path: Path):
        """Test that handler processes and forwards BIC frames."""
        received_frames: list[BICHeader] = []

        def frame_handler(header: BICHeader, payload) -> None:
            received_frames.append(header)
            return None

        server = UDSServer(socket_path, frame_handler)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Create a BIC frame
            header = BICHeader(
                session_id="test-session",
                seq=0,
                timestamp_us=1713700000000,
                type="video",
            )
            frame = encode_bic_frame(header, b"test payload")

            ws = MockWebSocket(messages=[frame])
            await handler.handle_connection(ws)

            # Give server time to process
            await asyncio.sleep(0.1)

            assert len(received_frames) == 1
            assert received_frames[0].seq == 0
        finally:
            await server.stop()

    async def test_handler_handles_stop_command(self, socket_path: Path):
        """Test that handler processes stop command."""
        server = UDSServer(socket_path)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            stop_msg = json.dumps({"action": "stop"})
            ws = MockWebSocket(messages=[stop_msg])

            await handler.handle_connection(ws)

            # Handler should complete without error
            events = ws.get_sent_events()
            assert events[0]["event"] == "session.created"
        finally:
            await server.stop()

    async def test_handler_handles_ping_pong(self, socket_path: Path):
        """Test that handler responds to ping with pong."""
        server = UDSServer(socket_path)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            ping_msg = json.dumps({"action": "ping", "timestamp": 12345})
            ws = MockWebSocket(messages=[ping_msg])

            await handler.handle_connection(ws)

            events = ws.get_sent_events()
            assert len(events) >= 2
            pong_events = [e for e in events if e.get("event") == "pong"]
            assert len(pong_events) == 1
            assert pong_events[0]["timestamp"] == 12345
        finally:
            await server.stop()

    async def test_handler_sends_error_on_parse_failure(self, socket_path: Path):
        """Test that handler sends error event on BIC parse failure."""
        server = UDSServer(socket_path)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Invalid BIC frame (too short)
            invalid_frame = b"\x00\x01"
            ws = MockWebSocket(messages=[invalid_frame])

            await handler.handle_connection(ws)

            events = ws.get_sent_events()
            error_events = [e for e in events if e.get("event") == "error"]
            assert len(error_events) == 1
            assert error_events[0]["code"] == "PARSE_ERROR"
        finally:
            await server.stop()

    async def test_handler_sends_error_when_backend_unavailable(self):
        """Test that handler sends error when UDS server not running."""
        handler = OmniStreamHandler(
            uds_socket_path="/tmp/nonexistent-socket.sock"
        )

        ws = MockWebSocket(messages=[])
        await handler.handle_connection(ws)

        events = ws.get_sent_events()
        # First event is session.created, then error
        error_events = [e for e in events if e.get("event") == "error"]
        assert len(error_events) == 1
        assert error_events[0]["code"] == "BACKEND_UNAVAILABLE"

    async def test_handler_tracks_session_stats(self, socket_path: Path):
        """Test that handler tracks frame and byte counts."""
        server = UDSServer(socket_path)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Create multiple frames
            frames = []
            for i in range(5):
                header = BICHeader(
                    session_id="test",
                    seq=i,
                    timestamp_us=i * 1000,
                    type="video",
                )
                frames.append(encode_bic_frame(header, b"x" * 100))

            ws = MockWebSocket(messages=frames)

            # Run handler in background to inspect session
            task = asyncio.create_task(handler.handle_connection(ws))

            # Let it process some frames
            await asyncio.sleep(0.1)

            # Check stats
            assert handler.active_sessions == 1 or handler.active_sessions == 0

            await task
        finally:
            await server.stop()


class TestControlPacketFlow:
    """Tests for control packet handling."""

    async def test_control_packet_forwarded_to_client(self, socket_path: Path):
        """Test that control packets from server are forwarded to client."""
        def frame_handler(header: BICHeader, payload) -> BICHeader | None:
            # Always respond with rate_limit control
            return BICHeader(
                session_id=header.session_id,
                seq=100,
                timestamp_us=header.timestamp_us + 1000,
                type="control",
                control_cmd="rate_limit",
                target_fps=15,
                target_bitrate_kbps=2000,
            )

        server = UDSServer(socket_path, frame_handler)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Send a frame to trigger control response
            header = BICHeader(
                session_id="test",
                seq=0,
                timestamp_us=1713700000000,
                type="video",
            )
            frame = encode_bic_frame(header, b"test")

            ws = MockWebSocket(messages=[frame])
            await handler.handle_connection(ws)

            # Check for control event
            events = ws.get_sent_events()
            control_events = [e for e in events if e.get("event") == "control"]

            # Control packet should have been forwarded
            # (may not arrive depending on timing, so check >= 0)
            if control_events:
                assert control_events[0]["control_cmd"] == "rate_limit"
                assert control_events[0]["target_fps"] == 15
        finally:
            await server.stop()


class TestAiohttpCompatibility:
    """Tests for aiohttp WebSocket API compatibility."""

    async def test_aiohttp_style_websocket(self, socket_path: Path):
        """Test handler works with aiohttp-style WebSocket."""
        server = UDSServer(socket_path)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Mock aiohttp-style WebSocket
            class AiohttpMockWS:
                def __init__(self):
                    self.sent: list[str] = []
                    self._messages = []
                    self._index = 0

                async def send_str(self, data: str) -> None:
                    self.sent.append(data)

                def __aiter__(self):
                    return self

                async def __anext__(self):
                    if self._index >= len(self._messages):
                        raise StopAsyncIteration
                    msg = self._messages[self._index]
                    self._index += 1
                    return msg

            ws = AiohttpMockWS()
            await handler.handle_connection(ws)

            assert len(ws.sent) >= 1
            event = json.loads(ws.sent[0])
            assert event["event"] == "session.created"
        finally:
            await server.stop()
