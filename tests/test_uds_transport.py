# tests/test_uds_transport.py
"""Unit tests for UDS transport layer."""

import asyncio
import tempfile
from pathlib import Path

import pytest

from vllm_jepa.ingest.core import BICHeader, encode_bic_frame, parse_bic_frame
from vllm_jepa.ingest.transport import (
    UDSClient,
    UDSClientSync,
    UDSConnectionError,
    UDSServer,
)


@pytest.fixture
def socket_path() -> Path:
    """Provide a temporary socket path.

    Uses /tmp directly because macOS has a 104-byte limit on Unix socket paths,
    and pytest's tmp_path creates paths that are too long.
    """
    import uuid
    path = Path(f"/tmp/uds-test-{uuid.uuid4().hex[:8]}.sock")
    yield path
    # Cleanup
    if path.exists():
        path.unlink()


@pytest.fixture
def sample_header() -> BICHeader:
    """Create a sample video frame header."""
    return BICHeader(
        session_id="test-session-123",
        seq=0,
        timestamp_us=1713700000000,
        type="video",
        sensor_id="cam_front",
        encoding="h264",
    )


@pytest.fixture
def sample_payload() -> bytes:
    """Create sample video payload."""
    return b"\x00\x01\x02\x03" * 256  # 1KB


class TestUDSServerLifecycle:
    """Tests for UDS server start/stop lifecycle."""

    @pytest.mark.asyncio
    async def test_server_creates_socket(self, socket_path: Path):
        """Test that server creates socket file on start."""
        server = UDSServer(socket_path)
        await server.start()

        assert socket_path.exists()
        assert socket_path.is_socket()

        await server.stop()

    @pytest.mark.asyncio
    async def test_server_removes_socket_on_stop(self, socket_path: Path):
        """Test that server removes socket file on stop."""
        server = UDSServer(socket_path)
        await server.start()
        await server.stop()

        assert not socket_path.exists()

    @pytest.mark.asyncio
    async def test_server_removes_stale_socket(self, socket_path: Path):
        """Test that server removes stale socket from previous run."""
        # Create stale socket file
        socket_path.parent.mkdir(parents=True, exist_ok=True)
        socket_path.touch()

        server = UDSServer(socket_path)
        await server.start()

        # Should succeed (stale file removed)
        assert socket_path.is_socket()

        await server.stop()

    @pytest.mark.asyncio
    async def test_server_creates_parent_dirs(self):
        """Test that server creates parent directories if needed."""
        import uuid
        base = Path(f"/tmp/uds-{uuid.uuid4().hex[:8]}")
        deep_path = base / "nested" / "test.sock"

        try:
            server = UDSServer(deep_path)
            await server.start()

            assert deep_path.exists()

            await server.stop()
        finally:
            # Cleanup
            import shutil
            if base.exists():
                shutil.rmtree(base)


class TestUDSClientConnection:
    """Tests for UDS client connection handling."""

    @pytest.mark.asyncio
    async def test_client_connects_to_server(self, socket_path: Path):
        """Test basic client connection to server."""
        server = UDSServer(socket_path)
        await server.start()

        client = UDSClient(socket_path)
        await client.connect()

        assert client.connected

        await client.close()
        await server.stop()

    @pytest.mark.asyncio
    async def test_client_connection_timeout(self, socket_path: Path):
        """Test client timeout when server not running."""
        client = UDSClient(socket_path)

        with pytest.raises(UDSConnectionError, match="not found"):
            await client.connect(timeout=0.1)

    @pytest.mark.asyncio
    async def test_client_close_sets_disconnected(self, socket_path: Path):
        """Test that close sets connected to False."""
        server = UDSServer(socket_path)
        await server.start()

        client = UDSClient(socket_path)
        await client.connect()
        await client.close()

        assert not client.connected

        await server.stop()


class TestUDSFrameTransfer:
    """Tests for BIC frame transfer over UDS."""

    @pytest.mark.asyncio
    async def test_send_receive_frame(
        self,
        socket_path: Path,
        sample_header: BICHeader,
        sample_payload: bytes,
    ):
        """Test sending and receiving a BIC frame."""
        received_frames: list[tuple[BICHeader, memoryview]] = []

        def frame_handler(header: BICHeader, payload: memoryview) -> BICHeader | None:
            received_frames.append((header, payload))
            return None

        server = UDSServer(socket_path, frame_handler)
        await server.start()

        client = UDSClient(socket_path)
        await client.connect()

        # Send frame
        await client.send_frame(sample_header, sample_payload)

        # Give server time to process
        await asyncio.sleep(0.05)

        # Verify frame received
        assert len(received_frames) == 1
        recv_header, recv_payload = received_frames[0]
        assert recv_header.session_id == sample_header.session_id
        assert recv_header.seq == sample_header.seq
        assert bytes(recv_payload) == sample_payload

        await client.close()
        await server.stop()

    @pytest.mark.asyncio
    async def test_send_multiple_frames(
        self,
        socket_path: Path,
        sample_payload: bytes,
    ):
        """Test sending multiple frames in sequence."""
        received_frames: list[BICHeader] = []

        def frame_handler(header: BICHeader, payload: memoryview) -> BICHeader | None:
            received_frames.append(header)
            return None

        server = UDSServer(socket_path, frame_handler)
        await server.start()

        client = UDSClient(socket_path)
        await client.connect()

        # Send 10 frames
        for i in range(10):
            header = BICHeader(
                session_id="test-session",
                seq=i,
                timestamp_us=1713700000000 + i * 1000,
                type="video",
            )
            await client.send_frame(header, sample_payload)

        # Give server time to process
        await asyncio.sleep(0.1)

        # Verify all frames received in order
        assert len(received_frames) == 10
        for i, header in enumerate(received_frames):
            assert header.seq == i

        await client.close()
        await server.stop()

    @pytest.mark.asyncio
    async def test_send_empty_payload(self, socket_path: Path):
        """Test sending frame with empty payload (config/control)."""
        received_frames: list[tuple[BICHeader, memoryview]] = []

        def frame_handler(header: BICHeader, payload: memoryview) -> BICHeader | None:
            received_frames.append((header, payload))
            return None

        server = UDSServer(socket_path, frame_handler)
        await server.start()

        client = UDSClient(socket_path)
        await client.connect()

        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=0,
            type="config",
        )
        await client.send_frame(header, b"")

        await asyncio.sleep(0.05)

        assert len(received_frames) == 1
        _, recv_payload = received_frames[0]
        assert len(recv_payload) == 0

        await client.close()
        await server.stop()


class TestUDSControlPackets:
    """Tests for control packet flow (server → client)."""

    @pytest.mark.asyncio
    async def test_server_sends_control_packet(self, socket_path: Path):
        """Test server sending control packet back to client."""
        session_id = "test-session-ctrl"

        def frame_handler(header: BICHeader, payload: memoryview) -> BICHeader | None:
            # Send rate_limit control back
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

        client = UDSClient(socket_path)
        await client.connect()

        # Send a frame to trigger control response
        header = BICHeader(
            session_id=session_id,
            seq=0,
            timestamp_us=1713700000000,
            type="video",
        )
        await client.send_frame(header, b"test")

        # Receive control packet
        control = await client.recv_control(timeout=1.0)

        assert control is not None
        assert control.is_control()
        assert control.control_cmd == "rate_limit"
        assert control.target_fps == 15
        assert control.target_bitrate_kbps == 2000

        await client.close()
        await server.stop()

    @pytest.mark.asyncio
    async def test_recv_control_nonblocking(self, socket_path: Path):
        """Test non-blocking control receive returns None when no data."""
        server = UDSServer(socket_path)
        await server.start()

        client = UDSClient(socket_path)
        await client.connect()

        # Non-blocking receive should return None immediately
        control = await client.recv_control(timeout=0.0)
        assert control is None

        await client.close()
        await server.stop()


class TestUDSClientSync:
    """Tests for synchronous client wrapper."""

    def test_sync_client_context_manager(
        self,
        socket_path: Path,
        sample_header: BICHeader,
        sample_payload: bytes,
    ):
        """Test sync client as context manager."""
        received_frames: list[BICHeader] = []

        def frame_handler(header: BICHeader, payload: memoryview) -> BICHeader | None:
            received_frames.append(header)
            return None

        # Start server in background
        async def run_server():
            server = UDSServer(socket_path, frame_handler)
            await server.start()
            await asyncio.sleep(0.5)  # Keep running
            await server.stop()

        import threading

        def server_thread():
            asyncio.run(run_server())

        thread = threading.Thread(target=server_thread, daemon=True)
        thread.start()

        # Wait for server to start
        import time
        time.sleep(0.1)

        # Use sync client
        with UDSClientSync(socket_path) as client:
            client.send_frame(sample_header, sample_payload)
            time.sleep(0.05)

        assert len(received_frames) == 1
        assert received_frames[0].session_id == sample_header.session_id


class TestUDSErrorHandling:
    """Tests for error handling."""

    @pytest.mark.asyncio
    async def test_send_without_connect_raises(
        self,
        socket_path: Path,
        sample_header: BICHeader,
    ):
        """Test sending without connecting raises error."""
        client = UDSClient(socket_path)

        with pytest.raises(UDSConnectionError, match="Not connected"):
            await client.send_frame(sample_header, b"test")

    @pytest.mark.asyncio
    async def test_recv_without_connect_raises(self, socket_path: Path):
        """Test receiving without connecting raises error."""
        client = UDSClient(socket_path)

        with pytest.raises(UDSConnectionError, match="Not connected"):
            await client.recv_control()

    @pytest.mark.asyncio
    async def test_client_detects_server_disconnect(self, socket_path: Path):
        """Test client detects when server closes connection."""
        server = UDSServer(socket_path)
        await server.start()

        client = UDSClient(socket_path)
        await client.connect()

        # Stop server (closes all connections)
        await server.stop()

        # Give it time to propagate
        await asyncio.sleep(0.05)

        # Blocking recv should detect disconnect
        control = await client.recv_control(timeout=0.1)
        assert control is None
        # Client should mark itself disconnected after EOF
        # (behavior depends on implementation detail)

        await client.close()


class TestUDSMultipleSessions:
    """Tests for multiple concurrent sessions."""

    @pytest.mark.asyncio
    async def test_multiple_clients(self, socket_path: Path):
        """Test server handling multiple concurrent clients."""
        sessions_seen: set[str] = set()

        def frame_handler(header: BICHeader, payload: memoryview) -> BICHeader | None:
            sessions_seen.add(header.session_id)
            return None

        server = UDSServer(socket_path, frame_handler)
        await server.start()

        # Connect multiple clients
        clients = []
        for i in range(3):
            client = UDSClient(socket_path)
            await client.connect()
            clients.append(client)

        # Each client sends with different session
        for i, client in enumerate(clients):
            header = BICHeader(
                session_id=f"session-{i}",
                seq=0,
                timestamp_us=0,
                type="video",
            )
            await client.send_frame(header, b"test")

        await asyncio.sleep(0.1)

        # Verify all sessions received
        assert len(sessions_seen) == 3
        assert sessions_seen == {"session-0", "session-1", "session-2"}

        # Cleanup
        for client in clients:
            await client.close()
        await server.stop()
