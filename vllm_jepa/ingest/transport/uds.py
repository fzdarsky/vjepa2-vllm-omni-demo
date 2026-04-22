# vllm_jepa/ingest/transport/uds.py
"""Unix Domain Socket transport for Gateway ↔ VisionIOProcessor IPC.

Phase A transport: Simple UDS with length-prefixed framing.
If profiling shows input_decode > 5ms, promote to SHM (Phase B).

The transport handles bidirectional BIC frame exchange:
- Gateway → VisionIOProcessor: video/audio/action frames
- VisionIOProcessor → Gateway: control packets (backpressure)
"""
from __future__ import annotations

import asyncio
import logging
import os
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from vllm_jepa.ingest.core import BICHeader, parse_bic_frame, encode_bic_frame

if TYPE_CHECKING:
    from asyncio import StreamReader, StreamWriter

logger = logging.getLogger(__name__)

# Default socket path
DEFAULT_SOCKET_PATH = "/run/vllm-jepa/ingest.sock"

# Frame length prefix size (uint32 LE)
FRAME_LEN_SIZE = 4

# Maximum frame size (16MB - should be enough for any video chunk)
MAX_FRAME_SIZE = 16 * 1024 * 1024


class UDSTransportError(Exception):
    """Base exception for UDS transport errors."""
    pass


class UDSConnectionError(UDSTransportError):
    """Connection-related errors."""
    pass


class UDSFrameError(UDSTransportError):
    """Frame parsing/sending errors."""
    pass


async def _read_frame(reader: StreamReader) -> bytes:
    """Read a length-prefixed frame from the stream.

    Frame format: [4-byte LE length][payload]
    """
    # Read length prefix
    len_data = await reader.readexactly(FRAME_LEN_SIZE)
    frame_len = struct.unpack("<I", len_data)[0]

    if frame_len > MAX_FRAME_SIZE:
        raise UDSFrameError(f"Frame too large: {frame_len} > {MAX_FRAME_SIZE}")

    # Read frame payload
    frame_data = await reader.readexactly(frame_len)
    return frame_data


async def _write_frame(writer: StreamWriter, data: bytes) -> None:
    """Write a length-prefixed frame to the stream."""
    if len(data) > MAX_FRAME_SIZE:
        raise UDSFrameError(f"Frame too large: {len(data)} > {MAX_FRAME_SIZE}")

    # Write length prefix + data
    len_prefix = struct.pack("<I", len(data))
    writer.write(len_prefix + data)
    await writer.drain()


class UDSServer:
    """UDS server for VisionIOProcessor to receive BIC frames.

    Usage:
        async def handle_frame(header: BICHeader, payload: memoryview) -> BICHeader | None:
            # Process frame, return control packet if needed
            ...

        server = UDSServer(socket_path, handle_frame)
        await server.start()
        # ... server runs ...
        await server.stop()
    """

    def __init__(
        self,
        socket_path: str | Path = DEFAULT_SOCKET_PATH,
        frame_handler: Callable[[BICHeader, memoryview], BICHeader | None] | None = None,
    ):
        self.socket_path = Path(socket_path)
        self.frame_handler = frame_handler
        self._server: asyncio.Server | None = None
        self._clients: dict[str, StreamWriter] = {}  # session_id -> writer

    async def start(self) -> None:
        """Start the UDS server."""
        # Ensure parent directory exists
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)

        # Remove stale socket file
        if self.socket_path.exists():
            self.socket_path.unlink()

        self._server = await asyncio.start_unix_server(
            self._handle_client,
            path=str(self.socket_path),
        )

        # Set socket permissions (readable/writable by all)
        os.chmod(self.socket_path, 0o666)

        logger.info(f"UDS server listening on {self.socket_path}")

    async def stop(self) -> None:
        """Stop the UDS server."""
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

        # Close all client connections
        for writer in self._clients.values():
            writer.close()
            await writer.wait_closed()
        self._clients.clear()

        # Remove socket file
        if self.socket_path.exists():
            self.socket_path.unlink()

        logger.info("UDS server stopped")

    async def _handle_client(
        self,
        reader: StreamReader,
        writer: StreamWriter,
    ) -> None:
        """Handle a connected client (Gateway)."""
        session_id: str | None = None

        try:
            while True:
                # Read BIC frame
                try:
                    frame_data = await _read_frame(reader)
                except asyncio.IncompleteReadError:
                    # Client disconnected
                    break

                # Parse BIC frame
                header, payload = parse_bic_frame(frame_data)

                # Track session
                if session_id is None:
                    session_id = header.session_id
                    self._clients[session_id] = writer
                    logger.debug(f"New session: {session_id}")

                # Handle frame
                if self.frame_handler:
                    control = self.frame_handler(header, payload)

                    # Send control packet back if needed
                    if control is not None:
                        await self.send_control(session_id, control)

        except UDSTransportError as e:
            logger.error(f"Transport error for session {session_id}: {e}")
        except Exception as e:
            logger.exception(f"Unexpected error for session {session_id}: {e}")
        finally:
            # Cleanup
            if session_id and session_id in self._clients:
                del self._clients[session_id]
            writer.close()
            await writer.wait_closed()
            logger.debug(f"Session closed: {session_id}")

    async def send_control(self, session_id: str, header: BICHeader) -> None:
        """Send a control packet back to the Gateway."""
        if session_id not in self._clients:
            logger.warning(f"Cannot send control: session {session_id} not found")
            return

        writer = self._clients[session_id]
        frame = encode_bic_frame(header, b"")  # Control packets have no payload
        await _write_frame(writer, frame)


class UDSClient:
    """UDS client for Gateway to send BIC frames to VisionIOProcessor.

    Usage:
        client = UDSClient(socket_path)
        await client.connect()

        # Send frames
        await client.send_frame(header, payload)

        # Receive control packets (non-blocking)
        control = await client.recv_control()

        await client.close()
    """

    def __init__(self, socket_path: str | Path = DEFAULT_SOCKET_PATH):
        self.socket_path = Path(socket_path)
        self._reader: StreamReader | None = None
        self._writer: StreamWriter | None = None
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    async def connect(self, timeout: float = 5.0) -> None:
        """Connect to the UDS server."""
        try:
            self._reader, self._writer = await asyncio.wait_for(
                asyncio.open_unix_connection(str(self.socket_path)),
                timeout=timeout,
            )
            self._connected = True
            logger.debug(f"Connected to {self.socket_path}")
        except FileNotFoundError:
            raise UDSConnectionError(f"Socket not found: {self.socket_path}")
        except asyncio.TimeoutError:
            raise UDSConnectionError(f"Connection timeout: {self.socket_path}")
        except OSError as e:
            raise UDSConnectionError(f"Connection failed: {e}")

    async def close(self) -> None:
        """Close the connection."""
        if self._writer:
            self._writer.close()
            await self._writer.wait_closed()
        self._reader = None
        self._writer = None
        self._connected = False
        logger.debug("Connection closed")

    async def send_frame(self, header: BICHeader, payload: bytes | memoryview) -> None:
        """Send a BIC frame to the server."""
        if not self._connected or not self._writer:
            raise UDSConnectionError("Not connected")

        frame = encode_bic_frame(header, bytes(payload) if isinstance(payload, memoryview) else payload)
        await _write_frame(self._writer, frame)

    async def recv_control(self, timeout: float | None = 0.0) -> BICHeader | None:
        """Receive a control packet from the server (non-blocking by default).

        Args:
            timeout: Timeout in seconds. 0 = non-blocking, None = blocking.

        Returns:
            BICHeader if control packet received, None if no data available.
        """
        if not self._connected or not self._reader:
            raise UDSConnectionError("Not connected")

        try:
            if timeout == 0.0:
                # Non-blocking check
                if self._reader.at_eof():
                    return None
                # Try to read without blocking - use a very short timeout
                frame_data = await asyncio.wait_for(
                    _read_frame(self._reader),
                    timeout=0.001,
                )
            elif timeout is None:
                # Blocking read
                frame_data = await _read_frame(self._reader)
            else:
                # Timeout read
                frame_data = await asyncio.wait_for(
                    _read_frame(self._reader),
                    timeout=timeout,
                )

            header, _ = parse_bic_frame(frame_data)
            return header

        except asyncio.TimeoutError:
            return None
        except asyncio.IncompleteReadError:
            # Server closed connection
            self._connected = False
            return None


class UDSClientSync:
    """Synchronous wrapper for UDSClient (for non-async contexts).

    Usage:
        client = UDSClientSync(socket_path)
        client.connect()
        client.send_frame(header, payload)
        client.close()
    """

    def __init__(self, socket_path: str | Path = DEFAULT_SOCKET_PATH):
        self.socket_path = socket_path
        self._client: UDSClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def connect(self, timeout: float = 5.0) -> None:
        """Connect to the UDS server."""
        self._loop = asyncio.new_event_loop()
        self._client = UDSClient(self.socket_path)
        self._loop.run_until_complete(self._client.connect(timeout))

    def close(self) -> None:
        """Close the connection."""
        if self._client and self._loop:
            self._loop.run_until_complete(self._client.close())
        if self._loop:
            self._loop.close()
        self._client = None
        self._loop = None

    def send_frame(self, header: BICHeader, payload: bytes | memoryview) -> None:
        """Send a BIC frame."""
        if not self._client or not self._loop:
            raise UDSConnectionError("Not connected")
        self._loop.run_until_complete(self._client.send_frame(header, payload))

    def recv_control(self, timeout: float | None = 0.0) -> BICHeader | None:
        """Receive a control packet."""
        if not self._client or not self._loop:
            raise UDSConnectionError("Not connected")
        return self._loop.run_until_complete(self._client.recv_control(timeout))

    def __enter__(self) -> UDSClientSync:
        self.connect()
        return self

    def __exit__(self, *args) -> None:
        self.close()
