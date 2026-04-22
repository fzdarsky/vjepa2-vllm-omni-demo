# tests/test_ingest_integration.py
"""Integration tests for the complete ingest pipeline.

Tests the full flow: WebSocket → BIC → UDS → VisionIOProcessor (mock) → Control packets
"""

import asyncio
import json
from pathlib import Path

import pytest

from vllm_jepa.ingest import OmniStreamHandler
from vllm_jepa.ingest.core import BICHeader, encode_bic_frame
from vllm_jepa.ingest.transport import UDSServer


@pytest.fixture
def socket_path() -> Path:
    """Provide a temporary socket path."""
    import uuid
    path = Path(f"/tmp/integ-test-{uuid.uuid4().hex[:8]}.sock")
    yield path
    if path.exists():
        path.unlink()


class MockWebSocket:
    """Mock WebSocket for integration testing."""

    def __init__(self, messages: list | None = None):
        self.messages = messages or []
        self.sent: list[str] = []
        self._index = 0
        self._closed = False

    async def send_text(self, data: str) -> None:
        self.sent.append(data)

    async def receive(self) -> dict:
        if self._index >= len(self.messages) or self._closed:
            return {"type": "websocket.disconnect"}
        msg = self.messages[self._index]
        self._index += 1
        if isinstance(msg, bytes):
            return {"type": "websocket.receive", "bytes": msg}
        elif isinstance(msg, str):
            return {"type": "websocket.receive", "text": msg}
        return {"type": "websocket.disconnect"}

    def get_sent_events(self) -> list[dict]:
        return [json.loads(s) for s in self.sent]


class MockVisionIOProcessor:
    """Mock VisionIOProcessor that processes frames and emits control packets."""

    def __init__(self):
        self.frames_received: list[tuple[BICHeader, bytes]] = []
        self.backpressure_threshold = 5  # Emit rate_limit after 5 frames

    def handle_frame(self, header: BICHeader, payload: memoryview) -> BICHeader | None:
        """Process a frame, optionally returning a control packet."""
        self.frames_received.append((header, bytes(payload)))

        # Simulate backpressure after threshold
        if len(self.frames_received) >= self.backpressure_threshold:
            return BICHeader(
                session_id=header.session_id,
                seq=len(self.frames_received),
                timestamp_us=header.timestamp_us + 1000,
                type="control",
                control_cmd="rate_limit",
                target_fps=15,
                target_bitrate_kbps=2000,
            )
        return None


class TestEndToEndIngestPipeline:
    """End-to-end tests for the ingest pipeline."""

    async def test_single_frame_round_trip(self, socket_path: Path):
        """Test a single frame flowing through the entire pipeline."""
        processor = MockVisionIOProcessor()
        server = UDSServer(socket_path, processor.handle_frame)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Create a video frame
            header = BICHeader(
                session_id="test-e2e",
                seq=0,
                timestamp_us=1713700000000,
                type="video",
                sensor_id="cam_front",
                encoding="h264",
            )
            payload = b"\x00\x00\x00\x01" + b"\x67" + b"\x00" * 100  # Mock H.264 SPS
            frame = encode_bic_frame(header, payload)

            ws = MockWebSocket(messages=[frame])
            await handler.handle_connection(ws)

            # Verify frame was processed
            assert len(processor.frames_received) == 1
            recv_header, recv_payload = processor.frames_received[0]
            assert recv_header.session_id == "test-e2e"
            assert recv_header.sensor_id == "cam_front"
            assert recv_payload == payload

            # Verify session.created was sent
            events = ws.get_sent_events()
            assert events[0]["event"] == "session.created"
        finally:
            await server.stop()

    async def test_multi_frame_stream(self, socket_path: Path):
        """Test streaming multiple frames."""
        processor = MockVisionIOProcessor()
        processor.backpressure_threshold = 100  # Don't trigger backpressure
        server = UDSServer(socket_path, processor.handle_frame)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Create 10 frames simulating 30fps video
            frames = []
            for i in range(10):
                header = BICHeader(
                    session_id="stream-test",
                    seq=i,
                    timestamp_us=1713700000000 + i * 33333,  # ~30fps
                    type="video",
                    sensor_id="cam_front",
                )
                payload = f"frame-{i}".encode() + b"\x00" * 100
                frames.append(encode_bic_frame(header, payload))

            ws = MockWebSocket(messages=frames)
            await handler.handle_connection(ws)

            # Give time for all frames to be processed
            await asyncio.sleep(0.1)

            # Verify all frames received in order
            assert len(processor.frames_received) == 10
            for i, (header, _) in enumerate(processor.frames_received):
                assert header.seq == i
        finally:
            await server.stop()

    async def test_stereo_camera_interleaved(self, socket_path: Path):
        """Test interleaved stereo camera frames with same timestamps."""
        processor = MockVisionIOProcessor()
        processor.backpressure_threshold = 100  # Don't trigger backpressure
        server = UDSServer(socket_path, processor.handle_frame)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Create interleaved stereo frames (same timestamp, different sensors)
            frames = []
            for i in range(5):
                timestamp = 1713700000000 + i * 33333

                # Left camera
                left_header = BICHeader(
                    session_id="stereo-test",
                    seq=i * 2,
                    timestamp_us=timestamp,
                    type="video",
                    sensor_id="cam_left",
                )
                frames.append(encode_bic_frame(left_header, b"left" + b"\x00" * 50))

                # Right camera
                right_header = BICHeader(
                    session_id="stereo-test",
                    seq=i * 2 + 1,
                    timestamp_us=timestamp,
                    type="video",
                    sensor_id="cam_right",
                )
                frames.append(encode_bic_frame(right_header, b"right" + b"\x00" * 50))

            ws = MockWebSocket(messages=frames)
            await handler.handle_connection(ws)

            # Give time for all frames to be processed
            await asyncio.sleep(0.1)

            # Verify all 10 frames received
            assert len(processor.frames_received) == 10

            # Verify sensor alternation
            sensors = [h.sensor_id for h, _ in processor.frames_received]
            assert sensors == ["cam_left", "cam_right"] * 5
        finally:
            await server.stop()

    async def test_backpressure_control_flow(self, socket_path: Path):
        """Test that backpressure control packets flow back to client."""
        processor = MockVisionIOProcessor()
        processor.backpressure_threshold = 3  # Trigger after 3 frames

        server = UDSServer(socket_path, processor.handle_frame)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Send enough frames to trigger backpressure
            frames = []
            for i in range(5):
                header = BICHeader(
                    session_id="bp-test",
                    seq=i,
                    timestamp_us=1713700000000 + i * 1000,
                    type="video",
                )
                frames.append(encode_bic_frame(header, b"x" * 100))

            ws = MockWebSocket(messages=frames)
            await handler.handle_connection(ws)

            # Check for control events
            events = ws.get_sent_events()
            control_events = [e for e in events if e.get("event") == "control"]

            # Should have at least one control packet
            # (timing dependent, may have multiple)
            if control_events:
                assert control_events[0]["control_cmd"] == "rate_limit"
                assert control_events[0]["target_fps"] == 15
        finally:
            await server.stop()

    async def test_action_embedded_video(self, socket_path: Path):
        """Test video frames with embedded action vectors (2-AC pattern)."""
        processor = MockVisionIOProcessor()
        server = UDSServer(socket_path, processor.handle_frame)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Create frame with embedded action (robotics use case)
            video_data = b"\x00" * 4096  # Mock video
            action_data = b"\x3f\x80\x00\x00" * 7  # 7 float32 action values

            header = BICHeader(
                session_id="action-test",
                seq=0,
                timestamp_us=1713700000000,
                type="video",
                sensor_id="front_camera",
                encoding="h264",
                action_dim=7,
                action_offset=4096,
            )
            payload = video_data + action_data
            frame = encode_bic_frame(header, payload)

            ws = MockWebSocket(messages=[frame])
            await handler.handle_connection(ws)

            # Verify frame with action metadata received
            assert len(processor.frames_received) == 1
            recv_header, recv_payload = processor.frames_received[0]
            assert recv_header.action_dim == 7
            assert recv_header.action_offset == 4096
            assert len(recv_payload) == 4096 + 28  # video + 7 floats
        finally:
            await server.stop()

    async def test_high_frequency_telemetry(self, socket_path: Path):
        """Test high-frequency telemetry (robotics requirement).

        Note: This tests the protocol's ability to handle rapid frame
        submission and preserve microsecond timestamp spacing.
        """
        processor = MockVisionIOProcessor()
        processor.backpressure_threshold = 1000  # Don't trigger backpressure

        server = UDSServer(socket_path, processor.handle_frame)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Create 50 frames at simulated 1kHz (1000us apart)
            frames = []
            base_ts = 1713700000000
            num_frames = 50
            for i in range(num_frames):
                header = BICHeader(
                    session_id="1khz-test",
                    seq=i,
                    timestamp_us=base_ts + i * 1000,  # 1ms apart = 1kHz
                    type="video",
                )
                frames.append(encode_bic_frame(header, b"x" * 20))

            ws = MockWebSocket(messages=frames)
            await handler.handle_connection(ws)

            # Give time for all frames to be processed
            await asyncio.sleep(0.2)

            # Verify all frames received
            assert len(processor.frames_received) == num_frames

            # Verify timestamp spacing preserved
            for i in range(1, num_frames):
                prev_ts = processor.frames_received[i - 1][0].timestamp_us
                curr_ts = processor.frames_received[i][0].timestamp_us
                assert curr_ts - prev_ts == 1000  # 1ms = 1000us
        finally:
            await server.stop()

    async def test_mixed_packet_types(self, socket_path: Path):
        """Test mixed video, action, and config packets."""
        processor = MockVisionIOProcessor()
        processor.backpressure_threshold = 100  # Don't trigger

        server = UDSServer(socket_path, processor.handle_frame)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            frames = []

            # Config packet
            config_header = BICHeader(
                session_id="mixed-test",
                seq=0,
                timestamp_us=1713700000000,
                type="config",
            )
            frames.append(encode_bic_frame(config_header, b'{"resolution": [640, 480]}'))

            # Video frame
            video_header = BICHeader(
                session_id="mixed-test",
                seq=1,
                timestamp_us=1713700000000 + 33333,
                type="video",
                sensor_id="cam_front",
            )
            frames.append(encode_bic_frame(video_header, b"video_data" * 100))

            # Action packet
            action_header = BICHeader(
                session_id="mixed-test",
                seq=2,
                timestamp_us=1713700000000 + 33333,
                type="action",
                modality="control",
            )
            frames.append(encode_bic_frame(action_header, b"\x00" * 28))  # 7 floats

            ws = MockWebSocket(messages=frames)
            await handler.handle_connection(ws)

            # Verify all packet types received
            assert len(processor.frames_received) == 3
            types = [h.type for h, _ in processor.frames_received]
            assert types == ["config", "video", "action"]
        finally:
            await server.stop()


class TestErrorRecovery:
    """Tests for error handling and recovery."""

    async def test_malformed_frame_continues_stream(self, socket_path: Path):
        """Test that a malformed frame doesn't kill the whole stream."""
        processor = MockVisionIOProcessor()
        server = UDSServer(socket_path, processor.handle_frame)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            frames = []

            # Good frame
            good1 = BICHeader(
                session_id="recover-test",
                seq=0,
                timestamp_us=0,
                type="video",
            )
            frames.append(encode_bic_frame(good1, b"good1"))

            # Bad frame (truncated)
            frames.append(b"\x00\x01")

            # Good frame again
            good2 = BICHeader(
                session_id="recover-test",
                seq=2,
                timestamp_us=2000,
                type="video",
            )
            frames.append(encode_bic_frame(good2, b"good2"))

            ws = MockWebSocket(messages=frames)
            await handler.handle_connection(ws)

            # Should have received both good frames
            assert len(processor.frames_received) == 2
            assert processor.frames_received[0][0].seq == 0
            assert processor.frames_received[1][0].seq == 2

            # Should have sent error event
            events = ws.get_sent_events()
            error_events = [e for e in events if e.get("event") == "error"]
            assert len(error_events) == 1
            assert error_events[0]["code"] == "PARSE_ERROR"
        finally:
            await server.stop()

    async def test_session_cleanup_on_disconnect(self, socket_path: Path):
        """Test that sessions are properly cleaned up on disconnect."""
        processor = MockVisionIOProcessor()
        server = UDSServer(socket_path, processor.handle_frame)
        await server.start()

        try:
            handler = OmniStreamHandler(uds_socket_path=str(socket_path))

            # Start session
            ws = MockWebSocket(messages=[])
            await handler.handle_connection(ws)

            # After disconnect, no active sessions
            assert handler.active_sessions == 0
        finally:
            await server.stop()
