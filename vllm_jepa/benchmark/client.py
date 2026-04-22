# vllm_jepa/benchmark/client.py
"""WebSocket client for streaming BIC frames in benchmarks.

Provides tooling for streaming video to /v1/omni/streams endpoint
and collecting JWMSP metrics for L_comp measurement.
"""
from __future__ import annotations

import asyncio
import json
import logging
import struct
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

logger = logging.getLogger(__name__)

# Optional imports for real video decoding
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


@dataclass
class StreamResult:
    """Result from a single video stream benchmark."""
    session_id: str
    num_frames_sent: int
    num_predictions: int
    start_time_ns: int
    end_time_ns: int
    predictions: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def total_time_ms(self) -> float:
        """Total streaming time in milliseconds."""
        return (self.end_time_ns - self.start_time_ns) / 1_000_000

    @property
    def fps(self) -> float:
        """Frames per second achieved."""
        if self.total_time_ms == 0:
            return 0.0
        return self.num_frames_sent / (self.total_time_ms / 1000)


class BICBenchmarkClient:
    """WebSocket client for BIC frame streaming benchmarks.

    Streams video frames to /v1/omni/streams and collects predictions
    for JWMSP latency measurement.

    Usage:
        async with BICBenchmarkClient("ws://localhost:8000") as client:
            result = await client.stream_video("test.mp4")
            print(f"L_comp estimate: {result.total_time_ms:.1f}ms")
    """

    def __init__(
        self,
        endpoint: str,
        sensor_id: str = "benchmark_cam",
        encoding: str = "raw",
    ):
        """Initialize benchmark client.

        Args:
            endpoint: WebSocket endpoint (e.g., "ws://localhost:8000/v1/omni/streams")
            sensor_id: Sensor identifier for BIC frames.
            encoding: Frame encoding ("raw", "h264", "hevc").
        """
        self.endpoint = endpoint
        self.sensor_id = sensor_id
        self.encoding = encoding
        self._ws = None
        self._session_id: str | None = None

    async def __aenter__(self) -> BICBenchmarkClient:
        """Connect to WebSocket endpoint."""
        try:
            import websockets
        except ImportError:
            raise ImportError("websockets required: pip install websockets")

        self._ws = await websockets.connect(self.endpoint)

        # Wait for session.created event
        msg = await self._ws.recv()
        event = json.loads(msg)
        if event.get("event") != "session.created":
            raise RuntimeError(f"Expected session.created, got: {event}")

        self._session_id = event["session_id"]
        logger.info(f"Connected to {self.endpoint}, session={self._session_id}")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Close WebSocket connection."""
        if self._ws:
            await self._ws.close()
            self._ws = None

    def _encode_bic_frame(
        self,
        seq: int,
        timestamp_us: int,
        payload: bytes,
        frame_type: str = "video",
    ) -> bytes:
        """Encode a BIC frame with header and payload.

        Args:
            seq: Sequence number.
            timestamp_us: Timestamp in microseconds.
            payload: Binary payload (raw frame data).
            frame_type: Packet type ("video", "action", etc.).

        Returns:
            BIC-encoded frame bytes.
        """
        header = {
            "session_id": self._session_id,
            "seq": seq,
            "timestamp_us": timestamp_us,
            "type": frame_type,
            "sensor_id": self.sensor_id,
            "encoding": self.encoding,
            "modality": "vision",
        }
        header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
        header_len = struct.pack("<I", len(header_json))
        return header_len + header_json + payload

    async def stream_synthetic(
        self,
        num_frames: int = 16,
        frame_size: tuple[int, int, int] = (3, 256, 256),
        fps: float = 30.0,
        collect_predictions: bool = True,
    ) -> StreamResult:
        """Stream synthetic frames for benchmarking.

        Args:
            num_frames: Number of frames to stream.
            frame_size: Frame dimensions (C, H, W).
            fps: Target framerate for timing.
            collect_predictions: Whether to wait for predictions.

        Returns:
            StreamResult with timing and predictions.
        """
        if not self._ws or not self._session_id:
            raise RuntimeError("Not connected. Use 'async with' context manager.")

        if not HAS_NUMPY:
            raise ImportError("numpy required for synthetic frames")

        result = StreamResult(
            session_id=self._session_id,
            num_frames_sent=0,
            num_predictions=0,
            start_time_ns=time.perf_counter_ns(),
            end_time_ns=0,
        )

        frame_interval = 1.0 / fps
        c, h, w = frame_size

        # Stream frames
        for seq in range(num_frames):
            # Generate random frame
            frame = np.random.randint(0, 256, (c, h, w), dtype=np.uint8)
            payload = frame.tobytes()

            timestamp_us = int(seq * frame_interval * 1_000_000)
            bic_frame = self._encode_bic_frame(seq, timestamp_us, payload)

            await self._ws.send(bic_frame)
            result.num_frames_sent += 1

            # Pace frames to simulate real-time
            if seq < num_frames - 1:
                await asyncio.sleep(frame_interval * 0.1)  # 10% of real-time for speed

        # Send stop signal
        await self._ws.send(json.dumps({"action": "stop"}))

        # Collect predictions
        if collect_predictions:
            try:
                async for msg in self._receive_until_done():
                    if isinstance(msg, dict):
                        if msg.get("event") == "prediction":
                            result.predictions.append(msg)
                            result.num_predictions += 1
                        elif msg.get("event") == "error":
                            result.errors.append(msg.get("message", "Unknown error"))
            except asyncio.TimeoutError:
                logger.warning("Timeout waiting for predictions")

        result.end_time_ns = time.perf_counter_ns()
        return result

    async def stream_video(
        self,
        video_path: str | Path,
        target_size: tuple[int, int] = (256, 256),
        max_frames: int | None = None,
        collect_predictions: bool = True,
    ) -> StreamResult:
        """Stream video file for benchmarking.

        Args:
            video_path: Path to video file.
            target_size: Target frame size (H, W).
            max_frames: Maximum frames to stream (None = all).
            collect_predictions: Whether to wait for predictions.

        Returns:
            StreamResult with timing and predictions.
        """
        if not self._ws or not self._session_id:
            raise RuntimeError("Not connected. Use 'async with' context manager.")

        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        result = StreamResult(
            session_id=self._session_id,
            num_frames_sent=0,
            num_predictions=0,
            start_time_ns=time.perf_counter_ns(),
            end_time_ns=0,
        )

        # Stream frames from video
        async for seq, timestamp_us, payload in self._read_video_frames(
            video_path, target_size, max_frames
        ):
            bic_frame = self._encode_bic_frame(seq, timestamp_us, payload)
            await self._ws.send(bic_frame)
            result.num_frames_sent += 1

        # Send stop signal
        await self._ws.send(json.dumps({"action": "stop"}))

        # Collect predictions
        if collect_predictions:
            try:
                async for msg in self._receive_until_done():
                    if isinstance(msg, dict):
                        if msg.get("event") == "prediction":
                            result.predictions.append(msg)
                            result.num_predictions += 1
                        elif msg.get("event") == "error":
                            result.errors.append(msg.get("message", "Unknown error"))
            except asyncio.TimeoutError:
                logger.warning("Timeout waiting for predictions")

        result.end_time_ns = time.perf_counter_ns()
        return result

    async def _read_video_frames(
        self,
        video_path: Path,
        target_size: tuple[int, int],
        max_frames: int | None,
    ) -> AsyncIterator[tuple[int, int, bytes]]:
        """Read frames from video file using FFmpeg.

        Args:
            video_path: Path to video file.
            target_size: Target frame size (H, W).
            max_frames: Maximum frames to yield.

        Yields:
            (seq, timestamp_us, payload) tuples.
        """
        import subprocess

        h, w = target_size

        # FFmpeg command to extract raw RGB frames
        cmd = [
            "ffmpeg",
            "-i", str(video_path),
            "-vf", f"scale={w}:{h}",
            "-pix_fmt", "rgb24",
            "-f", "rawvideo",
            "-",
        ]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )

        frame_size = w * h * 3
        seq = 0
        fps = 30.0  # Assume 30fps if not detected

        try:
            while True:
                if max_frames is not None and seq >= max_frames:
                    break

                data = await proc.stdout.read(frame_size)
                if len(data) < frame_size:
                    break

                timestamp_us = int(seq * (1_000_000 / fps))
                yield (seq, timestamp_us, data)
                seq += 1
        finally:
            proc.terminate()
            await proc.wait()

    async def _receive_until_done(
        self,
        timeout: float = 5.0,
    ) -> AsyncIterator[dict[str, Any]]:
        """Receive messages until session ends or timeout.

        Args:
            timeout: Maximum time to wait for messages.

        Yields:
            Parsed JSON messages.
        """
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break

            try:
                msg = await asyncio.wait_for(
                    self._ws.recv(),
                    timeout=min(remaining, 1.0),
                )
                if isinstance(msg, str):
                    data = json.loads(msg)
                    yield data
                    if data.get("event") == "session.ended":
                        break
            except asyncio.TimeoutError:
                continue

    async def ping(self) -> float:
        """Measure round-trip latency to endpoint.

        Returns:
            Round-trip time in milliseconds.
        """
        if not self._ws:
            raise RuntimeError("Not connected")

        start = time.perf_counter_ns()
        pong = await self._ws.ping()
        await pong
        end = time.perf_counter_ns()

        return (end - start) / 1_000_000
