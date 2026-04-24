# tests/test_frame_buffer.py
"""Tests for FrameBuffer and ActionBuffer."""
import pytest
import torch
from vllm_jepa.io_processor.frame_buffer import FrameBuffer, ActionBuffer


class TestFrameBuffer:
    """Tests for FrameBuffer with NTP-aware stride handling."""

    def test_init_defaults(self):
        buffer = FrameBuffer()
        assert buffer.num_frames == 16
        assert buffer.stride == 8

    def test_not_ready_insufficient(self):
        buffer = FrameBuffer(num_frames=16)
        for _ in range(15):
            buffer.add_frame(torch.randn(3, 224, 224))
        assert buffer.ready() is False

    def test_ready_sufficient(self):
        buffer = FrameBuffer(num_frames=16)
        for _ in range(16):
            buffer.add_frame(torch.randn(3, 224, 224))
        assert buffer.ready() is True

    def test_consume_shape(self):
        buffer = FrameBuffer(num_frames=16)
        for _ in range(16):
            buffer.add_frame(torch.randn(3, 224, 224))
        clip, actions = buffer.consume()
        assert clip.shape == (16, 3, 224, 224)
        assert actions is None  # No ActionBuffer attached

    def test_consume_advances(self):
        buffer = FrameBuffer(num_frames=16, stride=8)
        for _ in range(16):
            buffer.add_frame(torch.randn(3, 224, 224))
        buffer.consume()
        assert buffer.frame_count == 8

    def test_flush_pads(self):
        buffer = FrameBuffer(num_frames=16)
        for _ in range(10):
            buffer.add_frame(torch.randn(3, 224, 224))
        clip, actions = buffer.flush()
        assert clip.shape == (16, 3, 224, 224)

    def test_flush_empty(self):
        buffer = FrameBuffer()
        clip, actions = buffer.flush()
        assert clip is None
        assert actions is None

    def test_add_frame_with_timestamp(self):
        """Test adding frames with NTP timestamps."""
        buffer = FrameBuffer(num_frames=4)
        for i in range(4):
            buffer.add_frame(
                torch.randn(3, 64, 64),
                pts_ns=i * 33_333_333,  # ~30fps timestamps
            )
        assert buffer.ready()
        assert len(buffer.timestamps) == 4

    def test_timestamps_preserved(self):
        """Test that timestamps are preserved correctly."""
        buffer = FrameBuffer(num_frames=4)
        timestamps = [100_000_000, 133_333_333, 166_666_666, 200_000_000]
        for ts in timestamps:
            buffer.add_frame(torch.randn(3, 64, 64), pts_ns=ts)

        assert buffer.timestamps == timestamps

    def test_clear(self):
        """Test clearing the buffer."""
        buffer = FrameBuffer(num_frames=4)
        for _ in range(4):
            buffer.add_frame(torch.randn(3, 64, 64))
        buffer.clear()
        assert buffer.frame_count == 0
        assert not buffer.ready()


class TestActionBuffer:
    """Tests for ActionBuffer with timestamp-based lookup."""

    def test_add_and_size(self):
        buffer = ActionBuffer(capacity=100)
        for i in range(10):
            buffer.add(i * 1_000_000, torch.randn(7))
        assert buffer.size == 10

    def test_capacity_limit(self):
        buffer = ActionBuffer(capacity=5)
        for i in range(10):
            buffer.add(i * 1_000_000, torch.randn(7))
        assert buffer.size == 5  # Only last 5 kept

    def test_get_for_frames_exact(self):
        """Test action lookup with exact timestamp matches."""
        buffer = ActionBuffer()
        actions = [torch.randn(7) for _ in range(3)]
        timestamps = [100_000_000, 200_000_000, 300_000_000]

        for ts, action in zip(timestamps, actions):
            buffer.add(ts, action)

        # Query with exact timestamps
        result = buffer.get_for_frames(timestamps)
        assert result.shape == (3, 7)

        # Verify values match
        for i, (ts, expected) in enumerate(zip(timestamps, actions)):
            assert torch.allclose(result[i], expected)

    def test_get_for_frames_with_tolerance(self):
        """Test action lookup with timestamp tolerance."""
        buffer = ActionBuffer(tolerance_ns=5_000_000)  # 5ms tolerance
        action = torch.randn(7)
        buffer.add(100_000_000, action)  # 100ms

        # Query slightly off but within tolerance
        result = buffer.get_for_frames([102_000_000])  # 102ms, within 5ms
        assert result.shape == (1, 7)
        assert torch.allclose(result[0], action)

    def test_get_for_frames_outside_tolerance(self):
        """Test action lookup returns zeros when outside tolerance."""
        buffer = ActionBuffer(tolerance_ns=1_000_000)  # 1ms tolerance
        action = torch.randn(7)
        buffer.add(100_000_000, action)  # 100ms

        # Query far outside tolerance
        result = buffer.get_for_frames([200_000_000])  # 200ms
        assert result.shape == (1, 7)
        assert torch.allclose(result[0], torch.zeros(7))

    def test_clear(self):
        buffer = ActionBuffer()
        buffer.add(100_000_000, torch.randn(7))
        buffer.clear()
        assert buffer.size == 0

    def test_timestamps_property(self):
        buffer = ActionBuffer()
        timestamps = [100, 200, 300]
        for ts in timestamps:
            buffer.add(ts, torch.randn(7))
        assert buffer.timestamps == timestamps


class TestFrameBufferWithActions:
    """Tests for FrameBuffer with ActionBuffer integration."""

    def test_action_buffer_integration(self):
        """Test FrameBuffer with attached ActionBuffer."""
        frame_buffer = FrameBuffer(num_frames=4, stride=2)
        action_buffer = ActionBuffer()
        frame_buffer.set_action_buffer(action_buffer)

        # Add frames with action metadata
        for i in range(4):
            ts = i * 33_333_333
            frame_buffer.add_frame(
                torch.randn(3, 64, 64),
                pts_ns=ts,
                action_meta={"action": torch.randn(7)},
            )

        # Actions should be added to action buffer
        assert action_buffer.size == 4

        # Consume should return synchronized actions
        clip, actions = frame_buffer.consume()
        assert clip.shape == (4, 3, 64, 64)
        assert actions is not None
        assert actions.shape == (4, 7)

    def test_no_action_buffer_returns_none(self):
        """Test FrameBuffer without ActionBuffer returns None for actions."""
        buffer = FrameBuffer(num_frames=4, stride=2)
        for _ in range(4):
            buffer.add_frame(torch.randn(3, 64, 64))

        clip, actions = buffer.consume()
        assert clip is not None
        assert actions is None


# Legacy test functions for backward compatibility
def test_init_defaults():
    buffer = FrameBuffer()
    assert buffer.num_frames == 16
    assert buffer.stride == 8


def test_not_ready_insufficient():
    buffer = FrameBuffer(num_frames=16)
    for _ in range(15):
        buffer.add_frame(torch.randn(3, 224, 224))
    assert buffer.ready() is False


def test_ready_sufficient():
    buffer = FrameBuffer(num_frames=16)
    for _ in range(16):
        buffer.add_frame(torch.randn(3, 224, 224))
    assert buffer.ready() is True


def test_consume_shape():
    buffer = FrameBuffer(num_frames=16)
    for _ in range(16):
        buffer.add_frame(torch.randn(3, 224, 224))
    clip, _ = buffer.consume()
    assert clip.shape == (16, 3, 224, 224)


def test_consume_advances():
    buffer = FrameBuffer(num_frames=16, stride=8)
    for _ in range(16):
        buffer.add_frame(torch.randn(3, 224, 224))
    buffer.consume()
    assert buffer.frame_count == 8


def test_flush_pads():
    buffer = FrameBuffer(num_frames=16)
    for _ in range(10):
        buffer.add_frame(torch.randn(3, 224, 224))
    clip, _ = buffer.flush()
    assert clip.shape == (16, 3, 224, 224)


def test_flush_empty():
    buffer = FrameBuffer()
    clip, actions = buffer.flush()
    assert clip is None
