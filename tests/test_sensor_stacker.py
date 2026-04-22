# tests/test_sensor_stacker.py
"""Unit tests for SensorStackingBuffer."""

import pytest
import torch

from vllm_jepa.ingest.core import BICHeader
from vllm_jepa.io_processor import SensorStackingBuffer


@pytest.fixture
def stereo_stacker() -> SensorStackingBuffer:
    """Create a stereo camera stacker."""
    return SensorStackingBuffer(
        stack_sensors=["cam_left", "cam_right"],
        tolerance_us=1000,  # 1ms tolerance
    )


@pytest.fixture
def mock_frame() -> torch.Tensor:
    """Create a mock frame tensor."""
    return torch.randn(3, 64, 64)  # (C, H, W)


class TestSensorStackingBuffer:
    """Tests for SensorStackingBuffer."""

    def test_passthrough_when_no_stacking(self, mock_frame: torch.Tensor):
        """Test that frames pass through when no stacking configured."""
        stacker = SensorStackingBuffer(stack_sensors=None)
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=1000000,
            type="video",
            sensor_id="cam_front",
        )

        result = stacker.add_frame(header, mock_frame)

        assert result is not None
        assert torch.equal(result, mock_frame)

    def test_passthrough_for_unknown_sensor(
        self,
        stereo_stacker: SensorStackingBuffer,
        mock_frame: torch.Tensor,
    ):
        """Test that unknown sensors pass through without stacking."""
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=1000000,
            type="video",
            sensor_id="cam_front",  # Not in stack_sensors
        )

        result = stereo_stacker.add_frame(header, mock_frame)

        assert result is not None
        assert torch.equal(result, mock_frame)

    def test_stereo_stacking(
        self,
        stereo_stacker: SensorStackingBuffer,
        mock_frame: torch.Tensor,
    ):
        """Test stereo pair stacking."""
        timestamp = 1000000

        # Left camera arrives first
        left_header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=timestamp,
            type="video",
            sensor_id="cam_left",
        )
        left_frame = torch.randn(3, 64, 64)
        result1 = stereo_stacker.add_frame(left_header, left_frame)

        # Should return None - waiting for right camera
        assert result1 is None

        # Right camera arrives
        right_header = BICHeader(
            session_id="test",
            seq=1,
            timestamp_us=timestamp,
            type="video",
            sensor_id="cam_right",
        )
        right_frame = torch.randn(3, 64, 64)
        result2 = stereo_stacker.add_frame(right_header, right_frame)

        # Should return stacked tensor
        assert result2 is not None
        assert result2.shape == (6, 64, 64)  # 2 * 3 channels

    def test_consistent_channel_order(self, stereo_stacker: SensorStackingBuffer):
        """Test that channel order is consistent regardless of arrival order."""
        timestamp = 1000000
        left_frame = torch.ones(3, 64, 64) * 1.0
        right_frame = torch.ones(3, 64, 64) * 2.0

        # Test order 1: left then right
        left_header = BICHeader(
            session_id="test", seq=0, timestamp_us=timestamp,
            type="video", sensor_id="cam_left",
        )
        right_header = BICHeader(
            session_id="test", seq=1, timestamp_us=timestamp,
            type="video", sensor_id="cam_right",
        )

        stereo_stacker.add_frame(left_header, left_frame)
        result1 = stereo_stacker.add_frame(right_header, right_frame)

        # Test order 2: right then left (different timestamp)
        timestamp2 = 2000000
        left_header2 = BICHeader(
            session_id="test", seq=2, timestamp_us=timestamp2,
            type="video", sensor_id="cam_left",
        )
        right_header2 = BICHeader(
            session_id="test", seq=3, timestamp_us=timestamp2,
            type="video", sensor_id="cam_right",
        )

        stereo_stacker.add_frame(right_header2, right_frame)  # Right first
        result2 = stereo_stacker.add_frame(left_header2, left_frame)

        # Order should be consistent (cam_left first, then cam_right)
        assert torch.equal(result1, result2)
        # First 3 channels should be left (1.0), last 3 should be right (2.0)
        assert torch.allclose(result1[:3], left_frame)
        assert torch.allclose(result1[3:], right_frame)

    def test_timestamp_bucketing(self, stereo_stacker: SensorStackingBuffer):
        """Test that frames within tolerance are grouped together."""
        base_timestamp = 1000000
        left_frame = torch.randn(3, 64, 64)
        right_frame = torch.randn(3, 64, 64)

        # Left at base timestamp
        left_header = BICHeader(
            session_id="test", seq=0, timestamp_us=base_timestamp,
            type="video", sensor_id="cam_left",
        )
        stereo_stacker.add_frame(left_header, left_frame)

        # Right at base + 500us (within 1000us tolerance)
        right_header = BICHeader(
            session_id="test", seq=1, timestamp_us=base_timestamp + 500,
            type="video", sensor_id="cam_right",
        )
        result = stereo_stacker.add_frame(right_header, right_frame)

        # Should stack because they're in the same bucket
        assert result is not None
        assert result.shape == (6, 64, 64)

    def test_different_timestamps_not_grouped(self, stereo_stacker: SensorStackingBuffer):
        """Test that frames with different timestamps are not grouped."""
        left_frame = torch.randn(3, 64, 64)
        right_frame = torch.randn(3, 64, 64)

        # Left at timestamp 1
        left_header = BICHeader(
            session_id="test", seq=0, timestamp_us=1000000,
            type="video", sensor_id="cam_left",
        )
        stereo_stacker.add_frame(left_header, left_frame)

        # Right at timestamp 2 (different bucket)
        right_header = BICHeader(
            session_id="test", seq=1, timestamp_us=2000000,
            type="video", sensor_id="cam_right",
        )
        result = stereo_stacker.add_frame(right_header, right_frame)

        # Should NOT stack - different timestamps
        assert result is None
        assert stereo_stacker.pending_buckets == 2

    def test_stale_bucket_cleanup(self, stereo_stacker: SensorStackingBuffer):
        """Test that stale buckets are cleaned up."""
        # Add left frame at timestamp 1
        left_header = BICHeader(
            session_id="test", seq=0, timestamp_us=1000000,
            type="video", sensor_id="cam_left",
        )
        stereo_stacker.add_frame(left_header, torch.randn(3, 64, 64))

        assert stereo_stacker.pending_buckets == 1

        # Add complete pair at timestamp 2
        left_header2 = BICHeader(
            session_id="test", seq=2, timestamp_us=2000000,
            type="video", sensor_id="cam_left",
        )
        right_header2 = BICHeader(
            session_id="test", seq=3, timestamp_us=2000000,
            type="video", sensor_id="cam_right",
        )
        stereo_stacker.add_frame(left_header2, torch.randn(3, 64, 64))
        stereo_stacker.add_frame(right_header2, torch.randn(3, 64, 64))

        # Stale bucket should be cleaned up
        assert stereo_stacker.pending_buckets == 0

    def test_flush(self, stereo_stacker: SensorStackingBuffer):
        """Test flushing pending frames."""
        # Add incomplete stereo pair
        left_header = BICHeader(
            session_id="test", seq=0, timestamp_us=1000000,
            type="video", sensor_id="cam_left",
        )
        left_frame = torch.randn(3, 64, 64)
        stereo_stacker.add_frame(left_header, left_frame)

        # Flush
        remaining = stereo_stacker.flush()

        assert len(remaining) == 1
        assert torch.equal(remaining[0], left_frame)
        assert stereo_stacker.pending_buckets == 0

    def test_quad_camera_stacking(self):
        """Test quad camera stacking."""
        stacker = SensorStackingBuffer(
            stack_sensors=["cam_fl", "cam_fr", "cam_rl", "cam_rr"],
            tolerance_us=1000,
        )

        timestamp = 1000000
        frames = {
            "cam_fl": torch.randn(3, 64, 64),
            "cam_fr": torch.randn(3, 64, 64),
            "cam_rl": torch.randn(3, 64, 64),
            "cam_rr": torch.randn(3, 64, 64),
        }

        result = None
        for i, (sensor_id, frame) in enumerate(frames.items()):
            header = BICHeader(
                session_id="test", seq=i, timestamp_us=timestamp,
                type="video", sensor_id=sensor_id,
            )
            result = stacker.add_frame(header, frame)

        # Should stack all 4 cameras
        assert result is not None
        assert result.shape == (12, 64, 64)  # 4 * 3 channels

    def test_num_sensors_property(self, stereo_stacker: SensorStackingBuffer):
        """Test num_sensors property."""
        assert stereo_stacker.num_sensors == 2

        single = SensorStackingBuffer(stack_sensors=None)
        assert single.num_sensors == 1

    def test_reset(self, stereo_stacker: SensorStackingBuffer):
        """Test reset clears pending frames."""
        # Add incomplete pair
        header = BICHeader(
            session_id="test", seq=0, timestamp_us=1000000,
            type="video", sensor_id="cam_left",
        )
        stereo_stacker.add_frame(header, torch.randn(3, 64, 64))

        assert stereo_stacker.pending_buckets == 1

        stereo_stacker.reset()

        assert stereo_stacker.pending_buckets == 0
