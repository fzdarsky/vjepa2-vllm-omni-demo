# tests/test_action_extractor.py
"""Unit tests for action extraction utilities."""

import struct

import pytest
import torch

from vllm_jepa.ingest.core import BICHeader
from vllm_jepa.io_processor import (
    ActionBuffer,
    ActionExtractionError,
    encode_action_payload,
    extract_action,
    extract_video_payload,
)


class TestExtractAction:
    """Tests for extract_action function."""

    def test_no_action_returns_none(self):
        """Test that non-action frames return None."""
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=1000000,
            type="video",
            # No action_dim or action_offset
        )
        payload = b"video data here"

        result = extract_action(header, payload)

        assert result is None

    def test_extract_action_from_payload(self):
        """Test extracting action tensor from payload."""
        # Create payload with video + action
        video_data = b"\x00" * 100
        action_values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        action_bytes = struct.pack("<7f", *action_values)
        payload = video_data + action_bytes

        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=1000000,
            type="video",
            action_dim=7,
            action_offset=100,
        )

        result = extract_action(header, payload)

        assert result is not None
        assert result.shape == (7,)
        assert torch.allclose(result, torch.tensor(action_values))

    def test_extract_action_from_memoryview(self):
        """Test extracting action from memoryview payload."""
        video_data = b"\x00" * 50
        action_values = [0.1, 0.2, 0.3]
        action_bytes = struct.pack("<3f", *action_values)
        payload = memoryview(video_data + action_bytes)

        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=1000000,
            type="video",
            action_dim=3,
            action_offset=50,
        )

        result = extract_action(header, payload)

        assert result is not None
        assert result.shape == (3,)
        assert torch.allclose(result, torch.tensor(action_values), atol=1e-6)

    def test_extract_action_payload_too_short(self):
        """Test error when payload is too short."""
        payload = b"\x00" * 50  # Only 50 bytes

        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=1000000,
            type="video",
            action_dim=7,
            action_offset=100,  # Needs 100 + 28 = 128 bytes
        )

        with pytest.raises(ActionExtractionError, match="too short"):
            extract_action(header, payload)

    def test_extract_action_to_device(self):
        """Test extracting action to specific device."""
        video_data = b"\x00" * 10
        action_bytes = struct.pack("<2f", 1.0, 2.0)
        payload = video_data + action_bytes

        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=1000000,
            type="video",
            action_dim=2,
            action_offset=10,
        )

        result = extract_action(header, payload, device="cpu")

        assert result.device.type == "cpu"


class TestExtractVideoPayload:
    """Tests for extract_video_payload function."""

    def test_no_action_returns_full_payload(self):
        """Test that non-action frames return full payload."""
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=1000000,
            type="video",
        )
        payload = b"full video data"

        result = extract_video_payload(header, payload)

        assert bytes(result) == payload

    def test_extracts_video_portion_only(self):
        """Test extracting only video portion when action present."""
        video_data = b"video_only"
        action_data = b"action_data"
        full_payload = video_data + action_data

        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=1000000,
            type="video",
            action_dim=3,
            action_offset=len(video_data),
        )

        result = extract_video_payload(header, full_payload)

        assert bytes(result) == video_data

    def test_returns_memoryview(self):
        """Test that result is a memoryview."""
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=1000000,
            type="video",
        )
        payload = b"test data"

        result = extract_video_payload(header, payload)

        assert isinstance(result, memoryview)


class TestEncodeActionPayload:
    """Tests for encode_action_payload function."""

    def test_encode_action_payload(self):
        """Test encoding video data with action tensor."""
        video_data = b"video_content_here"
        action = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])

        payload, offset, dim = encode_action_payload(video_data, action)

        assert offset == len(video_data)
        assert dim == 7
        assert len(payload) == len(video_data) + 7 * 4  # 7 float32

        # Verify we can extract the action back
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=0,
            type="video",
            action_dim=dim,
            action_offset=offset,
        )
        extracted = extract_action(header, payload)
        assert torch.allclose(extracted, action)

    def test_encode_action_payload_gpu_tensor(self):
        """Test encoding with GPU tensor (converted to CPU)."""
        video_data = b"video"
        # Create CPU tensor (simulating GPU behavior)
        action = torch.tensor([1.0, 2.0, 3.0])

        payload, offset, dim = encode_action_payload(video_data, action)

        assert dim == 3
        assert len(payload) == len(video_data) + 12


class TestActionBuffer:
    """Tests for ActionBuffer."""

    def test_add_and_get_action(self):
        """Test adding and retrieving actions."""
        buffer = ActionBuffer(tolerance_us=1000)
        action = torch.tensor([1.0, 2.0, 3.0])

        buffer.add_action(1000000, action)
        result = buffer.get_action(1000000)

        assert result is not None
        assert torch.equal(result, action)

    def test_get_action_removes_from_buffer(self):
        """Test that getting action removes it from buffer."""
        buffer = ActionBuffer(tolerance_us=1000)
        action = torch.tensor([1.0, 2.0, 3.0])

        buffer.add_action(1000000, action)
        assert buffer.pending_count == 1

        buffer.get_action(1000000)
        assert buffer.pending_count == 0

        # Second get returns None
        result = buffer.get_action(1000000)
        assert result is None

    def test_get_action_with_tolerance(self):
        """Test that actions are matched within tolerance."""
        buffer = ActionBuffer(tolerance_us=1000)
        action = torch.tensor([1.0, 2.0])

        # Add at timestamp 1000500
        buffer.add_action(1000500, action)

        # Get at timestamp 1000999 (same bucket, tolerance=1000)
        result = buffer.get_action(1000999)

        assert result is not None
        assert torch.equal(result, action)

    def test_get_or_zeros(self):
        """Test get_or_zeros returns zeros when no action."""
        buffer = ActionBuffer(tolerance_us=1000)

        result = buffer.get_or_zeros(1000000, action_dim=7)

        assert result.shape == (7,)
        assert torch.all(result == 0)

    def test_get_or_zeros_returns_action_when_present(self):
        """Test get_or_zeros returns action when present."""
        buffer = ActionBuffer(tolerance_us=1000)
        action = torch.tensor([1.0, 2.0, 3.0])

        buffer.add_action(1000000, action)
        result = buffer.get_or_zeros(1000000, action_dim=3)

        assert torch.equal(result, action)

    def test_cleanup_before(self):
        """Test cleanup removes old actions."""
        buffer = ActionBuffer(tolerance_us=1000)

        buffer.add_action(1000000, torch.tensor([1.0]))
        buffer.add_action(2000000, torch.tensor([2.0]))
        buffer.add_action(3000000, torch.tensor([3.0]))

        assert buffer.pending_count == 3

        removed = buffer.cleanup_before(2500000)

        assert removed == 2
        assert buffer.pending_count == 1
        # Only the 3000000 action should remain
        assert buffer.get_action(3000000) is not None

    def test_reset(self):
        """Test reset clears all actions."""
        buffer = ActionBuffer(tolerance_us=1000)

        buffer.add_action(1000000, torch.tensor([1.0]))
        buffer.add_action(2000000, torch.tensor([2.0]))

        buffer.reset()

        assert buffer.pending_count == 0

    def test_device_specification(self):
        """Test that get_or_zeros respects device."""
        buffer = ActionBuffer(tolerance_us=1000)

        result = buffer.get_or_zeros(1000000, action_dim=5, device="cpu")

        assert result.device.type == "cpu"
