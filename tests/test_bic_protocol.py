# tests/test_bic_protocol.py
"""Unit tests for Bitstream Ingest Contract (BIC) protocol."""

import pytest

from vllm_jepa.ingest.core import (
    BICParseError,
    BIC_STABLE_KEYS,
    BIC_VERSION,
    BICHeader,
    encode_bic_frame,
    min_frame_size,
    parse_bic_frame,
    peek_header_length,
)


class TestBICHeader:
    """Tests for BICHeader dataclass."""

    def test_create_minimal_header(self):
        """Test creating header with only required fields."""
        header = BICHeader(
            session_id="test-session-123",
            seq=0,
            timestamp_us=1713700000000,
            type="video",
        )
        assert header.session_id == "test-session-123"
        assert header.seq == 0
        assert header.timestamp_us == 1713700000000
        assert header.type == "video"
        assert header.sensor_id is None

    def test_create_full_header(self):
        """Test creating header with all fields."""
        header = BICHeader(
            session_id="test-session-123",
            seq=42,
            timestamp_us=1713700000000,
            type="video",
            sensor_id="cam_left",
            encoding="h264",
            modality="vision",
            action_dim=7,
            action_offset=4096,
        )
        assert header.sensor_id == "cam_left"
        assert header.encoding == "h264"
        assert header.has_embedded_action()

    def test_control_header(self):
        """Test creating control packet header."""
        header = BICHeader(
            session_id="test-session-123",
            seq=100,
            timestamp_us=1713700050000,
            type="control",
            control_cmd="rate_limit",
            target_fps=15,
            target_bitrate_kbps=2000,
        )
        assert header.is_control()
        assert not header.is_video()
        assert header.control_cmd == "rate_limit"

    def test_header_immutability(self):
        """Test that headers are immutable (frozen=True)."""
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=0,
            type="video",
        )
        with pytest.raises(AttributeError):
            header.seq = 1  # type: ignore

    def test_to_dict_excludes_none(self):
        """Test that to_dict excludes None values."""
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=0,
            type="video",
        )
        d = header.to_dict()
        assert "sensor_id" not in d
        assert "session_id" in d

    def test_from_dict(self):
        """Test creating header from dict."""
        data = {
            "session_id": "test",
            "seq": 42,
            "timestamp_us": 123456,
            "type": "video",
            "unknown_field": "ignored",  # Should be ignored
        }
        header = BICHeader.from_dict(data)
        assert header.seq == 42
        assert not hasattr(header, "unknown_field")


class TestBICParser:
    """Tests for BIC frame parsing."""

    def test_round_trip_minimal(self):
        """Test encode/decode round-trip with minimal header."""
        header = BICHeader(
            session_id="test-session",
            seq=0,
            timestamp_us=1713700000000,
            type="video",
        )
        payload = b"\x00\x01\x02\x03" * 100

        frame = encode_bic_frame(header, payload)
        parsed_header, parsed_payload = parse_bic_frame(frame)

        assert parsed_header.session_id == header.session_id
        assert parsed_header.seq == header.seq
        assert parsed_header.timestamp_us == header.timestamp_us
        assert parsed_header.type == header.type
        assert bytes(parsed_payload) == payload

    def test_round_trip_full_header(self):
        """Test encode/decode round-trip with all fields."""
        header = BICHeader(
            session_id="550e8400-e29b-41d4-a716-446655440000",
            seq=42,
            timestamp_us=1713700000000,
            type="video",
            sensor_id="cam_left",
            encoding="h264",
            modality="vision",
            action_dim=7,
            action_offset=4096,
        )
        payload = b"H.264 NAL units here..."

        frame = encode_bic_frame(header, payload)
        parsed_header, parsed_payload = parse_bic_frame(frame)

        assert parsed_header.sensor_id == "cam_left"
        assert parsed_header.encoding == "h264"
        assert parsed_header.action_dim == 7
        assert parsed_header.action_offset == 4096
        assert bytes(parsed_payload) == payload

    def test_round_trip_control_packet(self):
        """Test encode/decode round-trip for control packet."""
        header = BICHeader(
            session_id="test",
            seq=100,
            timestamp_us=1713700050000,
            type="control",
            control_cmd="rate_limit",
            target_fps=15,
            target_bitrate_kbps=2000,
        )
        payload = b""  # Control packets typically have no payload

        frame = encode_bic_frame(header, payload)
        parsed_header, parsed_payload = parse_bic_frame(frame)

        assert parsed_header.is_control()
        assert parsed_header.control_cmd == "rate_limit"
        assert parsed_header.target_fps == 15
        assert len(parsed_payload) == 0

    def test_zero_copy_payload(self):
        """Test that payload is returned as memoryview (zero-copy)."""
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=0,
            type="video",
        )
        payload = b"test payload data"

        frame = encode_bic_frame(header, payload)
        _, parsed_payload = parse_bic_frame(frame)

        # Verify it's a memoryview
        assert isinstance(parsed_payload, memoryview)
        # Verify contents match
        assert bytes(parsed_payload) == payload

    def test_parse_from_memoryview(self):
        """Test parsing from memoryview input."""
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=0,
            type="video",
        )
        payload = b"test payload"

        frame = encode_bic_frame(header, payload)
        frame_mv = memoryview(frame)

        parsed_header, parsed_payload = parse_bic_frame(frame_mv)
        assert parsed_header.session_id == "test"
        assert bytes(parsed_payload) == payload

    def test_empty_payload(self):
        """Test handling of empty payload."""
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=0,
            type="config",
        )
        payload = b""

        frame = encode_bic_frame(header, payload)
        parsed_header, parsed_payload = parse_bic_frame(frame)

        assert len(parsed_payload) == 0

    def test_large_payload(self):
        """Test handling of large payload (1MB)."""
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=0,
            type="video",
        )
        payload = b"\x00" * (1024 * 1024)  # 1MB

        frame = encode_bic_frame(header, payload)
        parsed_header, parsed_payload = parse_bic_frame(frame)

        assert len(parsed_payload) == 1024 * 1024


class TestBICParseErrors:
    """Tests for BIC parsing error handling."""

    def test_frame_too_short(self):
        """Test error on frame shorter than header length field."""
        with pytest.raises(BICParseError, match="too short"):
            parse_bic_frame(b"\x00\x01\x02")

    def test_incomplete_header(self):
        """Test error when header is incomplete."""
        # Header length says 100 bytes, but we only provide 10
        frame = b"\x64\x00\x00\x00" + b"short"
        with pytest.raises(BICParseError, match="Incomplete"):
            parse_bic_frame(frame)

    def test_invalid_json(self):
        """Test error on invalid JSON header."""
        # Valid header length (5), but invalid JSON
        frame = b"\x05\x00\x00\x00" + b"xxxxx"
        with pytest.raises(BICParseError, match="Invalid JSON"):
            parse_bic_frame(frame)

    def test_missing_required_field(self):
        """Test error on missing required field."""
        import json
        import struct

        # Missing 'type' field
        header_dict = {"session_id": "test", "seq": 0, "timestamp_us": 0}
        header_json = json.dumps(header_dict).encode()
        frame = struct.pack("<I", len(header_json)) + header_json

        with pytest.raises(BICParseError, match="Missing required"):
            parse_bic_frame(frame)


class TestBICHelpers:
    """Tests for BIC helper functions."""

    def test_peek_header_length(self):
        """Test peeking at header length."""
        header = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=0,
            type="video",
        )
        frame = encode_bic_frame(header, b"payload")

        header_len = peek_header_length(frame)
        assert header_len > 0
        assert header_len < 1000  # Reasonable header size

    def test_peek_header_length_too_short(self):
        """Test peek_header_length with insufficient data."""
        with pytest.raises(BICParseError):
            peek_header_length(b"\x00\x01")

    def test_min_frame_size(self):
        """Test minimum frame size calculation."""
        assert min_frame_size(100) == 104  # 4 + 100


class TestBICVersion:
    """Tests for version and stable keys."""

    def test_version_exists(self):
        """Test that BIC_VERSION is defined."""
        assert BIC_VERSION == 1

    def test_stable_keys_frozen(self):
        """Test that stable keys set is frozen."""
        assert isinstance(BIC_STABLE_KEYS, frozenset)
        assert "session_id" in BIC_STABLE_KEYS
        assert "timestamp_us" in BIC_STABLE_KEYS


class TestTimestampResolution:
    """Tests for microsecond timestamp resolution."""

    def test_microsecond_precision(self):
        """Test that microsecond timestamps are preserved."""
        # 1kHz telemetry = 1000us apart
        header1 = BICHeader(
            session_id="test",
            seq=0,
            timestamp_us=1713700000000,
            type="video",
        )
        header2 = BICHeader(
            session_id="test",
            seq=1,
            timestamp_us=1713700001000,  # 1ms later
            type="video",
        )

        frame1 = encode_bic_frame(header1, b"")
        frame2 = encode_bic_frame(header2, b"")

        parsed1, _ = parse_bic_frame(frame1)
        parsed2, _ = parse_bic_frame(frame2)

        # Verify 1000us (1ms) difference preserved
        assert parsed2.timestamp_us - parsed1.timestamp_us == 1000

    def test_high_frequency_timestamps(self):
        """Test 1kHz+ timestamp spacing."""
        timestamps = [1713700000000 + i * 500 for i in range(100)]  # 2kHz

        for i, ts in enumerate(timestamps):
            header = BICHeader(
                session_id="test",
                seq=i,
                timestamp_us=ts,
                type="video",
            )
            frame = encode_bic_frame(header, b"")
            parsed, _ = parse_bic_frame(frame)
            assert parsed.timestamp_us == ts
