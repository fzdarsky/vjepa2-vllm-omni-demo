# vllm_jepa/ingest/core/parser.py
"""BIC (Bitstream Ingest Contract) frame parser.

Binary framing pattern:
    [4 bytes LE header length][JSON metadata][binary payload]

The parser returns a zero-copy memoryview of the payload to avoid
unnecessary copies when passing to VisionIOProcessor.

Zero-dependency: Only stdlib imports allowed.
"""
from __future__ import annotations

import json
import struct
from typing import TYPE_CHECKING

from .schema import BICHeader

if TYPE_CHECKING:
    from typing import Union

# Header length field size (uint32 little-endian)
HEADER_LEN_SIZE = 4

# Required fields that must be present in every BIC frame
REQUIRED_FIELDS = frozenset({"session_id", "seq", "timestamp_us", "type"})


class BICParseError(ValueError):
    """Raised when BIC frame parsing fails."""

    pass


def parse_bic_frame(
    data: bytes | memoryview,
) -> tuple[BICHeader, memoryview]:
    """Parse a BIC frame into header and zero-copy payload view.

    Args:
        data: Raw bytes or memoryview containing the BIC frame

    Returns:
        Tuple of (BICHeader, payload_memoryview)

    Raises:
        BICParseError: If frame is malformed or missing required fields
    """
    if len(data) < HEADER_LEN_SIZE:
        raise BICParseError(
            f"BIC frame too short: {len(data)} bytes, need at least {HEADER_LEN_SIZE}"
        )

    # Parse header length (uint32 little-endian)
    header_len = struct.unpack_from("<I", data, 0)[0]

    min_frame_size = HEADER_LEN_SIZE + header_len
    if len(data) < min_frame_size:
        raise BICParseError(
            f"Incomplete BIC frame: have {len(data)} bytes, "
            f"need at least {min_frame_size} (header_len={header_len})"
        )

    # Extract and parse JSON header
    header_start = HEADER_LEN_SIZE
    header_end = HEADER_LEN_SIZE + header_len

    # Need to convert to bytes for JSON parsing if memoryview
    header_bytes = bytes(data[header_start:header_end])

    try:
        header_dict = json.loads(header_bytes.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise BICParseError(f"Invalid JSON header: {e}") from e

    # Validate required fields
    missing = REQUIRED_FIELDS - set(header_dict.keys())
    if missing:
        raise BICParseError(f"Missing required fields: {missing}")

    # Create BICHeader from dict
    try:
        header = BICHeader.from_dict(header_dict)
    except TypeError as e:
        raise BICParseError(f"Invalid header structure: {e}") from e

    # Return zero-copy view of payload
    # Ensure we have a memoryview for zero-copy semantics
    if isinstance(data, memoryview):
        payload = data[header_end:]
    else:
        payload = memoryview(data)[header_end:]

    return header, payload


def encode_bic_frame(header: BICHeader, payload: bytes | memoryview) -> bytes:
    """Encode an BICHeader and payload into a BIC frame.

    Args:
        header: BICHeader containing metadata
        payload: Binary payload data

    Returns:
        Complete BIC frame as bytes
    """
    # Serialize header to compact JSON
    header_dict = header.to_dict()
    header_json = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")

    # Pack header length as uint32 little-endian
    header_len_bytes = struct.pack("<I", len(header_json))

    # Concatenate: [header_len][header_json][payload]
    if isinstance(payload, memoryview):
        payload = bytes(payload)

    return header_len_bytes + header_json + payload


def peek_header_length(data: bytes | memoryview) -> int:
    """Peek at the header length without full parsing.

    Useful for streaming scenarios where you need to know
    how many bytes to read before parsing.

    Args:
        data: At least 4 bytes of frame data

    Returns:
        Header length in bytes

    Raises:
        BICParseError: If insufficient data
    """
    if len(data) < HEADER_LEN_SIZE:
        raise BICParseError(
            f"Need at least {HEADER_LEN_SIZE} bytes to peek header length"
        )
    return struct.unpack_from("<I", data, 0)[0]


def min_frame_size(header_len: int) -> int:
    """Calculate minimum frame size given header length.

    Args:
        header_len: Header length from peek_header_length

    Returns:
        Minimum bytes needed for a complete frame (excluding payload)
    """
    return HEADER_LEN_SIZE + header_len
