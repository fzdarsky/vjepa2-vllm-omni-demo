# vllm_jepa/ingest/core/__init__.py
"""Shared schema library for Bitstream Ingest Contract (BIC).

This module provides the single source-of-truth for BIC parsing
to prevent binary misalignment between Gateway and VisionIOProcessor.

Usage:
    from vllm_jepa.ingest.core import (
        BICHeader,
        parse_bic_frame,
        encode_bic_frame,
        BIC_VERSION,
    )

Zero-dependency: This module only uses Python stdlib.
"""
from .parser import (
    BICParseError,
    encode_bic_frame,
    min_frame_size,
    parse_bic_frame,
    peek_header_length,
)
from .schema import (
    BIC_STABLE_KEYS,
    BIC_VERSION,
    BICHeader,
    ControlCommand,
    Modality,
    PacketType,
)

__all__ = [
    # Schema
    "BICHeader",
    "BIC_VERSION",
    "BIC_STABLE_KEYS",
    "PacketType",
    "Modality",
    "ControlCommand",
    # Parser
    "parse_bic_frame",
    "encode_bic_frame",
    "peek_header_length",
    "min_frame_size",
    "BICParseError",
]
