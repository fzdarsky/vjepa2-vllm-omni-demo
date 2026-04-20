# tests/test_frame_buffer.py
import pytest
import torch
from vllm_jepa.io_processor.frame_buffer import FrameBuffer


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
    clip = buffer.consume()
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
    clip = buffer.flush()
    assert clip.shape == (16, 3, 224, 224)


def test_flush_empty():
    buffer = FrameBuffer()
    assert buffer.flush() is None
