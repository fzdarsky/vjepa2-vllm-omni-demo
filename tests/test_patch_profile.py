import pytest
from vllm_jepa.io_processor.patch_profile import PatchProfile


def test_vjepa_profile():
    profile = PatchProfile.vjepa()
    assert profile.temporal_size == 16
    assert profile.spatial_size == (16, 16)
    assert profile.name == "vjepa"


def test_clip_profile():
    profile = PatchProfile.clip()
    assert profile.temporal_size == 1
    assert profile.spatial_size == (14, 14)


def test_from_name():
    profile = PatchProfile.from_name("vjepa")
    assert profile.name == "vjepa"


def test_from_name_unknown_raises():
    with pytest.raises(ValueError):
        PatchProfile.from_name("unknown")
