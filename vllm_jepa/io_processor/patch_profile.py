from dataclasses import dataclass


@dataclass(frozen=True)
class PatchProfile:
    """Patch format configuration for profile-aware patching."""
    name: str
    temporal_size: int
    spatial_size: tuple[int, int]

    @classmethod
    def vjepa(cls) -> "PatchProfile":
        return cls(name="vjepa", temporal_size=16, spatial_size=(16, 16))

    @classmethod
    def clip(cls) -> "PatchProfile":
        return cls(name="clip", temporal_size=1, spatial_size=(14, 14))

    @classmethod
    def from_name(cls, name: str) -> "PatchProfile":
        profiles = {"vjepa": cls.vjepa, "clip": cls.clip}
        if name not in profiles:
            raise ValueError(f"Unknown profile: {name}")
        return profiles[name]()
