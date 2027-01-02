"""Camera-forward metric depth, independently of projection and the z-buffer."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CameraDepth:
    position: np.ndarray
    forward: np.ndarray
    minimum_mm: float
    maximum_mm: float
    clipping_mm: tuple[float, float]
    parallel_projection: bool

    @classmethod
    def from_camera(cls, camera: dict, reference_xyz: np.ndarray) -> "CameraDepth":
        position = np.array(camera["position"], dtype=float)
        forward = np.array(camera["focal_point"], dtype=float)-position
        norm = np.linalg.norm(forward)
        if position.shape != (3,) or forward.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("Finite distinct camera position and focal point required")
        forward /= norm
        xyz = np.asarray(reference_xyz)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError("Finite nonempty reference centres required")
        depth = (xyz-position) @ forward
        positive = depth[depth > 0]
        if not len(positive):
            raise ValueError("All reference points lie behind the camera")
        clipping = tuple(map(float, camera["clipping_range"]))
        if len(clipping) != 2 or not np.isfinite(clipping).all() or not 0 < clipping[0] < clipping[1]:
            raise ValueError("Positive increasing near/far clipping required")
        position.flags.writeable = forward.flags.writeable = False
        return cls(position, forward, float(positive.min()), float(positive.max()), clipping, bool(camera["parallel_projection"]))

    @property
    def span_mm(self) -> float:
        return self.maximum_mm-self.minimum_mm

    def depths(self, xyz: np.ndarray) -> np.ndarray:
        values = np.asarray(xyz)
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError("Positions must have shape (N,3)")
        return (values-self.position) @ self.forward

    def normalize(self, depths: np.ndarray) -> np.ndarray:
        if self.span_mm <= 1e-12:
            return np.full(np.asarray(depths).shape, .5)
        return (np.asarray(depths)-self.minimum_mm)/self.span_mm

    def physical(self, normalized: float) -> float:
        return self.minimum_mm+float(normalized)*self.span_mm

    def metadata(self) -> dict:
        return {"position_mm": self.position.tolist(), "forward_unit": self.forward.tolist(),
                "range_mm": [self.minimum_mm, self.maximum_mm], "span_mm": self.span_mm,
                "clipping_range_mm": list(self.clipping_mm), "parallel_projection": self.parallel_projection,
                "degenerate": self.span_mm <= 1e-12, "units": "mm", "depth_is_not_world_z_or_radial_coordinate": True}


def smoothstep(value: np.ndarray) -> np.ndarray:
    t = np.clip(value, 0., 1.)
    return t*t*(3.-2.*t)
