"""Serializable display controls, independent of Qt, VTK and motion state."""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import numpy as np
from .depth import CameraDepth, smoothstep


@dataclass(frozen=True)
class DepthParameters:
    mode: str = "A"
    enabled: bool = True
    near: float = .1
    far: float = .9
    strength: float = 1.5
    minimum_opacity: float = .12
    focus: float = .5
    thickness: float = .35
    feather: float = .06
    background_opacity: float = .12
    context_opacity: float = .15
    roi_feather_mm: float = .1
    focus_roi: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("A", "B", "C", "D") or not isinstance(self.enabled, bool):
            raise ValueError("Mode A/B/C/D and boolean enabled required")
        values = [self.near, self.far, self.strength, self.minimum_opacity, self.focus, self.thickness,
                  self.feather, self.background_opacity, self.context_opacity, self.roi_feather_mm]
        if not np.isfinite(values).all():
            raise ValueError("Finite depth parameters required")
        if not (0 <= self.near < self.far <= 1 and .01 <= self.strength <= 10 and 0 <= self.focus <= 1
                and 0 < self.thickness <= 2 and 0 <= self.feather <= 1 and self.roi_feather_mm >= 0):
            raise ValueError("Invalid depth interval or feather")
        if not all(0 <= v <= 1 for v in (self.minimum_opacity, self.background_opacity, self.context_opacity)):
            raise ValueError("Opacity multipliers must be within [0,1]")
        if self.focus_roi is not None:
            roi = np.asarray(self.focus_roi, dtype=float)
            if roi.shape != (3, 2) or not np.isfinite(roi).all() or np.any(roi[:, 1] <= roi[:, 0]):
                raise ValueError("Focus ROI needs finite increasing XYZ bounds in mm")
            object.__setattr__(self, "focus_roi", tuple(tuple(map(float, row)) for row in roi))


class DepthController:
    def __init__(self, parameters: DepthParameters | None = None):
        self.parameters = parameters or DepthParameters()
        self.revision = 0

    def update(self, **values) -> None:
        candidate = replace(self.parameters, **values)
        if candidate != self.parameters:
            self.parameters = candidate
            self.revision += 1

    def set_depth_mode(self, mode: str) -> None:
        self.update(mode=mode)

    def set_depth_focus(self, value: float) -> None:
        self.update(focus=float(value))

    def set_depth_thickness(self, value: float) -> None:
        self.update(thickness=float(value))

    def set_depth_feather(self, value: float) -> None:
        self.update(feather=float(value))

    def set_background_opacity(self, value: float) -> None:
        self.update(background_opacity=float(value))

    def set_focus_roi(self, bounds) -> None:
        self.update(focus_roi=bounds)

    def set_depth_enabled(self, enabled: bool) -> None:
        self.update(enabled=enabled)

    def serialize(self) -> dict:
        return asdict(self.parameters)

    def weights(self, xyz: np.ndarray, camera: CameraDepth, *, depths: np.ndarray | None = None) -> np.ndarray:
        p = self.parameters
        if not p.enabled or p.mode == "A":
            return np.ones(len(xyz))
        d = camera.depths(xyz) if depths is None else np.asarray(depths)
        valid = np.isfinite(d) & (d > 0)
        n = camera.normalize(d)
        if p.mode == "B":
            t = smoothstep((n-p.near)/(p.far-p.near))
            end = np.exp(-p.strength)
            weight = p.minimum_opacity+(1-p.minimum_opacity)*(np.exp(-p.strength*t)-end)/(1-end)
        elif p.mode == "C":
            outside = np.maximum(np.abs(n-p.focus)-p.thickness/2, 0.)
            inside = (outside == 0).astype(float) if p.feather == 0 else 1-smoothstep(outside/p.feather)
            weight = p.background_opacity+(1-p.background_opacity)*inside
        else:
            if p.focus_roi is None:
                raise ValueError("Focus + Context needs an explicit world-space ROI")
            roi = np.asarray(p.focus_roi)
            outside = np.max(np.maximum(np.maximum(roi[:, 0]-xyz, xyz-roi[:, 1]), 0), axis=1)
            inside = (outside == 0).astype(float) if p.roi_feather_mm == 0 else 1-smoothstep(outside/p.roi_feather_mm)
            weight = p.context_opacity+(1-p.context_opacity)*inside
        return np.where(valid, np.clip(weight, 0, 1), 0)

    def physical_window(self, camera: CameraDepth) -> dict:
        p = self.parameters
        return {"centre_mm": camera.physical(p.focus), "thickness_mm": camera.span_mm*p.thickness,
                "feather_mm": camera.span_mm*p.feather,
                "slab_bounds_mm": [camera.physical(p.focus-p.thickness/2), camera.physical(p.focus+p.thickness/2)],
                "opacity_near_far_mm": [camera.physical(p.near), camera.physical(p.far)],
                "definition": "camera-aligned window; normalised settings persist through camera changes"}
