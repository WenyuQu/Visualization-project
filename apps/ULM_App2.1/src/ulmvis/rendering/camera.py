"""Full camera capture/restore and one-time fitting, preserving xyz in mm."""

from __future__ import annotations
import json
from pathlib import Path
from typing import TYPE_CHECKING
import numpy as np
if TYPE_CHECKING:
    import pyvista as pv


def bounds_from_ranges(ranges: dict) -> tuple[float, ...]:
    """Convert x,y,z min/max mm to VTK bounds without axis scaling."""
    return tuple(float(v) for axis in ("x", "y", "z") for v in ranges[axis])


def gaussian_scale_from_bounds(bounds: tuple[float, ...], point_size: float) -> float:
    """Apply the installed PyVista 0.49 visual-size rule to fixed bounds.

    Mapper scale uses mm coordinates but is a display scale, not a measured
    bubble/vessel diameter. Reference bounds never change with active count.
    """
    extents = np.asarray(bounds)[1::2] - np.asarray(bounds)[::2]
    length = float(np.linalg.norm(extents))
    if not np.isfinite(length):
        raise ValueError("Finite fixed reference extent required for Gaussian sizing")
    # Zero extent is a valid single/stationary stored location: mapper scale=0
    # uses plain point sprites, without inventing spatial spread or extra points.
    return point_size * length / 1300.0


def capture_camera_state(plotter: pv.Plotter, *, gaussian_scale_mm: float, point_size: float) -> dict:
    """Return full JSON camera/window and related Gaussian parameters."""
    c = plotter.camera
    return {"camera_contract_version": "1.0", "position": list(c.position), "focal_point": list(c.focal_point),
            "view_up": list(c.up), "parallel_projection": bool(c.parallel_projection),
            "parallel_scale": float(c.parallel_scale), "view_angle": float(c.view_angle),
            "clipping_range": list(c.clipping_range), "window_size": list(plotter.window_size),
            "gaussian_scale_mm": float(gaussian_scale_mm), "point_size": float(point_size),
            "actor_scale": [1., 1., 1.], "coordinate_unit": "mm"}


def apply_camera_state(plotter: pv.Plotter, state: dict) -> None:
    """Restore full camera; reject nonfinite/malformed saved values."""
    for key in ("position", "focal_point", "view_up"):
        array = np.asarray(state.get(key), dtype=float)
        if array.shape != (3,) or not np.isfinite(array).all():
            raise ValueError(f"Invalid camera {key}")
    for key in ("parallel_scale", "view_angle", "point_size"):
        value = state.get(key)
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid camera {key}")
    if not isinstance(state.get("gaussian_scale_mm"), (int, float)) or not np.isfinite(state["gaussian_scale_mm"]) or state["gaussian_scale_mm"] < 0:
        raise ValueError("Invalid camera gaussian_scale_mm")
    clipping = np.asarray(state.get("clipping_range"), dtype=float)
    window = state.get("window_size")
    if clipping.shape != (2,) or not np.isfinite(clipping).all() or not 0 < clipping[0] < clipping[1]:
        raise ValueError("Invalid camera clipping_range")
    if not isinstance(window, list) or len(window) != 2 or any(not isinstance(n, int) or n <= 0 for n in window):
        raise ValueError("Invalid saved window_size")
    if not isinstance(state.get("parallel_projection"), bool):
        raise ValueError("Invalid projection mode")
    plotter.window_size = window
    c = plotter.camera
    c.position, c.focal_point, c.up = state["position"], state["focal_point"], state["view_up"]
    c.parallel_projection = state["parallel_projection"]
    c.parallel_scale, c.view_angle = state["parallel_scale"], state["view_angle"]
    c.clipping_range = state["clipping_range"]


def configure_fixed_camera(plotter: pv.Plotter, *, bounds: tuple[float, ...], view: str,
                           parallel_projection: bool, camera_file: Path | None) -> dict | None:
    """Fit once to whole clip/ROI, or restore saved camera verbatim."""
    if camera_file is not None:
        state = json.loads(camera_file.read_text(encoding="utf-8"))
        apply_camera_state(plotter, state)
        return state
    plotter.camera_position = view
    plotter.camera.parallel_projection = parallel_projection
    plotter.reset_camera(bounds=bounds)
    return None
