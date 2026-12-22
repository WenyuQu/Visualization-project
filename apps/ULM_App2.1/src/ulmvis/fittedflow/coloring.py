"""Display colours and radii (numpy only). Ported from ``houdini_look.py`` / ``section_coloring.py``.

The default palette colours every particle at one vessel cross-section by the local
centre speed Uc(s) = 2|Q| / (pi R(s)^2): blue slow, red fast, fixed 0-60 mm/s. Colour
does not encode direction and never changes particle speeds.
"""
from __future__ import annotations
import numpy as np

from .inputs import resource_json

CONFIG = resource_json("appearance.json")


def stable_random(ids: np.ndarray, salt: int) -> np.ndarray:
    """ID-stable display variation, independent of model RNG and array order."""
    x = np.asarray(ids, dtype=np.uint64)+np.uint64(salt)
    x = (x ^ (x >> np.uint64(16)))*np.uint64(0x45d9f3b)
    x = (x ^ (x >> np.uint64(16)))*np.uint64(0x45d9f3b)
    x = x ^ (x >> np.uint64(16))
    return (x & np.uint64(0xffffffff)).astype(np.float64)/4294967296.


def vessel_flow_projection(model, towards_reference=None):
    """Arc-length-mean flow direction of each segment against a fixed world axis."""
    axis = np.asarray(CONFIG["direction_towards_reference"] if towards_reference is None else towards_reference, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-12:
        raise ValueError("Direction reference must be a finite nonzero 3-vector")
    axis = axis/np.linalg.norm(axis)
    delta = model.source_xyz[model.offsets[1:]-1]-model.source_xyz[model.offsets[:-1]]
    score = (delta@axis)/np.maximum(model.length, 1e-12)*np.sign(model.peak)
    return np.where(model.valid, np.clip(score, -1., 1.), 0.)


def _fixed_speed_colors(values: np.ndarray, prefix: str) -> np.ndarray:
    values = np.abs(np.asarray(values, dtype=float))
    lo, hi = CONFIG[prefix+"_speed_range_mm_s"]
    knots = np.asarray(CONFIG[prefix+"_speed_palette_positions"], dtype=float)
    colors = np.asarray(CONFIG[prefix+"_speed_palette_srgb"], dtype=float)
    if not (0 <= lo < hi and knots[0] == 0 and knots[-1] == 1 and np.all(np.diff(knots) > 0)):
        raise ValueError("Invalid fixed speed color scale")
    if colors.shape != (len(knots), 3) or not np.isfinite(colors).all() or np.any((colors < 0) | (colors > 1)):
        raise ValueError("Invalid speed palette")
    scaled = np.clip((values-lo)/(hi-lo), 0, 1)
    rgb = np.stack([np.interp(scaled, knots, colors[:, j]) for j in range(3)], axis=-1)
    rgb[~np.isfinite(values)] = CONFIG["neutral_srgb"]
    return rgb


def vessel_speed_colors(signed_peak: np.ndarray) -> np.ndarray:
    return _fixed_speed_colors(signed_peak, "vessel")


def section_speed_colors(center_speed_mm_s: np.ndarray) -> np.ndarray:
    return _fixed_speed_colors(center_speed_mm_s, "section")


def appearance_arrays(ids, peak, speed, palette="peak", direction_projection=None, section_speed=None):
    if palette == "section_speed":
        if section_speed is None:
            raise ValueError("Local cross-section center speed is required")
        base = section_speed_colors(section_speed)
    elif palette == "vessel_speed":
        base = vessel_speed_colors(peak)
    elif palette == "direction":
        if direction_projection is None:
            raise ValueError("Per-vessel direction projection is required")
        projection = np.asarray(direction_projection)
        base = np.tile(CONFIG["neutral_srgb"], (len(ids), 1))
        threshold = CONFIG["direction_transverse_threshold"]
        base[projection > threshold] = CONFIG["red_srgb"]
        base[projection < -threshold] = CONFIG["blue_srgb"]
    elif palette == "mono":
        base = np.tile(CONFIG["mono_srgb"], (len(ids), 1))
    elif palette == "peak":
        base = np.where((np.abs(peak) < CONFIG["peak_split_mm_s"])[:, None],
                        np.asarray(CONFIG["cyan_srgb"]), np.asarray(CONFIG["gold_srgb"]))
    elif palette == "speed":
        nodes = np.array([0., 12., 30., 60.])
        colors = np.array([[.015, .10, .9], [0, .72, 1], [1, .34, .015], [1, .78, .035]])
        base = np.column_stack([np.interp(speed, nodes, colors[:, i]) for i in range(3)])
    else:
        raise ValueError("Unknown palette: "+str(palette))
    # Shared vessel/section scalar controls RGB; ID variation affects only display radius.
    brightness = 1. if palette in ("direction", "mono", "vessel_speed", "section_speed") else (.8+.2*stable_random(ids, 71))[:, None]
    rgb = np.rint(255*np.clip(base*brightness, 0, 1)).astype(np.uint8)
    radii = (CONFIG["display_radius_mm"]*(.85+.3*stable_random(ids, 19))).astype(np.float32)
    return rgb, radii


def center_speed_from_radius(flow_mm3_s: np.ndarray, radius_mm: np.ndarray) -> np.ndarray:
    """Uc(s)=2|Q|/(pi R(s)^2), using the existing fitted profile."""
    flow = np.asarray(flow_mm3_s, dtype=np.float64)
    radius = np.asarray(radius_mm, dtype=np.float64)
    if not np.isfinite(flow).all() or not np.isfinite(radius).all() or np.any(radius <= 0):
        raise ValueError("Cross-section flow and radius must be finite with positive radius")
    return 2*np.abs(flow)/(np.pi*radius**2)


def radius_at_transport_position(model, edge: np.ndarray, position_mm3: np.ndarray) -> np.ndarray:
    """The model's volume-coordinate radius interpolation, with flow sign."""
    edge = np.asarray(edge)
    fraction = np.asarray(position_mm3)/model.vol[edge]
    fraction = np.where(model.q[edge] >= 0, fraction, 1-fraction)
    n = model.radius.shape[1]
    at = np.clip(fraction*(n-1), 0, n-1)
    left = np.minimum(at.astype(np.int64), n-2)
    a = at-left
    return model.radius[edge, left]+a*(model.radius[edge, left+1]-model.radius[edge, left])


def section_speed_for_state(state) -> np.ndarray:
    """Same scalar across radius/angle at a fixed vessel and longitudinal position."""
    if hasattr(state, "section_speed_mm_s"):
        return state.section_speed_mm_s
    local_radius = state.frame()[3]
    return center_speed_from_radius(state.absq[state.edge], local_radius)
