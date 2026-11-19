"""Direction colours and bubble-density grid (numpy/scipy only), ported from Lily's viewer.

Direction: the cosine between the flow and the depth axis z (MAT z_mm), contrast-stretched
with a signed power so the many slanted vessels spread over the palette, as in ULM
direction maps. Convention here: +1 (amber) = towards the probe (z decreasing),
-1 (blue) = away from the probe (deeper).

Density: every track resampled at equal arc steps (each millimetre of track counts once,
so a slow bubble detected many times in one spot is not a false hotspot), binned into a
3D grid and lightly smoothed.
"""
from __future__ import annotations

import numpy as np

PROBE_AXIS = 2
COLOR_GAMMA = .45
FLOW_COLORS = ("#2FD0F5", "#3E8EF2", "#4F5FE8", "#7A4FE6", "#A24FE0",
               "#D04BC9", "#F2509A", "#F5655E", "#F5862A", "#F5A812")
GRID_CELLS = 160


def direction_values(tangents: np.ndarray) -> np.ndarray:
    """Signed, stretched z-component of unit flow direction: -1 deeper ... +1 towards the probe."""
    t = np.asarray(tangents, float)
    norm = np.linalg.norm(t, axis=1)
    cos = np.divide(-t[:, PROBE_AXIS], norm, out=np.zeros(len(t)), where=norm > 0)
    return np.sign(cos)*np.abs(cos)**COLOR_GAMMA


def _palette() -> np.ndarray:
    return np.array([[int(c[i:i+2], 16)/255 for i in (1, 3, 5)] for c in FLOW_COLORS])


def direction_rgb(values: np.ndarray) -> np.ndarray:
    """uint8 RGB from values in [-1, 1] using the flow-cloud palette."""
    colors = _palette()
    knots = np.linspace(-1, 1, len(colors))
    v = np.clip(np.asarray(values, float), -1, 1)
    rgb = np.stack([np.interp(v, knots, colors[:, k]) for k in range(3)], axis=-1)
    return np.rint(255*rgb).astype(np.uint8)


def resample_paths(bank, step: float) -> np.ndarray:
    """Points every ``step`` mm along every recorded track segment (endpoints included)."""
    counts = np.maximum(np.ceil(bank.length_mm/step).astype(np.int64)+1, 2)
    paths = np.repeat(np.arange(len(counts)), counts)
    start = np.repeat(np.cumsum(counts)-counts, counts)
    fraction = (np.arange(len(paths))-start)/np.repeat(counts-1, counts)
    arc = np.minimum(fraction*bank.length_mm[paths], bank.length_mm[paths])
    return bank.evaluate(paths, arc)[0]


def density_grid(bank, *, cells: int = GRID_CELLS, sigma_cells: float = 1.4):
    """(counts[nx,ny,nz], origin, voxel_mm) of smoothed track density."""
    from scipy.ndimage import gaussian_filter
    xyz = bank.xyz_mm
    extent = float(np.ptp(xyz, axis=0).max()) or 1.
    voxel = extent/cells
    low = xyz.min(axis=0)-5*voxel
    high = xyz.max(axis=0)+5*voxel
    bins = np.maximum(np.ceil((high-low)/voxel).astype(int), 2)
    samples = resample_paths(bank, voxel/2)
    counts, _ = np.histogramdd(samples, bins=bins, range=list(zip(low, low+bins*voxel)))
    return gaussian_filter(counts, sigma=sigma_cells), low, voxel


def robust_max(values: np.ndarray) -> float:
    """99.5th percentile of non-zero values: a maximum that ignores rare hotspots."""
    nz = np.asarray(values)[np.asarray(values) > 0]
    return float(np.percentile(nz, 99.5)) if len(nz) else 1.
