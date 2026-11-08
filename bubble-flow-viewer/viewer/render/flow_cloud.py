"""'Flow cloud' view: the look of ULM direction maps.

Every detection is drawn as a flat, unlit round dot on near-black, coloured by
flow direction along the probe (depth) axis: cool blues for flow away from the
probe, through violet and pink, to warm amber for flow towards it. Detections
are kept on screen for a while (persistence), so dense vessels build up into
bright bands and fine branches stay as dotted chains. The newest detections
get short motion dashes.

Kept in its own module so other rendering methods can be added alongside it.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap

from viewer.data import Dataset

BACKGROUND = "#08090D"

# away from probe (-1) ... across (0) ... towards probe (+1)
FLOW_COLORS = ["#2FD0F5", "#3E8EF2", "#4F5FE8", "#7A4FE6", "#A24FE0",
               "#D04BC9", "#F2509A", "#F5655E", "#F5862A", "#F5A812"]
FLOW_CMAP = LinearSegmentedColormap.from_list("flow_cloud", FLOW_COLORS)

PROBE_AXIS = 2           # z: depth axis (the benchmark files' first column, z_mm)
COLOR_GAMMA = 0.45       # < 1 spreads small direction differences across more colours
DASH_FRAMES = 3          # how many frames of motion each dash spans

# (point size in pixels, share of tracks): most bubbles small, a few large beads
SIZE_CLASSES = ((3, 0.55), (6, 0.33), (11, 0.12))
FLAT = {"lighting": False, "render_points_as_spheres": True}


def flow_direction(ds: Dataset, idx: np.ndarray) -> np.ndarray:
    """Flow along the probe axis, in [-1 (away), 1 (towards)], contrast-stretched.

    The raw value is the cosine of the angle between flow and the probe axis.
    Most flow runs at a slant, so cosines cluster near 0; the signed power
    `COLOR_GAMMA` spreads them over the whole palette, as ULM figures do.
    """
    v = ds.velocities[idx]
    speed = np.linalg.norm(v, axis=1)
    out = np.zeros(len(idx))
    moving = speed > 0
    out[moving] = v[moving, PROBE_AXIS] / speed[moving]
    return np.sign(out) * np.abs(out) ** COLOR_GAMMA


def size_class(track_ids: np.ndarray) -> np.ndarray:
    """0, 1 or 2 per detection; constant along a track, so tracks read as bead chains."""
    h = (track_ids.astype(np.int64) * 2654435761) % 1000 / 1000.0   # cheap stable hash
    edges = np.cumsum([share for _, share in SIZE_CLASSES])[:-1]
    return np.searchsorted(edges, h, side="right")


def persistence_window(ds: Dataset, fraction: float) -> int:
    return max(int(round(ds.n_frames * fraction)), DASH_FRAMES)


def draw_flow_cloud(plotter: pv.Plotter, ds: Dataset, frame: int, fraction: float,
                    bar_args: dict) -> np.ndarray:
    """Draw the flow cloud for `frame`; return the indices drawn (for clicking)."""
    window = persistence_window(ds, fraction)
    idx = np.flatnonzero((ds.frames <= frame) & (ds.frames > frame - window))
    if len(idx) == 0:
        return idx
    direction = flow_direction(ds, idx)
    age = (frame - ds.frames[idx]) / window
    alpha = np.clip(1.0 - 0.75 * age, 0.25, 1.0)          # older dots dim, never vanish
    sizes = size_class(ds.track_ids[idx])

    first = True
    for k, (px, _) in enumerate(SIZE_CLASSES):
        sel = sizes == k
        if not sel.any():
            continue
        pts = pv.PolyData(ds.positions[idx[sel]])
        pts["Flow direction"] = direction[sel]
        pts["alpha"] = alpha[sel]
        plotter.add_points(pts, scalars="Flow direction", cmap=FLOW_CMAP, clim=(-1, 1),
                           opacity="alpha", point_size=px, name=f"cloud_{k}",
                           show_scalar_bar=first, scalar_bar_args=bar_args,
                           annotations={-1: "Away", 0: "Across", 1: "Toward"}, **FLAT)
        first = False

    dashes = _motion_dashes(ds, idx, frame)
    if dashes is not None:
        plotter.add_mesh(dashes, scalars="Flow direction", cmap=FLOW_CMAP, clim=(-1, 1),
                         line_width=2, lighting=False, show_scalar_bar=False,
                         name="cloud_dashes", pickable=False)
    return idx


def _motion_dashes(ds: Dataset, idx: np.ndarray, frame: int) -> pv.PolyData | None:
    """Short lines joining each track's last few detections."""
    recent = idx[ds.frames[idx] > frame - DASH_FRAMES]
    if len(recent) < 2:
        return None
    order = np.lexsort((ds.frames[recent], ds.track_ids[recent]))
    ordered = recent[order]
    starts = np.flatnonzero(ds.track_ids[ordered][1:] == ds.track_ids[ordered][:-1])
    if len(starts) == 0:
        return None
    lines = np.column_stack([np.full(len(starts), 2), starts, starts + 1]).ravel()
    mesh = pv.PolyData(ds.positions[ordered], lines=lines)
    mesh["Flow direction"] = flow_direction(ds, ordered)
    return mesh
