"""Separate raw population, retained-display and dynamic speed statistics."""
from __future__ import annotations

import numpy as np


def speed_stats(values: np.ndarray, *, bins: np.ndarray | None = None) -> dict:
    values = np.asarray(values)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("A nonempty finite raw speed population is required")
    levels = (0, 2, 5, 10, 25, 50, 75, 95, 98, 99, 100)
    q = np.percentile(values, levels)
    hist, edges = np.histogram(values, bins=np.linspace(0, 150, 61) if bins is None else bins)
    return {"count": len(values), "min": float(q[0]), "max": float(q[-1]),
            "mean": float(np.mean(values)), "median": float(q[5]),
            **{f"P{p}": float(v) for p, v in zip(levels[1:-1], q[1:-1])},
            "histogram_count": hist.tolist(), "histogram_edges_mm_s": edges.tolist()}


def coverage(xyz: np.ndarray, *, cell_mm: float = .15) -> dict:
    if not len(xyz):
        return {"occupied_cells": 0, "cell_mm": cell_mm, "aabb_mm": None}
    return {"occupied_cells": len(np.unique(np.floor(xyz/cell_mm).astype(np.int32), axis=0)),
            "cell_mm": cell_mm, "aabb_mm": np.column_stack((xyz.min(axis=0), xyz.max(axis=0))).tolist()}


def color_occupancy(values: np.ndarray, colors) -> dict:
    u = colors.normalize(values)
    rgb = colors.rgb(values)
    warm = (rgb[:, 0] >= 180) & (rgb[:, 1] >= 65) & (rgb[:, 2] <= 100)
    return {"count": len(values), "u_lt_012_fraction": float(np.mean(u < .12)),
            "u_012_032_fraction": float(np.mean((u >= .12) & (u < .32))),
            "u_032_055_fraction": float(np.mean((u >= .32) & (u < .55))),
            "u_ge_055_fraction": float(np.mean(u >= .55)), "warm_RGB_fraction": float(warm.mean()),
            "definition": "point-wise RGB bin fractions before alpha/depth; not image area or physiological class",
            "quantile_RGB": {str(p): colors.rgb(np.array([np.percentile(values, p)]))[0].tolist() for p in (5, 25, 50, 75, 95, 99)}}
