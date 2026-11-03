"""Reader for the benchmark's track files (tracks_001.mat).

Format, from the dataset's START_HERE.txt:
    one MATLAB cell array (normally called `tracks`), one cell per bubble track,
    each cell an (n, 4) matrix with columns [z_mm, x_mm, y_mm, time_ms].

The files contain positions and times only, so velocities are estimated here
from how far each bubble moves between detections. Detections arrive at
irregular times, so they are placed on a frame grid whose spacing is the
median time step between detections.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import Dataset, DatasetError, validate

COLUMNS = "[z_mm, x_mm, y_mm, time_ms]"


def find_track_cells(mat: dict) -> np.ndarray | None:
    """Return the cell array of tracks from a loadmat() dict, or None."""
    if "tracks" in mat and mat["tracks"].dtype == object:
        return mat["tracks"]
    cells = [v for k, v in mat.items()
             if not k.startswith("__") and isinstance(v, np.ndarray) and v.dtype == object]
    return cells[0] if len(cells) == 1 else None


def track_velocities(xyz: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Velocity (mm/s) at each detection of one track, by finite differences."""
    if len(xyz) < 2:
        return np.zeros_like(xyz)
    order = np.argsort(t_s, kind="stable")
    xyz, t_s = xyz[order], t_s[order]
    keep = np.concatenate([[True], np.diff(t_s) > 0])     # drop repeated time stamps
    v = np.zeros_like(xyz)
    if keep.sum() >= 2:
        v_keep = np.gradient(xyz[keep], t_s[keep], axis=0)
        # repeated time stamps take the velocity of the detection before them
        v = v_keep[np.cumsum(keep) - 1]
    v[~np.isfinite(v)] = 0.0
    out = np.empty_like(v)
    out[order] = v
    return out


def dataset_from_cells(cells: np.ndarray, name: str = "tracks") -> Dataset:
    positions, velocities, times, track_ids = [], [], [], []
    for track_id, cell in enumerate(np.asarray(cells, dtype=object).ravel()):
        a = np.asarray(cell, dtype=float)
        if a.size == 0:
            continue
        if a.ndim != 2 or a.shape[1] != 4:
            raise DatasetError(f"Track {track_id + 1} has shape {a.shape}; expected (n, 4) "
                               f"with columns {COLUMNS}.")
        xyz = a[:, [1, 2, 0]]            # reorder [z, x, y] to (x, y, z)
        t_s = a[:, 3] / 1000.0
        positions.append(xyz)
        velocities.append(track_velocities(xyz, t_s))
        times.append(t_s)
        track_ids.append(np.full(len(a), track_id))
    if not positions:
        raise DatasetError("The file contains no non-empty tracks.")

    t = np.concatenate(times)
    steps = np.concatenate([np.diff(np.sort(ti)) for ti in times])
    steps = steps[steps > 0]
    dt = float(np.median(steps)) if len(steps) else 1e-3
    frames = np.round((t - t.min()) / dt).astype(int)
    return validate(np.vstack(positions), np.vstack(velocities), frames,
                    np.concatenate(track_ids), 1.0 / dt, name=name)


def load_track_cells(path: str | Path, name: str | None = None) -> Dataset:
    from scipy.io import loadmat
    path = Path(path)
    cells = find_track_cells(loadmat(path))
    if cells is None:
        raise DatasetError(f"{path.name} has no cell array of tracks.")
    return dataset_from_cells(cells, name or default_name(path))


def default_name(path: Path) -> str:
    """'Group1_data01 · N050 · observed' from the benchmark's folder layout."""
    parts = path.parts
    tier = next((p for p in parts if len(p) == 4 and p[0] == "N" and p[1:].isdigit()), None)
    if tier is None:
        return path.stem
    i = parts.index(tier)
    label = [parts[i - 1] if i else "", tier]
    if "observed" in parts[i:]:
        label.append("observed")
    return " · ".join(x for x in label if x)
