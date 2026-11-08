"""Bubble dataset: loading, validation and the numbers the UI shows.

This module has no UI or rendering code, so everything here can be unit tested.

Data model (one row per bubble detection):
    positions   (N, 3) float, mm
    velocities  (N, 3) float, mm/s
    frames      (N,)   int,   frame index (0 = first frame)
    track_ids   (N,)   int,   which track the detection belongs to
    frame_rate  float, frames per second
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

REQUIRED_KEYS = ("positions", "velocities", "frames", "track_ids", "frame_rate")


class DatasetError(Exception):
    """Raised when a data file is missing, unreadable or has the wrong shape.

    The message is written for the user, so the UI can show it as is.
    """


@dataclass(frozen=True)
class Dataset:
    positions: np.ndarray
    velocities: np.ndarray
    frames: np.ndarray
    track_ids: np.ndarray
    frame_rate: float
    name: str = "dataset"

    @property
    def n_bubbles(self) -> int:
        return len(self.positions)

    @property
    def n_frames(self) -> int:
        return int(self.frames.max()) + 1 if self.n_bubbles else 0

    @property
    def speed(self) -> np.ndarray:
        """Speed of every detection, mm/s."""
        return np.linalg.norm(self.velocities, axis=1)


@dataclass(frozen=True)
class BubbleInfo:
    index: int
    track_id: int
    speed: float               # mm/s
    azimuth_deg: float         # angle in the x-y plane, from +x
    elevation_deg: float       # angle above the x-y plane
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    track_length_mm: float
    track_duration_s: float


@dataclass(frozen=True)
class RegionStats:
    count: int
    mean_speed: float          # mm/s, nan if count == 0
    sd_speed: float            # mm/s, nan if count == 0
    mean_direction: tuple[float, float, float]  # unit vector, zeros if no flow
    agreement: float           # 0 = directions cancel out, 1 = all the same way


# ---------------------------------------------------------------- loading

def validate(positions, velocities, frames, track_ids, frame_rate, name="dataset") -> Dataset:
    """Check shapes and values, and return a Dataset or raise DatasetError."""
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    frames = np.asarray(frames).astype(int).ravel()
    track_ids = np.asarray(track_ids).astype(int).ravel()

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise DatasetError(f"'positions' must have shape (N, 3); got {positions.shape}.")
    n = len(positions)
    if velocities.shape != (n, 3):
        raise DatasetError(f"'velocities' must have shape ({n}, 3) to match positions; got {velocities.shape}.")
    if len(frames) != n or len(track_ids) != n:
        raise DatasetError(f"'frames' and 'track_ids' must each have {n} entries, one per bubble.")
    if n == 0:
        raise DatasetError("The file contains no bubbles.")
    if not (np.isfinite(positions).all() and np.isfinite(velocities).all()):
        raise DatasetError("Positions or velocities contain NaN or infinite values.")
    if frames.min() < 0:
        raise DatasetError("Frame indices must be 0 or greater.")
    frame_rate = float(np.asarray(frame_rate).ravel()[0])
    if not frame_rate > 0:
        raise DatasetError("'frame_rate' must be a positive number.")
    return Dataset(positions, velocities, frames, track_ids, frame_rate, name)


def load_dataset(path: str | Path) -> Dataset:
    """Load a .npz or .mat file holding the REQUIRED_KEYS arrays,
    or a benchmark .mat file holding a cell array of [z, x, y, time_ms] tracks."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"File not found: {path}")
    try:
        if path.suffix == ".npz":
            with np.load(path) as f:
                raw = {k: f[k] for k in f.files}
        elif path.suffix == ".mat":
            from scipy.io import loadmat
            raw = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
        else:
            raise DatasetError(f"Unsupported file type '{path.suffix}'. Use .npz or .mat.")
    except DatasetError:
        raise
    except Exception as exc:  # corrupt or unreadable file
        raise DatasetError(f"Could not read {path.name}: {exc}") from exc

    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing and path.suffix == ".mat":
        # benchmark track files: a cell array of [z, x, y, time_ms] tracks
        from .track_cells import dataset_from_cells, default_name, find_track_cells
        cells = find_track_cells(raw)
        if cells is not None:
            return dataset_from_cells(cells, default_name(path))
    if missing:
        raise DatasetError(f"{path.name} is missing: {', '.join(missing)}. Expected keys: {', '.join(REQUIRED_KEYS)}.")
    return validate(*(raw[k] for k in REQUIRED_KEYS), name=path.stem)


def save_dataset(ds: Dataset, path: str | Path) -> None:
    np.savez_compressed(path, positions=ds.positions, velocities=ds.velocities,
                        frames=ds.frames, track_ids=ds.track_ids, frame_rate=ds.frame_rate)


# ---------------------------------------------------------------- queries

def visible_indices(ds: Dataset, frame: int, trail: int = 0) -> np.ndarray:
    """Detections shown at `frame`, including the previous `trail` frames."""
    return np.flatnonzero((ds.frames <= frame) & (ds.frames >= frame - trail))


def nearest_bubble(ds: Dataset, point, candidates: np.ndarray) -> int | None:
    """Index of the candidate detection closest to `point`, or None."""
    if len(candidates) == 0:
        return None
    d = np.linalg.norm(ds.positions[candidates] - np.asarray(point, dtype=float), axis=1)
    return int(candidates[np.argmin(d)])


def direction_angles(v) -> tuple[float, float]:
    """(azimuth, elevation) in degrees for a velocity vector."""
    vx, vy, vz = (float(c) for c in v)
    azimuth = np.degrees(np.arctan2(vy, vx))
    elevation = np.degrees(np.arctan2(vz, np.hypot(vx, vy)))
    return float(azimuth), float(elevation)


def bubble_info(ds: Dataset, index: int) -> BubbleInfo:
    if not 0 <= index < ds.n_bubbles:
        raise IndexError(f"Bubble index {index} out of range (0 to {ds.n_bubbles - 1}).")
    track = np.flatnonzero(ds.track_ids == ds.track_ids[index])
    track = track[np.argsort(ds.frames[track])]
    steps = np.diff(ds.positions[track], axis=0)
    length = float(np.linalg.norm(steps, axis=1).sum())
    duration = float((ds.frames[track].max() - ds.frames[track].min()) / ds.frame_rate)
    az, el = direction_angles(ds.velocities[index])
    return BubbleInfo(
        index=index,
        track_id=int(ds.track_ids[index]),
        speed=float(ds.speed[index]),
        azimuth_deg=az,
        elevation_deg=el,
        position=tuple(float(x) for x in ds.positions[index]),
        velocity=tuple(float(x) for x in ds.velocities[index]),
        track_length_mm=length,
        track_duration_s=duration,
    )


def region_average(ds: Dataset, lower, upper, indices: np.ndarray | None = None) -> RegionStats:
    """Average speed and direction of detections inside the box [lower, upper]."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if np.any(lower > upper):
        raise ValueError("Each lower corner value must be <= the upper one.")
    idx = np.arange(ds.n_bubbles) if indices is None else np.asarray(indices)
    p = ds.positions[idx]
    inside = idx[np.all((p >= lower) & (p <= upper), axis=1)]
    if len(inside) == 0:
        return RegionStats(0, float("nan"), float("nan"), (0.0, 0.0, 0.0), 0.0)
    v = ds.velocities[inside]
    s = np.linalg.norm(v, axis=1)
    moving = s > 0
    units = v[moving] / s[moving, None]
    mean_unit = units.mean(axis=0) if len(units) else np.zeros(3)
    agreement = float(np.linalg.norm(mean_unit))
    direction = mean_unit / agreement if agreement > 0 else np.zeros(3)
    return RegionStats(len(inside), float(s.mean()), float(s.std()),
                       tuple(float(x) for x in direction), agreement)
