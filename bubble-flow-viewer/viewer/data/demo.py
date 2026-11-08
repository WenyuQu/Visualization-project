"""A small synthetic dataset so the app runs without real data.

Bubbles travel along a made-up vessel tree; speed is faster in wide
branches and pulses with a simulated heartbeat. It is for development
only and does not represent real measurements.
"""

from __future__ import annotations

import numpy as np

from .dataset import Dataset, validate

# Centrelines (mm) and a relative speed for each branch.
_BRANCHES = [
    (np.array([[0, 0, 20], [10, 1, 20], [20, 2, 21], [30, 1, 21], [40, 0, 20]], float), 1.0),
    (np.array([[10, 1, 20], [12, 6, 22], [14, 12, 25], [16, 18, 26]], float), 0.6),
    (np.array([[20, 2, 21], [21, -4, 19], [23, -10, 17], [26, -16, 16]], float), 0.7),
    (np.array([[30, 1, 21], [33, 6, 18], [36, 11, 15], [39, 15, 13]], float), 0.5),
    (np.array([[14, 12, 25], [18, 13, 28], [22, 14, 30]], float), 0.35),
    (np.array([[23, -10, 17], [27, -11, 14], [31, -12, 12]], float), 0.35),
]


def _point_and_tangent(line: np.ndarray, s: np.ndarray):
    """Positions and unit tangents at arc lengths s along a polyline."""
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    s = np.clip(s, 0, cum[-1])
    pts = np.column_stack([np.interp(s, cum, line[:, k]) for k in range(3)])
    seg_idx = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(seg) - 1)
    tangents = np.diff(line, axis=0)[seg_idx] / seg[seg_idx, None]
    return pts, tangents, cum[-1]


def make_demo_dataset(n_tracks: int = 1500, n_frames: int = 120,
                      frame_rate: float = 40.0, peak_speed: float = 60.0,
                      seed: int = 0) -> Dataset:
    rng = np.random.default_rng(seed)
    beat_frames = frame_rate / 1.2          # about 72 beats per minute
    pos, vel, frm, tid = [], [], [], []
    weights = np.array([len(b[0]) for b in _BRANCHES], float)
    weights /= weights.sum()

    for track in range(n_tracks):
        line, rel_speed = _BRANCHES[rng.choice(len(_BRANCHES), p=weights)]
        length = _point_and_tangent(line, np.zeros(1))[2]
        start = int(rng.integers(0, n_frames - 5))
        dur = int(rng.integers(5, 20))
        f = np.arange(start, min(start + dur, n_frames))
        phase = (f % beat_frames) / beat_frames
        pulse = 0.55 + 0.45 * np.exp(-((phase - 0.2) / 0.12) ** 2)
        speed = peak_speed * rel_speed * pulse
        s = rng.uniform(0, length) + np.cumsum(speed / frame_rate)
        keep = s <= length
        if keep.sum() < 2:
            continue
        p, t, _ = _point_and_tangent(line, s[keep])
        p += rng.normal(0, 0.15, p.shape)      # localisation noise
        pos.append(p)
        vel.append(t * speed[keep, None])
        frm.append(f[keep])
        tid.append(np.full(keep.sum(), track))

    return validate(np.vstack(pos), np.vstack(vel), np.concatenate(frm),
                    np.concatenate(tid), frame_rate, name="Demo data")
