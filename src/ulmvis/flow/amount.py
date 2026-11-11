"""How many moving particles to show, relative to the real number of bubbles at a time.

The animation runs up to ``particle_budget`` synthetic particles on every guide path at
once. In the recording each track exists only during its own time window, so far fewer
bubbles are present at any moment. "Original" (x1) is the time-averaged number of tracked
bubbles present at once: sum of track durations / recording span. Higher levels show a
stable subset of the existing particles; nothing is simulated or moved differently.
"""
from __future__ import annotations
from dataclasses import replace

import numpy as np

LEVELS = (1, 10, 100, 1000)


def real_bubbles_at_once(records: list[dict]) -> float:
    """Mean number of source tracks present at the same time, per recording file."""
    by_file: dict[str, list[dict]] = {}
    for r in records:
        by_file.setdefault(r.get("source_member", ""), []).append(r)
    total = 0.
    for rows in by_file.values():
        start = min(r["t_data_start_s"] for r in rows)
        end = max(r["t_data_end_s"] for r in rows)
        span = end-start
        if span > 0:
            total += sum(r["duration_data_s"] for r in rows)/span
    return total


def stable_unit(slots: np.ndarray) -> np.ndarray:
    """ID-stable value in [0, 1) per particle slot (independent of order and frame)."""
    x = np.asarray(slots, dtype=np.uint64)+np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64)/float(1 << 53)


def slot_mask(slot_count: int, target: float) -> np.ndarray:
    """Nested subsets: a larger target always contains every slot of a smaller one."""
    if slot_count <= 0:
        return np.zeros(0, bool)
    fraction = min(1., max(0., target)/slot_count)
    return stable_unit(np.arange(slot_count)) < fraction


def thin_snapshot(snapshot, mask: np.ndarray):
    """Snapshot with only the chosen slots, and only the tails of paths that keep a particle."""
    frame = snapshot.frame
    if mask.all():
        return snapshot
    if len(mask) != len(frame.path_indices):
        raise ValueError("Slot mask does not match the frame")
    fields = {name: getattr(frame, name)[mask] for name in frame.__dataclass_fields__
              if isinstance(getattr(frame, name), np.ndarray) and len(getattr(frame, name)) == len(mask)}
    thinned = replace(frame, **fields)
    xyz, paths, alpha = snapshot.tails
    kept_paths = np.zeros(int(max(paths.max(initial=-1), frame.path_indices.max(initial=-1)))+1, bool)
    kept_paths[frame.path_indices[mask]] = True
    keep_tail = kept_paths[paths]
    return replace(snapshot, frame=thinned, tails=(xyz[keep_tail], paths[keep_tail], alpha[keep_tail]))
