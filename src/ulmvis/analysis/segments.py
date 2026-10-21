"""Use A's original-row validity to prepare unambiguous queryable segments."""

from dataclasses import dataclass
import numpy as np

from ulmvis.data.models import Track


@dataclass(frozen=True)
class ValidSegment:
    """Original contiguous rows [start,stop); inclusive time support in seconds."""

    start: int
    stop: int
    segment_id: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class PreparedTrajectory:
    """Original Track and a time lookup index; source arrays are never sorted."""

    track: Track
    segments: tuple[ValidSegment, ...]
    interval_starts_s: np.ndarray
    rejected_reason: str | None
    statistics: dict


def split_valid_segments(track: Track) -> PreparedTrajectory:
    """Split on invalid rows/edges, rejecting overlapping closed time intervals.

    Isolated valid samples are singleton segments, active only at exact time.
    Nonpositive dt/gaps/NaN cannot be bridged. A track with multiple possible
    heads at ANY time is conservatively excluded in full, preserving raw data.
    Only disjoint segment intervals are indexed in time order; no stored rows,
    coordinates, timestamps or segment identities are reordered/repaired.
    Missing/inconsistent A masks cause explicit rejection. No interpolation.
    """
    n = len(track.time_s)
    valid = track.valid_samples & np.isfinite(track.xyz_mm).all(axis=1) & np.isfinite(track.time_s)
    stats = {"stored_samples": n, "valid_samples": int(valid.sum()),
             "invalid_samples": int((~valid).sum()), "invalid_edges": 0, "singleton_segments": 0}
    reason = None
    segments: list[ValidSegment] = []
    if n == 0:
        reason = "no_valid_samples"
    elif track.valid_edges is None:
        reason = "missing_A_continuity_validation"
    else:
        edges = track.valid_edges
        stats["invalid_edges"] = int((~edges).sum())
        with np.errstate(invalid="ignore"):
            dt = np.diff(track.time_s)
        if np.any(edges & (~valid[:-1] | ~valid[1:] | ~np.isfinite(dt) | (dt <= 0))):
            reason = "inconsistent_A_continuity_mask"
        else:
            starts = np.flatnonzero(valid & np.r_[True, ~edges])
            ends = np.flatnonzero(valid & np.r_[~edges, True])
            for start, end in zip(starts, ends, strict=True):
                start, end = int(start), int(end)
                segment_id = f"{track.track_id}::rows::{track.source_sample_indices[start]}-{track.source_sample_indices[end]}"
                segments.append(ValidSegment(start, end + 1, segment_id,
                                             float(track.time_s[start]), float(track.time_s[end])))
            stats["singleton_segments"] = sum(s.stop - s.start == 1 for s in segments)
            segments.sort(key=lambda s: (s.start_s, s.end_s))
            if any(b.start_s <= a.end_s for a, b in zip(segments, segments[1:])):
                reason = "overlapping_valid_time_segments"
            elif not segments:
                reason = "no_valid_samples"
    stats["segments_found"] = len(segments)
    stats["rejected_reason"] = reason
    if reason is not None:
        segments = []
    starts_array = np.array([s.start_s for s in segments], dtype=np.float64)
    starts_array.flags.writeable = False
    return PreparedTrajectory(track, tuple(segments), starts_array, reason, stats)

