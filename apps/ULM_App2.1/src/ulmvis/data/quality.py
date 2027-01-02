"""Flag trajectory defects without repairing or removing source samples."""

from dataclasses import dataclass, replace

import numpy as np

from ulmvis.data.models import Track


@dataclass(frozen=True)
class TrackQuality:
    track_id: str
    samples: int
    empty: bool
    singleton: bool
    nonfinite_rows: int
    nan_values: int
    inf_values: int
    duplicate_time_edges: int
    repeated_time_samples_extra: int
    strictly_increasing_time: bool
    reversed_time_edges: int
    gap_edges: int
    invalid_edges: int


def validate_track(track: Track, *, max_time_gap_s: float) -> tuple[Track, TrackQuality]:
    """Return a continuity-masked copy and quality counts; keep all N rows.

    Edge i joins ONLY original samples i and i+1. It is valid iff both rows
    are finite and 0 < dt <= max_time_gap_s. Duplicates/reversals and gaps are
    reported, never sorted or interpolated. Same positions at different times
    are valid. Empty/single-point tracks are retained with no valid edges.
    Time is seconds; threshold is an explicit QC policy, not a frame rate.
    Raise ValueError for a nonpositive or nonfinite threshold.
    """
    if not np.isfinite(max_time_gap_s) or max_time_gap_s <= 0:
        raise ValueError("max_time_gap_s must be finite and positive")
    with np.errstate(invalid="ignore", over="ignore"):
        dt = np.diff(track.time_s)
    finite_time_edges = np.isfinite(track.time_s[:-1]) & np.isfinite(track.time_s[1:])
    finite_times = track.time_s[np.isfinite(track.time_s)]
    valid = (track.valid_samples[:-1] & track.valid_samples[1:] &
             (dt > 0) & (dt <= max_time_gap_s))
    valid.flags.writeable = False
    quality = TrackQuality(
        track.track_id, len(track.time_s), len(track.time_s) == 0, len(track.time_s) == 1,
        int((~track.valid_samples).sum()),
        int(np.isnan(track.xyz_mm).sum() + np.isnan(track.time_s).sum()),
        int(np.isinf(track.xyz_mm).sum() + np.isinf(track.time_s).sum()),
        int((finite_time_edges & (dt == 0)).sum()),
        int(finite_times.size - np.unique(finite_times).size),
        bool(np.isfinite(track.time_s).all() and (dt > 0).all()),
        int((finite_time_edges & (dt < 0)).sum()),
        int((finite_time_edges & (dt > max_time_gap_s)).sum()), int((~valid).sum()),
    )
    checked = replace(track, valid_edges=valid,
                      processing_records=track.processing_records +
                      (f"preserve_and_flag;max_time_gap_s={max_time_gap_s}",))
    return checked, quality

