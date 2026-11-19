"""The observed microbubbles: every detection from the MAT file, at its own time and place.

Source is the preprocessed track dataset, which keeps every row of the MAT file (only
columns z,x,y → x,y,z and ms → s). Nothing is interpolated, split, smoothed or simulated:
at time t each track that is being observed is drawn at its most recent detection
(time ≤ t). A detection stays on screen until the track's next detection, and the last
one for one frame interval, so a bubble seen once still appears once. Trails are that
track's previous real detections. Rows with non-finite values are skipped, never repaired.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np

TRAIL_DETECTIONS = 3


@dataclass(frozen=True)
class ObservedFrame:
    t: float
    tracks: np.ndarray        # track number (index into ObservedTracks.tracks) per shown bubble
    rows: np.ndarray          # detection index into the concatenated arrays
    xyz: np.ndarray           # exact detected positions (mm)
    trail_xyz: np.ndarray
    trail_tracks: np.ndarray
    trail_age: np.ndarray     # 1 = previous detection, 2 = the one before, ...


class ObservedTracks:
    def __init__(self, tracks):
        xyz, times, ids, rows = [], [], [], []
        self.tracks = []
        for track in tracks:
            keep = np.asarray(track.valid_samples, bool)
            if not keep.any():
                continue
            t = np.asarray(track.time_s, float)[keep]
            order = np.argsort(t, kind="stable")  # display order only; values are untouched
            n = len(self.tracks)
            self.tracks.append(track)
            xyz.append(np.asarray(track.xyz_mm, float)[keep][order])
            times.append(t[order])
            rows.append(np.asarray(track.source_sample_indices)[keep][order])
            ids.append(np.full(int(keep.sum()), n))
        if not self.tracks:
            raise ValueError("No valid detections in the track dataset")
        self.xyz = np.concatenate(xyz)
        self.time_s = np.concatenate(times)
        self.track_of = np.concatenate(ids)
        self.source_rows = np.concatenate(rows)
        counts = np.bincount(self.track_of, minlength=len(self.tracks))
        self.offsets = np.r_[0, np.cumsum(counts)]
        self.first = self.time_s[self.offsets[:-1]]
        self.last = self.time_s[self.offsets[1:]-1]
        steps = np.diff(self.time_s)[np.diff(self.track_of) == 0]
        steps = steps[steps > 0]
        self.frame_interval = float(np.median(steps)) if len(steps) else 1e-3
        self.t0, self.t1 = float(self.first.min()), float(self.last.max()+self.frame_interval)
        self.span = self.t1-self.t0
        self._width = 2*self.span+1.
        self._keys = self.track_of*self._width+(self.time_s-self.t0)
        lengths = np.zeros(len(self.tracks))
        np.add.at(lengths, self.track_of[1:][np.diff(self.track_of) == 0],
                  np.linalg.norm(np.diff(self.xyz, axis=0), axis=1)[np.diff(self.track_of) == 0])
        duration = self.last-self.first
        self.mean_speed_mm_s = np.divide(lengths, duration, out=np.full(len(self.tracks), np.nan), where=duration > 0)

    @property
    def detections(self) -> int:
        return len(self.time_s)

    def time_for(self, t_clock: float, offset_s: float = 0.) -> float:
        return self.t0+float(np.mod(offset_s+t_clock, self.span)) if self.span > 0 else self.t0

    def mean_at_once(self) -> float:
        """Average number of tracks being observed at the same moment (same hold rule as display)."""
        return float(np.sum(self.last-self.first+self.frame_interval)/self.span) if self.span > 0 else 0.

    def frame(self, t: float, trail: int = TRAIL_DETECTIONS) -> ObservedFrame:
        tracks = np.flatnonzero((self.first <= t) & (t < self.last+self.frame_interval))
        latest = np.searchsorted(self._keys, tracks*self._width+(t-self.t0), side="right")-1
        tx, tt, ta = [], [], []
        for j in range(1, trail+1):
            back = latest-j
            ok = back >= self.offsets[tracks]
            tx.append(self.xyz[back[ok]])
            tt.append(tracks[ok])
            ta.append(np.full(int(ok.sum()), j))
        return ObservedFrame(float(t), tracks, latest, self.xyz[latest], np.concatenate(tx) if tx else np.zeros((0, 3)),
                             np.concatenate(tt) if tt else np.zeros(0, int), np.concatenate(ta) if ta else np.zeros(0, int))

    def local_direction(self, rows: np.ndarray) -> np.ndarray:
        """Unit vector from the previous to this detection of the same track (next one for a track's first)."""
        rows = np.asarray(rows)
        prev = np.where((rows > 0) & (self.track_of[np.maximum(rows-1, 0)] == self.track_of[rows]), rows-1, rows)
        last = len(self.track_of)-1
        nxt = np.where((rows < last) & (self.track_of[np.minimum(rows+1, last)] == self.track_of[rows]), rows+1, rows)
        a = np.where((prev != rows)[:, None], self.xyz[prev], self.xyz[rows])
        b = np.where((prev != rows)[:, None], self.xyz[rows], self.xyz[nxt])
        delta = b-a
        norm = np.linalg.norm(delta, axis=1)
        return np.divide(delta, norm[:, None], out=np.zeros_like(delta), where=norm[:, None] > 0)
