"""Measured-bubble playback for the run viewer, following the rat-brain viewer (rendering/rat_brain_viewer).

No longer used by the app (kept on request): superseded by the rat-brain viewer's own selection support
(``prepare_bubbles.py``, ``rat_playback.py``).

* **File order**: the run's files play one after another, each over its own frames, without the
  unknown gaps between recordings. **Frame overlay**: the same within-file frame of every file.
* Between two consecutive frames of the same track the position is a straight-line step
  ``a + phase*(b - a)`` (``motion.sample_heads``); no step at missing frames, track ends or file ends.
* Sub-steps and rates as its ``viewer.anchor`` / ``tick``: ``max(2, round(60/(hz*rate)))`` steps per
  frame up to 0.10x (6 at 0.025x and 400 Hz), continuous above.
* Colours: ``speed_colour`` (median 3D step speed, 0-40 mm/s, its five colours, grey when unknown) and
  the flow-direction key of its viewer (gold along, blue against, lilac uncertain).

The rat-brain viewer runs this with numba and Direct3D; here it is numpy for the PyVista view.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np

RATES = (.025, .05, .10, .25, 1.)  # viewer.PLAYBACK_RATES
DEFAULT_RATE = .10
# speed_colour.STOPS / COLOURS / UNKNOWN
STOPS = np.array([0., 12., 22., 31., 40.])
COLOURS = np.array([[61, 98, 182], [38, 150, 210], [70, 204, 176], [223, 205, 110], [255, 207, 62]], dtype=np.uint8)
UNKNOWN = np.array([143, 145, 155], dtype=np.uint8)
# viewer.py legend: gold along the reference axis, blue against it, lilac uncertain (packing.classify 0/1/2)
DIRECTION = np.array([[0xff, 0xcf, 0x62], [0x64, 0xd6, 0xff], [0xbe, 0xa5, 0xc7]], dtype=np.uint8)
DIRECTION_NAMES = ("along the reference axis", "against the reference axis", "direction uncertain")
NO_HUE = 255


def speed_rgb(speed_mm_s: np.ndarray) -> np.ndarray:
    """``speed_colour.ramp_channel`` for every value: piecewise linear over STOPS, saturating at 40."""
    v = np.asarray(speed_mm_s, float)
    known = np.isfinite(v)
    v = np.clip(np.where(known, v, 0.), 0., STOPS[-1])
    rgb = np.stack([np.interp(v, STOPS, COLOURS[:, c].astype(float)) for c in range(3)], axis=-1)
    rgb[~known] = UNKNOWN
    return np.rint(rgb).astype(np.uint8)


def substeps(hz: float, rate: float) -> int:
    return max(2, round(60/(hz*rate))) if rate <= .10 else 1


class MeasuredBubbles:
    def __init__(self, folder: Path):
        folder = Path(folder)
        self.report = json.loads((folder/"measured.json").read_text(encoding="utf-8"))
        with np.load(folder/"measured.npz", allow_pickle=False) as z:
            self.xyz = z["xyz"]
            self.frame = z["frame"]
            self.track = z["track"]
            self.next = z["next"]
            self.speed = z["speed"]
            self.hue = z["hue"]
            self.track_file = z["track_file"]
            self.track_cell = z["track_cell"]
            self.track_length = z["track_length"]
            self.names = [str(n) for n in z["names"]]
            self.per_file = z["frames_per_file"].astype(np.int64)
            self.frame_ms = z["frame_ms"].astype(float)
        self.direction = bool(self.report.get("direction")) and bool(np.any(self.hue != NO_HUE))
        self.file_start = np.r_[0, np.cumsum(self.per_file)]
        self.total = int(self.file_start[-1])
        self.overlay_frames = int(self.per_file.max()) if len(self.per_file) else 0
        row_file = self.track_file[self.track] if len(self.track) else np.zeros(0, np.int64)
        position = self.file_start[row_file]+self.frame-1  # rows are stored in (file, frame) order
        if np.any(np.diff(position) < 0):
            raise ValueError("measured.npz rows are not in file and frame order")
        self.ordered_offsets = np.r_[0, np.cumsum(np.bincount(position, minlength=self.total))]
        self._overlay = None
        self.first_frame = np.full(len(self.speed), np.iinfo(np.int32).max, np.int64)
        np.minimum.at(self.first_frame, self.track, self.frame)
        # Display time of each file's start in file order: earlier files' durations, gaps excluded.
        self.file_time_s = np.r_[0, np.cumsum(self.per_file*self.frame_ms/1000.)]

    @property
    def detections(self) -> int:
        return len(self.xyz)

    @property
    def tracks(self) -> int:
        return len(self.speed)

    def frames(self, ordered: bool) -> int:
        return self.total if ordered else self.overlay_frames

    def locate(self, position: int, ordered: bool) -> tuple[int | None, int]:
        """1-based timeline position -> (file index or None for overlay, 1-based frame in the file)."""
        if ordered:
            block = int(np.searchsorted(self.file_start, position-1, side="right"))-1
            return block, int(position-self.file_start[block])
        return None, int(position)

    def last_in_file(self, position: int, ordered: bool) -> bool:
        block, local = self.locate(position, ordered)
        return local >= (self.per_file[block] if block is not None else self.overlay_frames)

    def hz(self, position: int, ordered: bool) -> float:
        block, _ = self.locate(position, ordered)
        return 1000./float(self.frame_ms[block if block is not None else 0])

    def rows_at(self, position: int, ordered: bool) -> np.ndarray:
        if ordered:
            lo, hi = self.ordered_offsets[position-1:position+1]
            return np.arange(lo, hi)
        if self._overlay is None:
            order = np.argsort(self.frame, kind="stable")
            offsets = np.r_[0, np.cumsum(np.bincount(self.frame-1, minlength=self.overlay_frames))]
            self._overlay = order, offsets
        order, offsets = self._overlay
        return order[offsets[position-1]:offsets[position]]

    def heads(self, position: int, phase: float, ordered: bool):
        """Rows shown at this moment and their display positions (``motion.sample_heads``)."""
        if not 0. <= phase < 1.:
            raise ValueError("A sub-step must lie within one frame interval.")
        rows = self.rows_at(position, ordered)
        xyz = self.xyz[rows].astype(float)
        moving = np.zeros(len(rows), bool)
        if phase > 0 and len(rows):
            following = self.next[rows]
            moving = following >= 0
            a, b = xyz[moving], self.xyz[following[moving]].astype(float)
            xyz[moving] = a+phase*(b-a)
        return rows, xyz, moving

    def colours(self, tracks: np.ndarray, mode: str) -> np.ndarray:
        if mode == "direction" and self.direction:
            hue = self.hue[tracks]
            rgb = np.tile(UNKNOWN, (len(tracks), 1))
            known = hue != NO_HUE
            rgb[known] = DIRECTION[hue[known]]
            return rgb
        return speed_rgb(self.speed[tracks])

    def time_s(self, position: int, phase: float, ordered: bool) -> float:
        block, local = self.locate(position, ordered)
        dt = self.frame_ms[block if block is not None else 0]/1000.
        return (self.file_time_s[block] if block is not None else 0.)+(local-1+phase)*dt
