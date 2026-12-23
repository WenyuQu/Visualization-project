"""Measured-bubble playback in the run viewer, run by the rat-brain viewer's own code.

From ``rendering/rat_brain_viewer/app`` (unchanged): ``renderer.Dataset`` (its playback cache),
``acquisition.AcquisitionSequence`` (file order with each file's length and rate, frame overlay, clock),
``motion.between_frames`` (straight-line steps between consecutive frames of a track), ``TrackSpeeds``
and ``ramp_channel`` (track-speed colours), the per-track ``hue`` (gold along / blue against / lilac
uncertain on the selection's own reference axis) and ``Renderer`` (the Style menu, see ``styles.py``).
The clock follows its ``viewer.anchor`` / ``sample_interval`` / ``tick``. Needs numba and
opencv-python-headless in the app's environment (``pip install -e ".[viewer]"``).
"""
from __future__ import annotations
from pathlib import Path
import sys

import numpy as np

from .styles import viewer_app

RATES = (.025, .05, .10, .25, 1.)  # its viewer.PLAYBACK_RATES
DEFAULT_RATE = .025
# Its viewer's legend colours for hue 0 / 1 / 2.
DIRECTION = np.array([[0xff, 0xcf, 0x62], [0x64, 0xd6, 0xff], [0xbe, 0xa5, 0xc7]], dtype=np.uint8)
DIRECTION_NAMES = ("along the reference axis", "against the reference axis", "direction uncertain")


def substeps(interval_s: float, rate: float) -> int:
    """Its sample_interval: display steps per source interval (1 above 0.10x)."""
    return max(2, round(60*interval_s/rate)) if rate <= .10 else 1


def verify_playback(folder, *, cancelled=None):
    """Check the compact playback artefacts, without reopening source acquisitions."""
    import hashlib
    import json
    folder = Path(folder).resolve()
    try:
        raw = (folder / "scene.json").read_bytes()
        receipt = folder / "scene.sha256"
        if receipt.is_file() and hashlib.sha256(raw).hexdigest() != receipt.read_text(encoding="ascii").strip():
            raise ValueError("scene.json failed its integrity check")
        meta = json.loads(raw)
        for key in ("points", "index", "speeds"):
            if key == "speeds" and key not in meta:
                continue  # Older scenes derive speeds on demand.
            record = meta[key]
            path = (folder / record["file"]).resolve()
            if not path.is_relative_to(folder) or not path.is_file():
                raise ValueError(f"missing {key}")
            if "bytes" in record and path.stat().st_size != record["bytes"]:
                raise ValueError(f"{path.name} has changed size")
            if "sha256" in record:
                with path.open("rb") as stream:
                    if cancelled is None:
                        digest = hashlib.file_digest(stream, "sha256")
                    else:
                        from concurrent.futures import CancelledError
                        digest = hashlib.sha256()
                        buffer = memoryview(bytearray(1024 * 1024))
                        while size := stream.readinto(buffer):
                            if cancelled.is_set():
                                raise CancelledError()
                            digest.update(buffer[:size])
                    if digest.hexdigest() != record["sha256"]:
                        raise ValueError(f"{path.name} failed its integrity check")
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        raise ValueError(f"Playback cache is incomplete or damaged ({error}). "
                         "Restore the cache or use Render only in a new run.") from error


class RatPlayback:
    def __init__(self, cache: Path, *, cancelled=None):
        verify_playback(cache, cancelled=cancelled)
        app = str(viewer_app())
        if app not in sys.path:
            sys.path.insert(0, app)
        from numba import njit
        from acquisition import AcquisitionSequence, file_clock
        from motion import between_frames
        from renderer import Dataset
        from speed_colour import STOPS, UNKNOWN, TrackSpeeds, ramp_channel
        self.data = Dataset(Path(cache))
        self.sequence = AcquisitionSequence(self.data)
        self._interpolate, self._clock_name = between_frames, file_clock
        self._sample_key = self._sample = None
        self._track_cache = None
        self._speeds = TrackSpeeds()
        self.unknown = UNKNOWN

        @njit(cache=False)
        def speed_rgb(values, out):
            for i in range(len(values)):
                for c in range(3):
                    out[i, c] = ramp_channel(values[i]/STOPS[-1], c)
        self._speed_rgb = speed_rgb
        meta = self.data.meta
        self.names = list(self.sequence.names)
        self.inputs = meta.get("inputs", [])
        self.ends = np.asarray(meta.get("track_ends", []), np.int64)
        self.tracks = int(meta["tracks"])
        self.detections = int(meta["heads"])

    # --- timeline (AcquisitionSequence) ----------------------------------------------------
    def frames(self, ordered: bool) -> int:
        return int(self.sequence.total if ordered else self.sequence.per_file)

    def locate(self, position: int, ordered: bool) -> tuple[int | None, int]:
        """(0-based file or None for the overlay, 1-based frame in the file)."""
        block, local = self.sequence.locate(position, ordered)
        return (block-1 if ordered else None), local

    def interval(self, position: int, ordered: bool) -> tuple[float, bool]:
        """(seconds per source frame, last frame of its file)."""
        seconds, boundary = self.sequence.interval(position, ordered)
        return float(seconds), bool(boundary)

    def clock(self, position: int, phase: float, ordered: bool) -> float:
        return self.sequence.clock(position, phase, ordered)

    def from_seconds(self, seconds: float, ordered: bool) -> float:
        return self.sequence.from_seconds(seconds, ordered)

    def position(self, block: int, local: int) -> int:
        return self.sequence.position(block+1, local)

    def file_start(self, block: int) -> int:
        return int(self.sequence.starts[block])

    def file_frames(self, block: int) -> int:
        return int(self.sequence.lengths[block])

    # --- what is shown ------------------------------------------------------------------
    def source(self, position: int, ordered: bool):
        block, _ = self.sequence.locate(position, ordered)
        return self.sequence.source(block if ordered else 0)

    def _between(self, source, local, phase):
        # The inspector, renderer and picker all need the same immutable displayed
        # heads. Keep only the last interpolation, even while the camera is moving.
        key = (source, local, phase)
        if key != self._sample_key:
            self._sample = self._interpolate(source, local, phase)
            self._sample_key = key
        return self._sample

    def heads(self, position: int, phase: float, ordered: bool):
        """Rows shown now (its POINT records), whether each is between two frames, and the source."""
        source = self.source(position, ordered)
        _, local = self.sequence.locate(position, ordered)
        start, end = int(source.frames[local-1]), int(source.frames[local])
        moved = self._between(source, local, phase)
        if moved is None:
            return np.array(source.rows[start:end]), np.zeros(end-start, bool), source
        rows = moved.rows
        # sample_heads points a moved head's 'prev' at its own measured row in this frame.
        return rows, (rows["prev"] >= start) & (rows["prev"] < end), source

    def colours(self, rows, source, mode: str) -> np.ndarray:
        if mode == "direction":
            return DIRECTION[np.minimum(rows["hue"], 2)]
        return self.speed_rgb(np.asarray(self._speeds.for_source(source))[rows["uid"]])

    def speed_rgb(self, mm_s) -> np.ndarray:
        """Its ramp_channel for given speeds (legend)."""
        values = np.asarray(mm_s, np.float64)
        out = np.empty((len(values), 3), np.float64)
        self._speed_rgb(values, out)
        return np.rint(out).astype(np.uint8)

    def speed(self, uid: int, source) -> float:
        return float(np.asarray(self._speeds.for_source(source))[uid])

    def track_samples(self, uid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Global row numbers, one-based file frames and measured XYZ for one track."""
        # The inspector and white path share one lookup. Never build a whole-run
        # index for a click, or hold a reference to another viewer's dataset.
        if self._track_cache is not None and self._track_cache[0] == uid:
            return self._track_cache[1]
        source = self.data
        seq = self.sequence
        block, _ = self.track_file(uid)
        if not 0 <= block < len(self.names):
            idx = np.empty(0, dtype=np.intp)
        elif seq.order is not None and len(self.names) > 1:
            # File-order playback already has a stable partition by acquisition.
            start, stop = seq.offsets[block:block + 2]
            rows = seq.order[start:stop]
            idx = rows[source.rows["uid"][rows] == uid]
        else:
            idx = np.flatnonzero(source.rows["uid"] == uid)
        samples = (idx, np.searchsorted(source.frames, idx, side="right"),
                   source.rows["p"][idx].astype(float))
        self._track_cache = (uid, samples)
        return samples

    def track_file(self, uid: int) -> tuple[int, int]:
        """(0-based file, 1-based track in that file) of a track identity."""
        if len(self.ends):
            block = int(np.searchsorted(self.ends, uid))
            return block, int(uid-(self.ends[block-1] if block else 0))
        return int(uid//100000)-1, int(uid % 100000)

    def file_label(self, block: int) -> str:
        clock = self._clock_name(self.names[block])
        return self.names[block] if clock == self.names[block] else f"{self.names[block]} ({clock})"
