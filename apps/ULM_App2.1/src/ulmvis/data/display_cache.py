"""Immutable D8-V snapshots with bounded, verified reads; no motion in the UI."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, fields
from pathlib import Path
from threading import RLock
import numpy as np

from .display import DisplayFrame, Snapshot
from ulmvis.common.io import read_json, sha256

SCHEMA = "d8r-display-cache-1.0"


def readonly_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    for value in arrays.values():
        if value.dtype.kind not in "fiu":
            raise ValueError("Numeric arrays required")
        value.flags.writeable = False
    return arrays


class DisplayCache:
    """Two-frame / 64 MiB LRU, SHA verification before decoding each disk read."""

    def __init__(self, directory: Path, *, root: Path, capacity_frames: int = 2, capacity_bytes: int = 64*1024**2):
        root = root.resolve()
        self.directory = directory.resolve()
        if not self.directory.is_relative_to(root):
            raise ValueError("Cache must stay within the project")
        self.manifest = read_json(self.directory / "manifest.json")
        if self.manifest["schema"] != SCHEMA:
            raise ValueError("Unsupported D8-R display cache")
        if capacity_frames < 1 or capacity_bytes < 1:
            raise ValueError("Positive cache bounds required")
        for relative, digest in self.manifest["source_identity"].items():
            source = (root / relative).resolve()
            if not source.is_relative_to(root) or sha256(source) != digest:
                raise ValueError(f"Source identity changed: {relative}")
        for name in ("viewer_config.json", "static.npz"):
            if sha256(self.directory / name) != self.manifest["payload_sha256"][name]:
                raise ValueError(f"Display payload changed: {name}")
        self.config = read_json(self.directory / "viewer_config.json")
        self.static = readonly_npz(self.directory / "static.npz")
        self.records = self.manifest["frames"]
        self.data_times_s = np.array([r["t_sim_s"] for r in self.records], dtype=float)
        self.data_times_s.flags.writeable = False
        if (len(self.records) != self.config["frame_count"] or not len(self.records)
                or not np.isfinite(self.data_times_s).all() or not np.all(np.diff(self.data_times_s) > 0)):
            raise ValueError("Incomplete/nonmonotonic time grid")
        for index, record in enumerate(self.records):
            path = self.directory / "frames" / f"{index:05d}.npz"
            if not path.is_file() or path.stat().st_size != record["bytes"]:
                raise ValueError(f"Missing/incomplete cached frame: {index}")
        self.capacity_frames, self.capacity_bytes = capacity_frames, capacity_bytes
        self._lru: OrderedDict[int, Snapshot] = OrderedDict()
        self._bytes = 0
        self._lock = RLock()
        self.closed = False
        self.reads = self.hits = 0

    def get_frame(self, index: int) -> Snapshot:
        with self._lock:
            if self.closed:
                raise RuntimeError("Cache is closed")
            if type(index) is not int or not 0 <= index < len(self.records):
                raise IndexError(index)
            if index in self._lru:
                self.hits += 1
                self._lru.move_to_end(index)
                return self._lru[index]
            record = self.records[index]
            path = self.directory / "frames" / f"{index:05d}.npz"
            if sha256(path) != record["sha256"]:
                raise ValueError(f"Cached frame changed: {index}")
            arrays = readonly_npz(path)
            expected = {f.name for f in fields(DisplayFrame)} | {"tail_xyz", "tail_paths", "tail_alpha"}
            if set(arrays) != expected:
                raise ValueError("Cached frame fields differ")
            frame = DisplayFrame(**{f.name: float(arrays[f.name]) if f.name == "t_sim_s" else arrays[f.name]
                                   for f in fields(DisplayFrame)})
            tails = tuple(arrays[name] for name in ("tail_xyz", "tail_paths", "tail_alpha"))
            n = len(frame.path_indices)
            if (frame.positions_mm.shape != (n, 3) or frame.tangents.shape != (n, 3)
                    or frame.t_sim_s != self.data_times_s[index] or n != self.config["particle_count"]
                    or any(getattr(frame, f.name).shape != (n,) for f in fields(frame)
                           if f.name not in ("t_sim_s", "positions_mm", "tangents"))
                    or tails[0].shape != (len(tails[1]), 3) or tails[2].shape != tails[1].shape
                    or not all(np.isfinite(a).all() for a in arrays.values())):
                raise ValueError("Invalid scientific snapshot alignment")
            value = Snapshot(frame, tails)
            if value.nbytes > self.capacity_bytes:
                raise ValueError("One snapshot exceeds cache byte budget")
            while self._lru and (len(self._lru) >= self.capacity_frames or self._bytes+value.nbytes > self.capacity_bytes):
                _, old = self._lru.popitem(last=False)
                self._bytes -= old.nbytes
            self._lru[index] = value
            self._bytes += value.nbytes
            self.reads += 1
            return value

    def statistics(self) -> dict:
        with self._lock:
            return {"frames": len(self._lru), "bytes": self._bytes, "reads": self.reads,
                    "hits": self.hits, "closed": self.closed}

    def close(self) -> None:
        with self._lock:
            self._lru.clear()
            self._bytes = 0
            self.closed = True
