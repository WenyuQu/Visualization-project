"""Compact independent measured polylines and vectorized bounded arc evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from functools import cached_property
import numpy as np


@dataclass(frozen=True)
class PathBank:
    xyz_mm: np.ndarray
    time_data_s: np.ndarray
    source_rows: np.ndarray
    vertex_s_mm: np.ndarray
    offsets: np.ndarray
    edge_left: np.ndarray
    edge_offsets: np.ndarray
    length_mm: np.ndarray
    duration_data_s: np.ndarray
    V_total_representative: np.ndarray
    V_total_measured: np.ndarray
    path_cell: np.ndarray

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            array = np.asarray(getattr(self, name))
            array.flags.writeable = False
            object.__setattr__(self, name, array)
        n = len(self.length_mm)
        if (self.offsets.shape != (n+1,) or self.edge_offsets.shape != (n+1,)
                or np.any(np.diff(self.offsets) < 2) or np.any(np.diff(self.edge_offsets) < 1)
                or np.any(self.length_mm <= 0) or np.any(self.duration_data_s <= 0)
                or not np.isfinite(self.V_total_representative).all()
                or np.any(self.V_total_representative <= 0)):
            raise ValueError("Positive finite moving paths and consistent offsets required")

    @cached_property
    def arc_search_brackets(self) -> np.ndarray:
        """Read-only acceleration index; exact original edges still determine xyz.

        Sixty-four coarse arc bins ONLY bracket a subsequent exact search;
        positions/speeds are never quantized or interpolated across bins.
        This execution cache is derived from immutable geometry once per bank.
        """
        table = np.empty((len(self.length_mm), 65), dtype=np.int64)
        fractions = np.linspace(0., 1., 65)
        for path, length in enumerate(self.length_mm):
            start, stop = self.edge_offsets[path:path+2]
            arcs = self.vertex_s_mm[self.edge_left[start:stop]]
            table[path] = start+np.maximum(0, np.searchsorted(arcs, fractions*length, side="right")-1)
        table.flags.writeable = False
        return table

    def evaluate(self, paths: np.ndarray, arc_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return xyz, forward unit tangent, packed original left-vertex indices.

        Batched binary search uses local unnormalized arc values, avoiding a
        large composite float key. Repeated positions retain dt/rows; only
        positive-length edges take part in spatial lookup. No extrapolation.
        """
        paths, arc = np.asarray(paths), np.asarray(arc_mm, dtype=float)
        if (paths.ndim != 1 or paths.dtype.kind not in "iu" or paths.shape != arc.shape
                or np.any(paths < 0) or np.any(paths >= len(self.length_mm))
                or not np.isfinite(arc).all()):
            raise ValueError("Aligned valid integer path IDs and finite arcs required")
        if np.any(arc < 0) or np.any(arc > self.length_mm[paths]):
            raise ValueError("Arc outside measured path endpoints")
        bins = np.minimum((arc/self.length_mm[paths]*64).astype(np.int64), 63)
        table = self.arc_search_brackets
        # One neighbor on each side protects floating bin-boundary rounding.
        lo = np.maximum(table[paths, bins]-1, self.edge_offsets[paths])
        hi = np.minimum(table[paths, bins+1]+2, self.edge_offsets[paths+1])
        active = np.flatnonzero(lo < hi)
        while len(active):
            mid = (lo[active]+hi[active])//2
            right = self.vertex_s_mm[self.edge_left[mid]] <= arc[active]
            lo[active[right]] = mid[right]+1
            hi[active[~right]] = mid[~right]
            active = active[lo[active] < hi[active]]
        left = self.edge_left[np.maximum(lo-1, self.edge_offsets[paths])]
        delta = self.xyz_mm[left+1] - self.xyz_mm[left]
        distance = np.linalg.norm(delta, axis=1)
        alpha = (arc-self.vertex_s_mm[left]) / distance
        xyz = self.xyz_mm[left] + alpha[:, None] * delta
        return xyz, delta/distance[:, None], left

    def save(self, path: Path) -> None:
        with path.open("xb") as stream:
            np.savez_compressed(stream, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    @classmethod
    def load(cls, path: Path) -> PathBank:
        with np.load(path, allow_pickle=False) as data:
            return cls(**{key: data[key] for key in cls.__dataclass_fields__})


def pack_paths(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]]) -> PathBank:
    """Pack original finite contiguous vertices; speed=L/sum(original positive dt)."""
    arrays: dict[str, list] = {k: [] for k in ("xyz_mm", "time_data_s", "source_rows", "vertex_s_mm",
                                                 "edge_left", "V_total_measured")}
    offsets, edge_offsets, lengths, durations, cells = [0], [0], [], [], []
    for xyz, times, rows, cell in parts:
        xyz, times, rows = np.asarray(xyz, float), np.asarray(times, float), np.asarray(rows, np.int64)
        if (xyz.shape != (len(times), 3) or len(times) < 2 or rows.shape != times.shape
                or not np.isfinite(xyz).all() or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0) or np.any(np.diff(rows) != 1)):
            raise ValueError("Only original consecutive finite rows with positive dt")
        distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        arc = np.r_[0., np.cumsum(distance)]
        if not arc[-1] > 0 or not np.isfinite(arc[-1]):
            raise ValueError("Zero/nonfinite length is not a moving path")
        speed = distance/np.diff(times)
        measured = np.r_[speed[0], (speed[:-1]+speed[1:])/2, speed[-1]]
        positive = np.flatnonzero(distance > 0)
        for key, value in (("xyz_mm", xyz), ("time_data_s", times), ("source_rows", rows),
                           ("vertex_s_mm", arc), ("edge_left", positive+offsets[-1]),
                           ("V_total_measured", measured)):
            arrays[key].append(value)
        offsets.append(offsets[-1]+len(times)); edge_offsets.append(edge_offsets[-1]+len(positive))
        lengths.append(arc[-1]); durations.append(np.diff(times).sum()); cells.append(cell)
    if not parts:
        raise ValueError("No positive reliable guide paths")
    lengths, durations = np.array(lengths), np.array(durations)
    return PathBank(**{k: np.concatenate(v) for k, v in arrays.items()}, offsets=np.array(offsets),
                    edge_offsets=np.array(edge_offsets), length_mm=lengths, duration_data_s=durations,
                    V_total_representative=lengths/durations, path_cell=np.array(cells))
