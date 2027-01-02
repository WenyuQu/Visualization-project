"""Minimal raw and standardized trajectory contracts."""

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

TimeReference = Literal["global", "block_relative", "track_relative", "unknown"]


@dataclass(frozen=True)
class RawTrack:
    """One selected numeric N×4 cell in original [z,x,y,time_ms] order.

    ``cell_index`` and ``cell_subscripts`` are one-based MATLAB indices.
    Empty MATLAB [] cells are represented as (0,4), with their source shape
    retained separately. Arrays reference loaded data and are never modified.
    """

    source_file: str
    block_id: str
    track_id: str
    cell_index: int
    cell_subscripts: tuple[int, ...]
    values: NDArray
    original_shape: tuple[int, ...]


@dataclass(frozen=True)
class Track:
    """One trajectory, preserving source order, time zero, and precision.

    xyz_mm: (N,3), [x,y,z] in mm, original floating precision retained.
    time_s: (N,), seconds, promoted to float64 for the ms conversion.
    source_sample_indices: (N,), zero-based original row indices.
    valid_samples: (N,), finite position AND time, without deleting rows.
    valid_edges: (max(N-1,0),), continuity mask filled by quality validation;
        None means validation has not run and no edge is authorized.
    time_reference describes evidence about the clock, never an inferred offset.
    block_id is only a source grouping. processing_records lists operations.
    """

    source_file: str
    block_id: str
    track_id: str
    cell_index: int
    cell_subscripts: tuple[int, ...]
    xyz_mm: NDArray
    time_s: NDArray[np.float64]
    source_sample_indices: NDArray[np.int64]
    valid_samples: NDArray[np.bool_]
    time_reference: TimeReference = "unknown"
    valid_edges: NDArray[np.bool_] | None = None
    original_dtype: str = ""
    original_shape: tuple[int, ...] = ()
    processing_records: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        n = len(self.time_s)
        if self.xyz_mm.shape != (n, 3):
            raise ValueError("xyz_mm must have shape (N,3), matching time_s")
        for name in ("time_s", "source_sample_indices", "valid_samples"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have shape (N,)")
        if self.valid_edges is not None and self.valid_edges.shape != (max(n - 1, 0),):
            raise ValueError("valid_edges must have shape (max(N-1,0),)")
        if self.time_reference not in ("global", "block_relative", "track_relative", "unknown"):
            raise ValueError("Unsupported time_reference")

