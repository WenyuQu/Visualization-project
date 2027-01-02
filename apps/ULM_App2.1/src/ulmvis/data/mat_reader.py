"""Read and parse the verified single-level MATLAB cell trajectory adapter."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from ulmvis.data.models import RawTrack
from ulmvis.data.discovery import DataSource
from ulmvis.data.mat_format import inspect_mat


@dataclass(frozen=True)
class LoadedTracks:
    tracks: tuple[RawTrack, ...]
    cell_shape: tuple[int, ...]
    total_cells: int
    selected_cell_indices: tuple[int, ...]
    rejected_cells: tuple[dict, ...]
    points_retained: int
    selection_order_cell_indices: tuple[int, ...] = ()


def parse_cells(cells: np.ndarray, source: DataSource, *, max_tracks: int,
                max_points: int, strategy: str, seed: int) -> LoadedTracks:
    """Parse selected cells; return raw N×4 arrays and explicit rejections.

    Cells must be a single-level object ndarray. MATLAB linear indices use
    column-major order and are retained as one-based IDs, even for rejects.
    Empty [] and empty (0,4) cells are retained. No transpose, nested unwrap,
    sorting, point deletion, or partial-track clipping is performed.
    max_tracks caps inspected cells, max_points caps retained rows; limits
    take effect ONLY after loadmat has instantiated the entire cell variable.
    Invalid/non-numeric shapes and whole tracks exceeding budget are rejected
    with reasons. Raise ValueError for a non-cell top-level object or options.
    """
    if not isinstance(cells, np.ndarray) or cells.dtype != object:
        raise ValueError("Expected a single-level MATLAB cell object array")
    if max_tracks <= 0 or max_points < 0:
        raise ValueError("max_tracks must be positive and max_points nonnegative")
    count = min(max_tracks, cells.size)
    if strategy == "seeded_random":
        indices = np.sort(np.random.default_rng(seed).choice(cells.size, count, replace=False))
    elif strategy == "seeded_prefix":
        indices = np.random.default_rng(seed).permutation(cells.size)[:count]
    elif strategy == "first":
        indices = np.arange(count)
    else:
        raise ValueError(f"Unsupported sampling strategy: {strategy}")
    selection_order = tuple(int(i) + 1 for i in indices)
    indices = np.sort(indices)
    tracks, rejected, points = [], [], 0
    flat = cells.ravel(order="F")
    for index in indices:
        index = int(index)
        value = flat[index]
        cell_index = index + 1
        reason = None
        if (not isinstance(value, np.ndarray) or
            not np.issubdtype(value.dtype, np.number) or
            np.issubdtype(value.dtype, np.complexfloating) or value.dtype == np.bool_):
            reason = "non_real_numeric_or_nested_cell"
        elif value.shape == (0, 0):
            value = np.empty((0, 4), dtype=value.dtype)
        elif value.ndim != 2 or value.shape[1] != 4:
            reason = "expected_N_by_4_without_transpose"
        if reason is None and points + value.shape[0] > max_points:
            reason = "whole_track_exceeds_remaining_point_budget"
        if reason is not None:
            rejected.append({"cell_index": cell_index, "reason": reason,
                             "shape": list(getattr(value, "shape", ())),
                             "dtype": str(getattr(value, "dtype", type(value).__name__))})
            continue
        tracks.append(RawTrack(
            source.source_file, source.block_id,
            f"{source.source_file}::{cell_index}", cell_index,
            tuple(int(v) + 1 for v in np.unravel_index(index, cells.shape, order="F")),
            value, tuple(flat[index].shape),
        ))
        points += value.shape[0]
    return LoadedTracks(tuple(tracks), tuple(cells.shape), cells.size,
                        tuple(int(i) + 1 for i in indices), tuple(rejected), points, selection_order)


def load_tracks(path: Path, source: DataSource, *, variable: str, max_tracks: int,
                max_points: int, strategy: str, seed: int,
                inspection: dict | None = None) -> LoadedTracks:
    """Load the explicit cell variable in a verified Level-5 MAT file.

    Returns sampled raw trajectories [z,x,y,time_ms]. It is NOT a streaming
    reader: max_tracks/max_points only cap parsing/retention after full loading.
    Raise ValueError if the named variable is absent or not a MATLAB cell.
    """
    inspection = inspection or inspect_mat(path, variable)
    if inspection["format"] != "matlab_level5" or inspection["target_variable"] != variable:
        raise ValueError("Inspection does not match the Level-5 target variable")
    content = loadmat(path, variable_names=[variable], squeeze_me=False,
                      struct_as_record=True, appendmat=False,
                      verify_compressed_data_integrity=True)
    return parse_cells(content[variable], source, max_tracks=max_tracks,
                       max_points=max_points, strategy=strategy, seed=seed)

