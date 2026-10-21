"""Verify explicit cell parsing, provenance, rejection, and bounded selection."""

import numpy as np
import pytest
from scipy.io import savemat

from ulmvis.data.mat_format import detect_mat_format, inspect_mat
from ulmvis.data.mat_reader import load_tracks, parse_cells


def test_cell_order_and_provenance(cells, source):
    loaded = parse_cells(cells, source, max_tracks=4, max_points=20, strategy="first", seed=1)
    assert loaded.cell_shape == (2, 2)
    assert loaded.total_cells == 4
    assert loaded.selected_cell_indices == (1, 2, 3, 4)
    assert [track.cell_subscripts for track in loaded.tracks] == [(1, 1), (2, 1), (1, 2), (2, 2)]
    assert [track.track_id for track in loaded.tracks] == [f"synthetic.mat::{i}" for i in range(1, 5)]
    assert loaded.tracks[1].values.shape == (0, 4)
    assert loaded.tracks[1].original_shape == (0, 0)
    assert loaded.points_retained == 5
    assert all(t.source_file == "synthetic.mat" and t.block_id == "synthetic.mat" for t in loaded.tracks)


def test_real_mat_fixture_preserves_cell_shapes(mat_file, source):
    inspection = inspect_mat(mat_file, "tracks")
    loaded = load_tracks(mat_file, source, variable="tracks", max_tracks=4, max_points=20,
                         strategy="first", seed=0, inspection=inspection)
    assert inspection["format"] == "matlab_level5"
    assert loaded.tracks[0].values.dtype == np.float32
    assert loaded.tracks[2].values.shape == (1, 4)
    assert loaded.cell_shape == (2, 2)


@pytest.mark.parametrize("bad", [
    np.ones((4, 8)), np.ones(4), np.array([["a", "b", "c", "d"]]),
    np.ones((1, 4), dtype=complex), np.ones((1, 4), dtype=bool),
    np.empty((1, 1), dtype=object), np.empty((0, 3)),
])
def test_reject_non_numeric_nested_and_transposed_cells(source, bad):
    cells = np.empty((1, 1), dtype=object)
    cells[0, 0] = bad
    loaded = parse_cells(cells, source, max_tracks=1, max_points=20, strategy="first", seed=0)
    assert not loaded.tracks
    assert loaded.rejected_cells[0]["cell_index"] == 1


def test_point_budget_rejects_whole_track_and_keeps_later_small_track(cells, source):
    loaded = parse_cells(cells, source, max_tracks=4, max_points=1, strategy="first", seed=0)
    assert [t.cell_index for t in loaded.tracks] == [2, 3]
    assert loaded.points_retained == 1
    assert [r["cell_index"] for r in loaded.rejected_cells] == [1, 4]
    assert all(r["reason"] == "whole_track_exceeds_remaining_point_budget" for r in loaded.rejected_cells)
    assert cells[0, 0].shape == (2, 4)


def test_seeded_selection_is_repeatable_and_caps_inspected_cells(source):
    cells = np.empty((1, 100), dtype=object)
    for i in range(100):
        cells[0, i] = np.array([[1, 2, 3, i]])
    args = dict(max_tracks=12, max_points=20, strategy="seeded_random", seed=19)
    a, b = parse_cells(cells, source, **args), parse_cells(cells, source, **args)
    assert a.selected_cell_indices == b.selected_cell_indices
    assert len(a.tracks) == 12
    assert a.selected_cell_indices != tuple(range(1, 13))


def test_numeric_N4_top_level_is_not_guessed_as_tracks(tmp_path):
    path = tmp_path / "numeric.mat"
    savemat(path, {"arbitrary": np.ones((5, 4))})
    with pytest.raises(ValueError, match="explicit cell"):
        inspect_mat(path, "tracks")
    with pytest.raises(ValueError, match="explicit cell"):
        inspect_mat(path, "arbitrary")


def test_hdf5_is_detected_then_explicitly_refused(tmp_path):
    path = tmp_path / "v73.mat"
    path.write_bytes(b"MATLAB 7.3 MAT-file" + b" " * 495 + b"\x89HDF\r\n\x1a\n")
    assert detect_mat_format(path) == "matlab_v7.3_hdf5"
    with pytest.raises(NotImplementedError, match="HDF5"):
        inspect_mat(path, "tracks")

