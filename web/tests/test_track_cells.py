"""Tests for reading benchmark track files: a cell array of [z, x, y, time_ms] tracks."""

import numpy as np
import pytest
from scipy.io import savemat

from viewer.data import DatasetError, load_dataset
from viewer.data.track_cells import dataset_from_cells, default_name, track_velocities


def cells(*tracks):
    out = np.empty((1, len(tracks)), dtype=object)
    for i, t in enumerate(tracks):
        out[0, i] = np.asarray(t, dtype=float)
    return out


# A bubble moving +1 mm in x every 1 ms (= 1000 mm/s), at z = 5.
STRAIGHT = [[5, 0, 0, 0], [5, 1, 0, 1], [5, 2, 0, 2], [5, 3, 0, 3]]


def test_columns_are_reordered_to_xyz():
    ds = dataset_from_cells(cells(STRAIGHT))
    np.testing.assert_allclose(ds.positions[0], [0, 0, 5])     # x, y, z


def test_velocity_from_positions_and_times():
    ds = dataset_from_cells(cells(STRAIGHT))
    np.testing.assert_allclose(ds.velocities, [[1000, 0, 0]] * 4)
    assert ds.frame_rate == pytest.approx(1000)


def test_irregular_times_still_give_correct_speed():
    t = np.array([0, 0.5, 2.0, 2.3])                 # ms, uneven spacing
    track = np.column_stack([np.zeros(4), 2 * t, np.zeros(4), t])   # x = 2 mm per ms
    ds = dataset_from_cells(cells(track))
    np.testing.assert_allclose(ds.speed, 2000)


def test_repeated_time_stamp_does_not_crash():
    v = track_velocities(np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0.0]]),
                         np.array([0, 0.001, 0.001]))
    assert np.isfinite(v).all()


def test_single_point_track_and_empty_cells():
    ds = dataset_from_cells(cells(STRAIGHT, [[1, 1, 1, 0]], np.zeros((0, 4))))
    assert ds.n_bubbles == 5
    assert len(np.unique(ds.track_ids)) == 2


def test_wrong_column_count_gives_clear_error():
    with pytest.raises(DatasetError, match="expected"):
        dataset_from_cells(cells([[1, 2, 3]]))


def test_load_dataset_reads_track_mat(tmp_path):
    folder = tmp_path / "Y_no_plaque" / "N050" / "observed" / "tracks"
    folder.mkdir(parents=True)
    path = folder / "tracks_001.mat"
    savemat(path, {"tracks": cells(STRAIGHT, STRAIGHT)})
    ds = load_dataset(path)
    assert ds.n_bubbles == 8
    assert ds.name == "Y_no_plaque · N050 · observed"


def test_default_name_without_benchmark_layout(tmp_path):
    assert default_name(tmp_path / "my_tracks.mat") == "my_tracks"


def test_resample_tracks_is_even_along_length():
    from viewer.render.scene import resample_tracks
    # one detection cluster at the start (slow bubble), then a jump: resampling ignores clustering
    track = [[0, 0, 0, 0], [0, 0.001, 0, 1], [0, 0.002, 0, 2], [0, 1, 0, 3]]
    pts = resample_tracks(dataset_from_cells(cells(track)), step=0.1)
    gaps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert gaps.max() <= 0.1 + 1e-9
    assert len(pts) == 11
