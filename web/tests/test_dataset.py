import math

import numpy as np
import pytest

from viewer.data import (DatasetError, bubble_info, direction_angles, load_dataset,
                         make_demo_dataset, nearest_bubble, region_average, save_dataset,
                         validate, visible_indices)


def tiny_dataset():
    """Two tracks of two detections each, easy to check by hand."""
    positions = [[0, 0, 0], [1, 0, 0], [5, 5, 5], [5, 6, 5]]
    velocities = [[10, 0, 0], [10, 0, 0], [0, 20, 0], [0, 20, 0]]
    frames = [0, 1, 0, 1]
    track_ids = [0, 0, 1, 1]
    return validate(positions, velocities, frames, track_ids, frame_rate=10)


# ---------------------------------------------------------------- validation

def test_valid_dataset_properties():
    ds = tiny_dataset()
    assert ds.n_bubbles == 4
    assert ds.n_frames == 2
    np.testing.assert_allclose(ds.speed, [10, 10, 20, 20])


@pytest.mark.parametrize("bad, message", [
    (dict(positions=[[0, 0]]), "positions"),
    (dict(velocities=[[1, 2]]), "velocities"),
    (dict(frames=[0, 1]), "one per bubble"),
    (dict(frame_rate=0), "frame_rate"),
    (dict(positions=[[0, 0, np.nan]]), "NaN"),
])
def test_invalid_input_gives_clear_error(bad, message):
    args = dict(positions=[[0, 0, 0]], velocities=[[1, 0, 0]], frames=[0],
                track_ids=[0], frame_rate=10)
    args.update(bad)
    with pytest.raises(DatasetError, match=message):
        validate(**args)


# ---------------------------------------------------------------- loading

def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "data.npz"
    save_dataset(tiny_dataset(), path)
    loaded = load_dataset(path)
    np.testing.assert_allclose(loaded.positions, tiny_dataset().positions)
    assert loaded.name == "data"


def test_missing_file(tmp_path):
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.npz")


def test_missing_key(tmp_path):
    path = tmp_path / "partial.npz"
    np.savez(path, positions=np.zeros((1, 3)))
    with pytest.raises(DatasetError, match="missing"):
        load_dataset(path)


def test_unsupported_extension(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("x")
    with pytest.raises(DatasetError, match="Unsupported"):
        load_dataset(path)


# ---------------------------------------------------------------- queries

def test_direction_angles():
    assert direction_angles([1, 0, 0]) == pytest.approx((0, 0))
    assert direction_angles([0, 1, 0]) == pytest.approx((90, 0))
    assert direction_angles([0, 0, 1])[1] == pytest.approx(90)


def test_bubble_info():
    info = bubble_info(tiny_dataset(), 2)
    assert info.speed == pytest.approx(20)
    assert info.azimuth_deg == pytest.approx(90)
    assert info.track_length_mm == pytest.approx(1)
    assert info.track_duration_s == pytest.approx(0.1)


def test_bubble_info_out_of_range():
    with pytest.raises(IndexError):
        bubble_info(tiny_dataset(), 99)


def test_visible_indices_and_nearest():
    ds = tiny_dataset()
    assert list(visible_indices(ds, frame=1, trail=0)) == [1, 3]
    assert nearest_bubble(ds, [4.9, 6.1, 5], visible_indices(ds, 1)) == 3
    assert nearest_bubble(ds, [0, 0, 0], np.array([], dtype=int)) is None


def test_region_average():
    stats = region_average(tiny_dataset(), lower=[-1, -1, -1], upper=[2, 1, 1])
    assert stats.count == 2
    assert stats.mean_speed == pytest.approx(10)
    assert stats.mean_direction == pytest.approx((1, 0, 0))
    assert stats.agreement == pytest.approx(1)


def test_empty_region_does_not_crash():
    stats = region_average(tiny_dataset(), lower=[100, 100, 100], upper=[101, 101, 101])
    assert stats.count == 0 and math.isnan(stats.mean_speed)


def test_region_bad_box():
    with pytest.raises(ValueError):
        region_average(tiny_dataset(), lower=[1, 0, 0], upper=[0, 1, 1])


# ---------------------------------------------------------------- demo data

def test_demo_dataset_is_valid_and_repeatable():
    a, b = make_demo_dataset(seed=1), make_demo_dataset(seed=1)
    assert a.n_bubbles > 1000
    np.testing.assert_array_equal(a.positions, b.positions)
    assert a.speed.max() < 100
