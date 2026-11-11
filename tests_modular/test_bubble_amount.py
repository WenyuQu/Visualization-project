"""Bubble amount levels: real concurrency, stable nested subsets, consistent thinning."""
import numpy as np
import pytest

from ulmvis.data.display import DisplayFrame, Snapshot
from ulmvis.flow.amount import real_bubbles_at_once, slot_mask, thin_snapshot


def test_real_bubbles_at_once_is_track_time_over_recording_time():
    records = [dict(source_member="a.mat", t_data_start_s=0., t_data_end_s=1., duration_data_s=1.),
               dict(source_member="a.mat", t_data_start_s=.5, t_data_end_s=1., duration_data_s=.5),
               dict(source_member="a.mat", t_data_start_s=0., t_data_end_s=.5, duration_data_s=.5)]
    assert real_bubbles_at_once(records) == pytest.approx(2.)


def test_masks_are_nested_stable_and_close_to_target():
    small, large = slot_mask(45000, 120), slot_mask(45000, 12000)
    assert np.all(~small | large)
    assert abs(small.sum()-120) < 40 and abs(large.sum()-12000) < 400
    np.testing.assert_array_equal(small, slot_mask(45000, 120))
    assert slot_mask(10, 1e9).all() and not slot_mask(10, 0).any()


def frame(n=6):
    a = np.arange(n)
    return DisplayFrame(.1, a % 3, a+100, np.zeros(n, int), a*.1, -a*.1, a*.5, np.c_[a, a, a].astype(float),
                        np.tile([1., 0, 0], (n, 1)), a, a*2., np.ones(n))


def test_thinning_keeps_rows_aligned_and_drops_tails_of_empty_paths():
    f = frame()
    tails = (np.zeros((4, 3)), np.array([0, 1, 2, 2]), np.ones(4))
    mask = np.array([True, False, False, True, False, False])  # slots 0 and 3 are both on path 0
    thin = thin_snapshot(Snapshot(f, tails), mask)
    np.testing.assert_array_equal(thin.frame.instance_ids, [100, 103])
    np.testing.assert_array_equal(thin.frame.positions_mm[:, 0], [0, 3])
    np.testing.assert_array_equal(thin.frame.representative_speed_mm_s, [0, 6])
    assert thin.frame.t_sim_s == f.t_sim_s
    np.testing.assert_array_equal(thin.tails[1], [0])
    full = Snapshot(f, tails)
    assert thin_snapshot(full, np.ones(6, bool)) is full
