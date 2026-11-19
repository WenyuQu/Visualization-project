"""Observed mode shows the MAT detections themselves: exact positions, own times, nothing added."""
from types import SimpleNamespace

import numpy as np
import pytest

from ulmvis.flow.observed import ObservedTracks


def track(xyz, t, valid=None):
    xyz = np.asarray(xyz, float)
    return SimpleNamespace(xyz_mm=xyz, time_s=np.asarray(t, float), source_sample_indices=np.arange(len(xyz)),
                           valid_samples=np.ones(len(xyz), bool) if valid is None else np.asarray(valid))


def data():
    a = track([[0, 0, 0], [1, 0, 0], [2, 0, 1]], [.000, .001, .002])
    b = track([[5, 5, 5]], [.0015])                                      # seen once
    c = track([[9, 9, 9], [np.nan, 0, 0], [9, 9, 8]], [.001, .002, .003], [True, False, True])
    return ObservedTracks([a, b, c])


def test_positions_are_exact_detections_never_interpolated():
    obs = data()
    f = obs.frame(.0016)
    by_track = dict(zip(f.tracks, map(tuple, f.xyz)))
    assert by_track == {0: (1, 0, 0), 1: (5, 5, 5), 2: (9, 9, 9)}       # a at its .001 detection, not halfway
    for xyz in f.xyz:
        assert any(np.array_equal(xyz, p) for p in obs.xyz)


def test_appearance_follows_the_recorded_times():
    obs = data()
    assert obs.frame_interval == pytest.approx(.001)
    assert 1 not in obs.frame(.0014).tracks and 1 in obs.frame(.0015).tracks
    assert 1 not in obs.frame(.0026).tracks                              # single detection held one interval only
    assert 0 in obs.frame(.0029).tracks and 0 not in obs.frame(.0031).tracks


def test_invalid_rows_are_skipped_and_trails_are_previous_real_detections():
    obs = data()
    assert obs.detections == 6                                            # the NaN row is not drawn or repaired
    f = obs.frame(.0025)
    np.testing.assert_array_equal(f.trail_xyz[f.trail_tracks == 0], [[1, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(f.trail_age[f.trail_tracks == 0], [1, 2])


def test_speed_direction_and_average_count():
    obs = data()
    assert obs.mean_speed_mm_s[0] == pytest.approx((1+np.sqrt(2))/.002)
    assert np.isnan(obs.mean_speed_mm_s[1])
    np.testing.assert_allclose(obs.local_direction(np.array([0, 1])), [[1, 0, 0], [1, 0, 0]])
    assert obs.mean_at_once() == pytest.approx((.003+.001+.003)/obs.span)
