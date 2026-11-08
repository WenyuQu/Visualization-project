"""Tests for the flow-cloud colouring helpers (no rendering needed)."""

import numpy as np

from viewer.data import validate
from viewer.render.flow_cloud import SIZE_CLASSES, flow_direction, size_class


def test_direction_sign_and_range():
    ds = validate(positions=np.zeros((4, 3)),
                  velocities=[[0, 0, 5], [0, 0, -5], [5, 0, 0], [0, 0, 0]],
                  frames=[0, 0, 0, 0], track_ids=[0, 1, 2, 3], frame_rate=10)
    d = flow_direction(ds, np.arange(4))
    assert d[0] == 1 and d[1] == -1          # straight towards / away from the probe
    assert d[2] == 0 and d[3] == 0           # across, and not moving
    assert np.all(np.abs(d) <= 1)


def test_size_class_constant_per_track_and_all_sizes_used():
    tracks = np.repeat(np.arange(2000), 3)
    s = size_class(tracks)
    assert np.all(s.reshape(-1, 3) == s.reshape(-1, 3)[:, :1])
    assert set(np.unique(s)) == set(range(len(SIZE_CLASSES)))
