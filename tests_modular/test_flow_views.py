"""Direction colours and the density grid ported from Lily's viewer."""
import numpy as np
import pytest

from ulmvis.flow.paths import pack_paths
from ulmvis.flow.views import density_grid, direction_rgb, direction_values, resample_paths


def test_direction_sign_convention_and_palette_ends():
    v = direction_values(np.array([[0, 0, -1.], [0, 0, 1.], [1, 0, 0.], [0, 0, 0.]]))
    np.testing.assert_allclose(v, [1, -1, 0, 0])  # towards probe (z decreasing) = +1
    rgb = direction_rgb(v)
    np.testing.assert_array_equal(rgb[0], [0xF5, 0xA8, 0x12])  # amber
    np.testing.assert_array_equal(rgb[1], [0x2F, 0xD0, 0xF5])  # blue
    assert direction_values(np.array([[0, .9, -.1]]))[0] > .1/np.sqrt(.82)  # stretched away from 0


def bank():
    line = np.c_[np.linspace(0, 1, 11), np.zeros(11), np.zeros(11)]
    slow = np.c_[np.zeros(50), np.full(50, .5), np.linspace(0, .01, 50)]  # many samples, tiny length
    return pack_paths([(line, np.arange(11)*.01, np.arange(11), 1), (slow, np.arange(50)*.01, np.arange(50), 2)])


def test_resampling_counts_length_not_detections():
    pts = resample_paths(bank(), .1)
    on_line = pts[pts[:, 1] == 0]
    assert len(on_line) == 11 and np.allclose(np.diff(on_line[:, 0]), .1)
    assert len(pts)-len(on_line) == 2  # 50 detections of a 0.01 mm track count as one short piece


def test_density_grid_is_finite_and_peaks_on_the_track():
    counts, origin, voxel = density_grid(bank(), cells=20)
    assert np.isfinite(counts).all() and counts.max() > 0
    peak = origin+(np.array(np.unravel_index(counts.argmax(), counts.shape))+.5)*voxel
    assert abs(peak[1]) < .2 and abs(peak[2]) < .2
