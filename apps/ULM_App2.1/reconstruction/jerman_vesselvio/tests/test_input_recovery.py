"""Small synthetic fixtures for the portable worker. Run with unittest discovery."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import h5py
import numpy as np
from scipy.io import savemat

from core.acquisitions import prepare_one
from core.votes import STEP, votes
from reconstruct import check_grid, grid_for


class TestVoting(unittest.TestCase):
    def test_each_track_votes_once_in_each_visited_cell(self):
        grid = (2, 2, 2)
        points = (np.indices(grid).reshape(3, -1).T + .5) * STEP
        xyz = np.repeat(points, 2, axis=0)
        ids, counts = votes(xyz, np.tile([1., 2.], 8), np.repeat(np.arange(8), 2), np.zeros(3), grid)
        np.testing.assert_array_equal(ids, np.arange(8))
        np.testing.assert_array_equal(counts, np.ones(8))
        self.assertEqual(counts.sum(), 8)

    def test_track_boundary_and_time_gap_never_bridge_voxels(self):
        points = np.array([[.005, .01, .01], [.125, .01, .01]])
        for times, tracks in [([0, 1], [1, 2]), ([0, 5], [1, 1]), ([3, 2], [1, 1])]:
            with self.subTest(times=times):
                ids, counts = votes(points, np.array(times), np.array(tracks), np.zeros(3), (7, 1, 1))
                np.testing.assert_array_equal(ids, [0, 6])
                np.testing.assert_array_equal(counts, [1, 1])

    def test_two_complete_tracks_contribute_separately(self):
        points = np.array([[.005, .01, .01], [.125, .01, .01]] * 2)
        ids, counts = votes(points, np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1]), np.zeros(3), (7, 1, 1))
        np.testing.assert_array_equal(ids, np.arange(7))
        np.testing.assert_array_equal(counts, np.full(7, 2))

    def test_guard_grid_before_mapping(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            grid_for([])
        with self.assertRaisesRegex(ValueError, "precision"):
            grid_for([SimpleNamespace(bounds=[[0., 0., 0.], [1e90, 2., 3.]])])
        with patch("reconstruct.shutil.disk_usage", return_value=SimpleNamespace(free=2**30)):
            check_grid((10, 10, 10), ".", 1)
            with self.assertRaisesRegex(ValueError, "GiB.*Render only"):
                check_grid((2**31, 2**31, 8), ".", 1)


class TestImport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        viewer = Path(__file__).resolve().parents[3] / "rendering/rat_brain_viewer/app"
        sys.path.insert(0, str(viewer))
        cls.addClassCleanup(sys.path.remove, str(viewer))

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "decoded"
        self.cache.mkdir()
        self.path = self.root / "input.mat"

    def reconstruct(self, desktop=True):
        return prepare_one(self.path, self.path.name, 9, 2.5, self.cache,
                           playback=self.root / "playback" if desktop else None)

    def playback(self):
        from selection import prepare_selection
        return prepare_selection([self.path], self.root / "measured", {"files": []}, 9, 2.5,
                                 parallel=False, report=lambda line: None)

    def test_fields_and_original_indices_include_empty_cells(self):
        for bad, label in [(np.nan, "NaN"), (np.inf, "Inf"), (-np.inf, "-Inf")]:
            with self.subTest(label=label):
                rows = np.empty((1, 3), dtype=object)
                rows[0, 0] = [[1., 1., 1., 0.]]
                rows[0, 1] = np.empty((0, 4))
                rows[0, 2] = [[1., 2., 3., 0.], [1., bad, 3., 1.]]
                savemat(self.path, {"tracks": rows})
                for reader in (self.reconstruct, self.playback):
                    with self.assertRaisesRegex(ValueError, f"input.mat.*track 3, point 2, x_mm is {label}"):
                        reader()
                self.assertFalse(list(self.cache.iterdir()))

    def test_standalone_gap_cache_cannot_bypass_desktop_validation(self):
        savemat(self.path, {"tracks": [[0, 1, 2, 0], [0, 1, 2, np.nan]]})
        result = self.reconstruct(desktop=False)
        self.assertEqual(result.record["finite_rows"], 1)
        with self.assertRaisesRegex(ValueError, "time_ms is NaN"):
            self.reconstruct()
        self.assertTrue(result.path.exists())

    def test_incomplete_arrays_and_empty_acquisitions(self):
        cases = [({"tracks": np.empty((0, 4))}, "No valid"), ({"tracks": np.ones((3, 3))}, "N-by-4"),
                 ({"unrelated": 5}, "SL_linked or physical tracks")]
        for data, expected in cases:
            savemat(self.path, data)
            for reader in (self.playback, self.reconstruct):
                with self.subTest(expected=expected, reader=reader.__name__):
                    with self.assertRaisesRegex(ValueError, f"input.mat.*{expected}"):
                        reader()

    def test_missing_centroid_and_missing_state_are_distinct(self):
        savemat(self.path, {"SL_linked": {"centroid_x": [1, 2], "centroid_y": [2, 3], "frame": [1, 2]}})
        with self.assertRaisesRegex(ValueError, "input.mat.*centroid_z"):
            self.playback()
        with self.assertRaisesRegex(ValueError, "input.mat.*x_upd"):
            self.reconstruct()

    def test_hdf5_reports_bad_y(self):
        with h5py.File(self.path, "w") as mat:
            mat["tracks"] = np.array([[0, 1, 2, 0], [0, 1, np.inf, 1]]).T
        for reader in (self.reconstruct, self.playback):
            with self.assertRaisesRegex(ValueError, "input.mat.*point 2, y_mm is Inf"):
                reader()

    def test_duplicate_time_and_frame_limit(self):
        savemat(self.path, {"tracks": [[1, 2, 3, 3], [1, 2, 3, 3]]})
        with self.assertRaisesRegex(ValueError, "point 2.*time_ms.*increase"):
            self.playback()
        savemat(self.path, {"tracks": [[0, 1, 2, 0], [0, 1, 2, 5e12]], "frame_ms": 1})
        with self.assertRaisesRegex(ValueError, "Timestamp range"):
            self.playback()

    def test_sparse_clock_reports_file_before_allocation(self):
        savemat(self.path, {"tracks": [[0, 1, 2, 0], [.01, 1, 2, 1000000]], "frame_ms": 1})
        with patch("selection.available_bytes", return_value=2**20):
            with self.assertRaisesRegex(ValueError, "input.mat.*timeline.*split"):
                self.playback()
        self.assertFalse(list(self.root.rglob("scene.json")))

    def test_healthy_input_after_failure_retains_physical_axes(self):
        from mat_input import extract, describe
        savemat(self.path, {"tracks": [[1, 2, 3, 1], [1, 2, 3, 0]]})
        with self.assertRaises(ValueError):
            self.playback()
        savemat(self.path, {"tracks": [[1, 2, 3, 0], [1.01, 2, 3, 2.5]]})
        xyz, _, f, _, length, dt, *_ = extract(self.path, describe(self.path))
        np.testing.assert_allclose(xyz, [[2, 3, 1], [2, 3, 1.01]])
        np.testing.assert_array_equal(f, [1, 2])
        self.assertEqual((length, dt), (2, 2.5))
        self.assertTrue((self.playback() / "scene.json").is_file())
