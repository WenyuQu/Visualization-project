"""Run with the reconstruction interpreter using python -m unittest discover -s tests."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.io import savemat

from core.acquisitions import observations, prepare
from core.inputs import iter_tracks, source_names
from reconstruct import grid_for, write_votes


def write_cells(path, *, direct=False, spacing=True):
    """Small reference cells with a non-default origin, anisotropy and a zero-based clock."""
    with h5py.File(path, "w") as mat:
        if spacing:
            mat["spacing_um"] = [12., 17., 23.]
        mat["frame_rate_hz"] = 125.
        mat["origin_mm"] = [-1., 0.2, 0.7]
        mat["coordinate_base"] = mat["frame_base"] = 0
        linked = mat.create_dataset("SL_linked", (2, 1), dtype=h5py.ref_dtype)
        for i in range(2):
            group = mat.create_group(f"cell{i}")
            linked[i, 0] = group.ref
            states = np.arange(18, dtype=float).reshape(3, 6) + i
            if direct:
                group["x_upd"] = states.T.astype(np.float32)
                group["frame"] = np.array([0, 1, 2], np.int32)
            else:
                for field, values in (("x_upd", states), ("frame", np.arange(3, dtype=float))):
                    refs = group.create_dataset(field, (3, 1), dtype=h5py.ref_dtype)
                    for j, value in enumerate(values):
                        refs[j, 0] = group.create_dataset(f"{field}_{j}", data=value).ref


class DecodingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cache = self.root / "cache"

    def read(self, path, spacing=9, interval=2.5, workers=1):
        return prepare(path, source_names(path), spacing, interval, self.cache, [], workers)

    def assert_matches(self, path, item):
        with path.open("rb") as stream:
            tracks = list(iter_tracks(stream, path.name, 9, 2.5))
        expected = np.concatenate(tracks)[:, [1, 2, 0, 3]]
        xyz, times, ids = next(observations(item))
        np.testing.assert_array_equal(np.column_stack((xyz, times)), expected)
        np.testing.assert_array_equal(ids, np.repeat(np.arange(len(tracks)), list(map(len, tracks))))
        self.assertEqual(item.record["tracks"], len(tracks))

    def test_reference_cells_and_effective_calibration(self):
        path = self.root / "new subject.mat"
        write_cells(path)
        item, = self.read(path)
        self.assert_matches(path, item)
        self.assertEqual(item.record["calibration"]["unit_um"], [12, 17, 23])
        self.assertEqual(item.record["calibration"]["frame_ms"], 8)
        self.assertEqual(self.read(path, 77, 13)[0].reader, "cache")
        write_cells(path, spacing=False)
        first, = self.read(path)
        changed, = self.read(path, 77)
        self.assertNotEqual(first.path, changed.path)
        self.assertEqual(changed.record["calibration"]["unit_um"], [77] * 3)

    def test_partial_fast_read_is_discarded(self):
        path = self.root / "matrix.mat"
        write_cells(path, direct=True)
        self.assert_matches(path, self.read(path)[0])

        def unsupported(source, calibration, consume):
            consume(np.ones((1, 4)), np.array([1]))
            return False

        self.cache = self.root / "other"
        with patch("core.acquisitions.decode", side_effect=unsupported):
            item, = self.read(path)
        self.assertEqual(item.reader, "standard")
        self.assert_matches(path, item)

    def test_classic_struct_and_hdf_struct_group(self):
        classic = self.root / "classic.mat"
        states = np.arange(18, dtype=float).reshape(3, 6)
        savemat(classic, {"SL_linked": {"x_upd": states, "frame": [2, 4, 7]}, "frame_ms": 1.25})
        grouped = self.root / "group.mat"
        with h5py.File(grouped, "w") as mat:
            group = mat.create_group("SL_linked")
            group["x_upd"] = states.T
            group["frame"] = [2, 4, 7]
            mat["spacing_um"] = 21.
        for path in (classic, grouped):
            item, = self.read(path)
            self.assert_matches(path, item)
        self.assertEqual(self.read(classic)[0].record["calibration"]["frame_ms"], 1.25)
        self.assertNotEqual(self.read(grouped)[0].path, self.read(grouped, interval=5)[0].path)

    def test_damaged_cache_and_replaced_source(self):
        path = self.root / "physical.mat"
        with h5py.File(path, "w") as mat:
            mat["tracks"] = np.arange(12, dtype=float).reshape(4, 3)
        first, = self.read(path)
        first.path.write_bytes(b"interrupted")
        self.assert_matches(path, self.read(path)[0])
        stat = path.stat()
        with h5py.File(path, "r+") as mat:
            mat["tracks"][1, 0] += 1
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        changed, = self.read(path)
        self.assertNotEqual(first.path, changed.path)
        self.assert_matches(path, changed)

    def test_zip_duplicates_empty_tracks_and_gaps(self):
        data = self.root / "cells.npz"
        np.savez(data, values=[[0, 0, 0, 0], [0, np.nan, 0, 1], [0, .1, 0, 2], [0, 0, 0, 0]],
                 offsets=[0, 0, 3, 4])
        path = self.root / "inputs.zip"
        with ZipFile(path, "w") as archive:
            archive.write(data, "folder/a.npz")
            archive.write(data, "folder/b.npz")
        items = self.read(path, workers=2)
        self.assertEqual([x.record["file"] for x in items], source_names(path))
        self.assertEqual([x.record["tracks"] for x in items], [3, 3])
        origin, shape = grid_for(items)
        votes = np.zeros(shape, np.uint32)
        support = np.zeros(shape, np.uint8)
        write_votes(items, votes, support, origin, shape)
        self.assertEqual(sorted(votes[votes > 0].tolist()), [2, 4])
        self.assertEqual(support[support > 0].tolist(), [2, 2])

    def test_invalid_trajectory_never_publishes(self):
        path = self.root / "invalid.npz"
        np.savez(path, values=np.zeros((3, 4)), offsets=[0, 2])
        with self.assertRaises(ValueError):
            self.read(path)
        self.assertFalse(list(self.cache.iterdir()))


if __name__ == "__main__":
    unittest.main()
