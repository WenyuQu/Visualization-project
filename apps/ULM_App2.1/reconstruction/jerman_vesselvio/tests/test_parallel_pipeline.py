"""Regression checks for parallel filtering, MAT identity and verified reuse."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from core import enhance, reuse
from core.native_tracks import centroid_arrays
from ulm_parallel import checked_source, reader_limit


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_budget(self):
        with patch("ulm_parallel.available_bytes", return_value=1024**3):
            self.assertEqual(reader_limit([2**30] * 20), 1)
        self.assertEqual(reader_limit([4096] * 6), 1)

    def test_same_size_replacement_is_detected(self):
        path = self.root/"input.mat"
        path.write_bytes(b"abc")
        entry, token = checked_source(path)
        prior = dict(entry, source_stamp=token)
        current, _ = checked_source(path, prior)
        self.assertEqual(current, entry)
        old = path.stat()
        path.write_bytes(b"def")
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        with self.assertRaises(ValueError):
            checked_source(path, prior)

    def test_sparse_slabs_match_whole_volume(self):
        # Exercise empty slabs, true image faces, a seam and a far-away global maximum.
        shape = (139, 64, 80)
        v = np.zeros(shape, np.uint32)
        v[:7, :4, -4:] = 3
        v[26:40, 18:22, 22:29] = 4
        v[-4:, -5:, :4] = 17
        expected = np.zeros(shape, np.float32)
        peaks = []
        for scale in enhance.SCALES:
            fields = [x.ravel() for x in enhance.hessian(np.sqrt(v.astype('f4')/17), scale)]
            second, third = enhance.transverse_curvatures(*fields)
            peaks.append(float(third.max()))
            value = enhance.response(second, third, peaks[-1]).reshape(shape)
            np.maximum(expected, value, out=expected)
        expected /= expected.max()
        expected[expected < .01] = 0
        for workers in (1, 3):
            with patch.object(enhance, '_slab_workers', return_value=workers):
                grid = np.memmap(self.root/f"result{workers}", mode="w+", dtype="f4", shape=shape)
                try:
                    got, _ = enhance.enhance(v, grid, self.root, 17., True)
                    self.assertEqual(got, peaks)
                    np.testing.assert_array_equal(grid, expected)
                finally:
                    grid._mmap.close()

    def test_invalid_or_incomplete_output_is_not_reused(self):
        source, dest = self.root/"old", self.root/"new"
        source.mkdir()
        dest.mkdir()
        for name in reuse.OUTPUTS:
            (source/name).write_bytes(name.encode())
        report = {"tracks": 3}
        reuse.seal(source, report, "a")
        (source/"run.json").write_text(json.dumps(report))
        self.assertIsNone(reuse.restore([source], dest, "b"))
        self.assertIsNotNone(reuse.restore([source], dest, "a"))
        (source/reuse.OUTPUTS[-1]).write_bytes(b"damaged")
        self.assertIsNone(reuse.restore([source], dest, "a"))
        self.assertEqual((dest/reuse.OUTPUTS[-1]).read_bytes(), reuse.OUTPUTS[-1].encode())

    @unittest.skipUnless(os.name == "nt" and (Path(__file__).resolve().parents[1]/"core/read_tracks.dll").exists(),
                         "Optional Windows reader")
    def test_centroids_direct_and_referenced(self):
        path = self.root/"new_subject.mat"
        with h5py.File(path, "w") as f:
            root = f.create_dataset("SL_linked", (2, 1), dtype=h5py.ref_dtype)
            for i in range(2):
                g = f.create_group(str(i))
                root[i, 0] = g.ref
                g["x_upd"] = np.full((6, 2), -100.)
                for j, key in enumerate(["centroid_x", "centroid_y", "centroid_z", "frame"]):
                    values = np.array([j, j+2], np.int32)
                    if i == 0:
                        g[key] = values
                    else:
                        refs = g.create_dataset(key, (2, 1), dtype=h5py.ref_dtype)
                        for n, value in enumerate(values):
                            refs[n, 0] = g.create_dataset(f"{key}_{n}", data=value).ref
        a, off = centroid_arrays(path)
        np.testing.assert_array_equal(off, [0, 2, 4])
        np.testing.assert_array_equal(a, [[0, 1, 2, 3], [2, 3, 4, 5]] * 2)
        with h5py.File(path, "r+") as f:
            del f["1/centroid_y"]
            f["1/centroid_y"] = [1.]
        self.assertIsNone(centroid_arrays(path))


if __name__ == "__main__":
    unittest.main()
