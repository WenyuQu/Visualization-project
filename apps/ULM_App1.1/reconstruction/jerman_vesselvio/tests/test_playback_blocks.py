"""Cross-format checks for the optional portable playback stage."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from scipy.io import savemat

from ulm_parallel import checked_source

VIEWER = Path(__file__).resolve().parents[3]/"rendering/rat_brain_viewer/app"


@unittest.skipUnless((VIEWER/"playback_blocks.py").exists(), "Portable viewer is optional")
class PlaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(VIEWER))
        cls.addClassCleanup(sys.path.remove, str(VIEWER))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_partial_selection_rename_calibration_and_damage(self):
        from playback_blocks import prepare_block, unpack_block
        src = self.root/"first.mat"
        savemat(src, {"tracks": np.array([[0., 1., 2., 0.], [0., 2., 3., 3.]])})

        def build(path, cache, spacing=9):
            entry, token = checked_source(path)
            return prepare_block(path, entry, token, None, spacing, 2.5, None, self.root/cache,
                                 [self.root/"old"])

        original, method = build(src, "old")
        self.assertEqual(method, "decoded")
        renamed = self.root/"second.mat"
        shutil.copyfile(src, renamed)
        block, method = build(renamed, "new")
        self.assertEqual(method, "previous")
        entry, _ = checked_source(renamed)
        info = unpack_block(block, entry, self.root, 0)[0]
        self.assertEqual(info["name"], renamed.name)
        self.assertEqual(info["frame_ms"], 3.)
        self.assertEqual(build(renamed, "new")[1], "local")
        self.assertEqual(build(renamed, "new", 12)[1], "decoded")
        original.write_bytes(b"incomplete")
        self.assertEqual(build(renamed, "another")[1], "decoded")

    def test_snapshot_requires_matching_bytes_and_a_stable_clock(self):
        from playback_blocks import prime, snapshot
        path = self.root/"clock.mat"
        savemat(path, {"tracks": np.array([[0., 1., 2., 0.], [0., 2., 3., 3.]])})
        entry, token = checked_source(path)
        cache = self.root/"blocks"
        args = (path, entry["sha256"], token, 9, 2.5, cache, [])
        self.assertIsNone(prime(*args, 0))
        receipt = prime(*args, 10**20)
        prior = dict(entry, source_stamp=token, playback_snapshot=receipt)
        if token[-1]:
            self.assertIsNotNone(snapshot(path, prior, {}, 9, 2.5, None, cache))
        self.assertIsNone(snapshot(path, prior, {}, 12, 2.5, None, cache))
        next(cache.glob("*.zip")).write_bytes(b"broken")
        self.assertIsNone(snapshot(path, prior, {}, 9, 2.5, None, cache))

    def test_unlisted_linked_cells_match_standard_reader(self):
        from mat_input import describe, extract
        from core.native_tracks import centroid_arrays
        path = self.root/"unlisted.mat"
        with h5py.File(path, "w") as f:
            f["spacing_um"] = [8., 13., 20.]
            f["frame_rate_hz"] = 125.
            f["origin_mm"] = [-1., .2, .7]
            f["coordinate_base"] = f["frame_base"] = 0
            cells = f.create_dataset("SL_linked", (2, 1), dtype=h5py.ref_dtype)
            for i in range(2):
                group = f.create_group(f"track{i}")
                cells[i, 0] = group.ref
                group["x_upd"] = np.full((6, 3), 500.)
                for j, name in enumerate(("centroid_x", "centroid_y", "centroid_z")):
                    group[name] = np.array([1., 2., 3.]) + 10*i + j
                group["frame"] = np.array([0, 1, 4], np.int32)
        fmt = describe(path).resolve(9., 2.5)
        if sys.platform == "win32":
            self.assertIsNotNone(centroid_arrays(path))
        fast = extract(path, fmt)
        with patch("core.native_tracks.centroid_arrays", return_value=None):
            standard = extract(path, fmt)
        for a, b in zip(fast, standard):
            np.testing.assert_equal(a, b)
        np.testing.assert_array_equal(fast[1], [0, 2, 3, 5, 6])
        np.testing.assert_array_equal(fast[2], [1, 2, 5, 1, 2, 5])
        self.assertEqual(fast[5], 8.)

    def test_cross_run_scene_rejects_damaged_metadata(self):
        from selection import _reuse_scene
        root = self.root/"previous"
        cache = root/"key"
        cache.mkdir(parents=True)
        (cache/"scene.json").write_text(json.dumps({"format": 3}))
        (cache/"scene.sha256").write_text("wrong")
        self.assertIsNone(_reuse_scene([root], "key", [], self.root))


if __name__ == "__main__":
    unittest.main()
