"""Check the 3.14 CLI against the archived 3.12 reconstruction of the bundled example."""
import hashlib
import json
from importlib.util import find_spec
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


PACKAGE = Path(__file__).resolve().parents[1] / "reconstruction" / "jerman_vesselvio"


@unittest.skipUnless(
    all(find_spec(name) is not None for name in ("numba", "igraph", "geomdl")),
    "requires the Jerman reconstruction environment",
)
class JermanReconstructionTests(unittest.TestCase):
    def test_demo_reproduces_reference_geometry(self):
        import numpy as np
        import pyvista as pv

        with TemporaryDirectory() as tmp:
            tracks = Path(tmp) / "tracks.mat"
            out = Path(tmp) / "reconstruction"
            subprocess.run([sys.executable, PACKAGE / "examples/make_demo.py", tracks], check=True)
            subprocess.run([sys.executable, PACKAGE / "reconstruct.py", tracks, "--out", out], check=True)

            report = json.loads((out / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(report["python_version"], platform.python_version())
            self.assertEqual((report["tracks"], report["branches"], report["nodes"]), (96, 3, 4))
            mask = np.load(out / "vessel_mask.npy")
            self.assertEqual(hashlib.sha256(mask.tobytes()).hexdigest(),
                             "4871c8beddb679cd17b859c6f48fecee150799194c68bb2df36945fa525cc7fd")
            for name in ("track_votes", "file_support", "vesselness"):
                self.assertEqual(np.load(out / f"{name}.npy").shape, mask.shape)
            self.assertEqual(pv.read(out / "vessel_surface.vtp").n_cells, 8012)
            with np.load(out / "native_graph.npz") as graph:
                np.testing.assert_array_equal(graph["uv"], [[0, 1], [1, 3], [1, 2]])
                np.testing.assert_allclose(graph["branch_diameter_um"],
                                           [161.69089835, 157.41228671, 157.14623179],
                                           rtol=0, atol=1e-5)
