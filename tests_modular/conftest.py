"""Small synthetic MATLAB fixtures; no real data or graphics required."""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from ulmvis.data.discovery import DataSource


def pytest_configure(config):
    """Keep synthetic fixture files inside the checkout, even from another cwd."""
    (config.rootpath / "cache").mkdir(parents=True, exist_ok=True)
    if config.option.basetemp is None:
        config.option.basetemp = str(config.rootpath / "cache" / "pytest-modular")


@pytest.fixture
def source():
    return DataSource(Path("synthetic.mat"), "synthetic.mat", "synthetic.mat", 0, 0)


@pytest.fixture
def cells():
    result = np.empty((2, 2), dtype=object)
    result[0, 0] = np.array([[10, 20, 30, 100], [11, 21, 31, 102]], dtype=np.float32)
    result[1, 0] = np.empty((0, 0), dtype=np.float64)
    result[0, 1] = np.array([[1, 2, 3, 50]], dtype=np.float64)
    result[1, 1] = np.array([[4, 5, 6, 20], [4, 5, 6, 22]], dtype=np.float64)
    return result


@pytest.fixture
def mat_file(tmp_path, cells):
    path = tmp_path / "tiny.mat"
    savemat(path, {"tracks": cells, "ULM": {
        "SC": {"xOrigin": -5000., "xMax": 5000., "yOrigin": -5000., "yMax": 5000.,
               "zOrigin": 3000., "zMax": 15000.},
        "scale": np.array([100., 150., 150., .002]),
        "mode_tracking": "velocities_interp", "RawTracks": 0,
    }}, do_compression=True)
    return path

