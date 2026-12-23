"""Fixed fitted-flow inputs: vessel geometry, fitted peaks and the generation recipe.

The two NPZ inputs are data, so (like every other dataset in this project) they live in
the workspace, not in Git: ``<workspace>/assets/fittedflow/``. Their SHA-256 must match
the recipe shipped with the package, so a cache can only be built from the exact inputs
the reference animation was made from.
"""
from __future__ import annotations
from dataclasses import dataclass
from importlib.resources import files
import json
from pathlib import Path
import shutil

import numpy as np

from ulmvis.common.io import sha256

INPUT_NAMES = ("geometry.npz", "fit_input.npz")
RESOURCES = files("ulmvis.fittedflow").joinpath("resources")


def resource_json(name: str) -> dict:
    return json.loads(RESOURCES.joinpath(name).read_text(encoding="utf-8-sig"))


def recipe() -> dict:
    return resource_json("reference_recipe.json")


def resource_path(name: str) -> Path:
    return Path(str(RESOURCES.joinpath(name)))


def inputs_directory(root: Path) -> Path:
    return Path(root) / "assets" / "fittedflow"


def verify_inputs(directory: Path) -> None:
    directory = Path(directory)
    expected = recipe()
    for name, key in zip(INPUT_NAMES, ("scientific_geometry_sha256", "fit_input_sha256")):
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing fitted-flow input {path}. Run: ulm-fittedflow install-inputs <folder with {name}>")
        if sha256(path) != expected[key]:
            raise ValueError(f"{path} differs from the fixed generation recipe")


def install_inputs(source: Path, destination: Path) -> list[Path]:
    """Copy the two NPZ inputs from the teammates' package after checking their hashes.

    ``source`` may be the extracted package root, its ``app`` folder or ``app/data``.
    Existing verified files are kept; differing files are never overwritten.
    """
    source = Path(source)
    candidates = [source, source / "data", source / "app" / "data"]
    folder = next((c for c in candidates if all((c / n).is_file() for n in INPUT_NAMES)), None)
    if folder is None:
        raise FileNotFoundError(f"No geometry.npz + fit_input.npz under {source}")
    verify_inputs(folder)
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in INPUT_NAMES:
        target = destination / name
        if target.exists():
            if sha256(target) != sha256(folder / name):
                raise FileExistsError(f"{target} exists with different content; move it away first")
            continue
        shutil.copy2(folder / name, target)
        copied.append(target)
    verify_inputs(destination)
    return copied


@dataclass(frozen=True)
class FittedInputs:
    """Arrays exactly as the original model read them."""
    peak: np.ndarray
    reference: np.ndarray
    source_xyz: np.ndarray
    source_radius: np.ndarray
    offsets: np.ndarray

    @classmethod
    def load(cls, directory: Path, *, verify: bool = True) -> "FittedInputs":
        directory = Path(directory)
        if verify:
            verify_inputs(directory)
        with np.load(directory / "fit_input.npz", allow_pickle=False) as f:
            peak, reference = f["fitted_peak"], f["reference_radius_mm"]
        with np.load(directory / "geometry.npz", allow_pickle=False) as f:
            xyz = f["xyz_mm"].astype(float)
            radius = f["radius_mm"].astype(float)
            offsets = f["offsets"]
        return cls(peak, reference, xyz, radius, offsets)
