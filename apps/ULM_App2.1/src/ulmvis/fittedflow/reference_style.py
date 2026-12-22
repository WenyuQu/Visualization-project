"""Rongxi's Reference V1 method, loaded from his own file (not a copy).

This module runs ``rendering/refrence_v1/app/reference_style.py`` from branch
``feature/reference-v1-upload`` (commit 3877c12), unchanged. His file imports two modules
of the original FittedFlow release, ``houdini_look`` and ``section_coloring``. Here those
names point to their ports in this package (``ulmvis.fittedflow.coloring``), so his code
gets the same CONFIG, ID-based radii, section speed and release camera file.

Everything below is his: SETTINGS (including an optional ``reference_v1.json`` next to his
file), ``speed_rgb``, ``release_close_camera``, ``focus_camera``, ``smoothstep``,
``camera_path``. The only additions are adapters:

- ``speed_rgb8``: his ``display_arrays`` rule, ``rint(255*speed_rgb(...))``.
- ``camera_pose``: runs his ``camera_path`` on a stand-in camera so the pose can be
  computed without VTK.
- ``camera_path_to``: runs his ``camera_path`` with his ``release_close_camera`` swapped
  for another close-up (for runs whose data is not where the release camera looks).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import numpy as np

from . import coloring
from .inputs import resource_path

_REPO = Path(__file__).resolve().parents[3]
REFERENCE_DIR = Path(os.environ.get("ULMVIS_REFERENCE_V1", _REPO/"rendering"/"refrence_v1"))
SOURCE_FILE = REFERENCE_DIR/"app"/"reference_style.py"


class _ReleaseRoot:
    """His code reads ``SOURCE_ROOT/'data/houdini_camera.json'``; the port keeps it in resources."""

    def __truediv__(self, name):
        return resource_path(PurePosixPath(str(name).replace("\\", "/")).name)


def _load():
    if not SOURCE_FILE.is_file():
        raise ImportError(
            f"Rongxi's Reference V1 code was not found at {SOURCE_FILE}. Get it with:\n"
            "  git checkout origin/feature/reference-v1-upload -- rendering/refrence_v1\n"
            "or set ULMVIS_REFERENCE_V1 to his refrence_v1 folder.")
    houdini_look = types.ModuleType("houdini_look")
    houdini_look.CONFIG = coloring.CONFIG
    houdini_look.appearance_arrays = coloring.appearance_arrays
    houdini_look.section_speed_colors = coloring.section_speed_colors
    houdini_look.ROOT = _ReleaseRoot()
    section_coloring = types.ModuleType("section_coloring")
    section_coloring.section_speed_for_state = coloring.section_speed_for_state
    saved = {name: sys.modules.get(name) for name in ("houdini_look", "section_coloring")}
    sys.modules.update(houdini_look=houdini_look, section_coloring=section_coloring)
    try:
        spec = importlib.util.spec_from_file_location("ulmvis_reference_v1_style", SOURCE_FILE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, value in saved.items():  # don't leave the release names behind
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    return module


rongxi = _load()
SETTINGS = rongxi.SETTINGS
speed_rgb = rongxi.speed_rgb
release_close_camera = rongxi.release_close_camera
focus_camera = rongxi.focus_camera
smoothstep = rongxi.smoothstep
camera_path = rongxi.camera_path


def speed_rgb8(values) -> np.ndarray:
    """His ``display_arrays`` colour rule; always (n, 3) uint8."""
    return np.rint(255*speed_rgb(np.atleast_1d(np.asarray(values, dtype=float)))).astype(np.uint8)


class PoseCamera:
    """Just enough of a vtkCamera for his ``camera_path`` and ``focus_camera``."""

    def __init__(self):
        self.parallel_projection = False
        self.position = self.focal_point = self.up = np.zeros(3)
        self.view_angle, self.clipping_range = 30., (.01, 200.)
        self._focal_distance = self._focal_disk = 0.

    def GetDistance(self):
        return float(np.linalg.norm(np.subtract(self.position, self.focal_point)))

    def SetFocalDistance(self, value):
        self._focal_distance = float(value)

    def GetFocalDistance(self):
        return self._focal_distance

    def SetFocalDisk(self, value):
        self._focal_disk = float(value)

    def GetFocalDisk(self):
        return self._focal_disk


@contextmanager
def _close_up(near):
    original = rongxi.release_close_camera
    rongxi.release_close_camera = lambda: tuple(np.array(v, dtype=float) if i < 3 else float(v) for i, v in enumerate(near))
    try:
        yield
    finally:
        rongxi.release_close_camera = original


def _pose(camera, info: dict) -> dict:
    return dict(info, position=np.asarray(camera.position, dtype=float), target=np.asarray(camera.focal_point, dtype=float),
                up=np.asarray(camera.up, dtype=float), view_angle=float(camera.view_angle))


def camera_pose(progress: float, source_xyz: np.ndarray) -> dict:
    """His ``camera_path`` at ``progress`` (0..1) on the release geometry, as a plain dict."""
    camera = PoseCamera()
    return _pose(camera, camera_path(camera, progress, np.asarray(source_xyz)))


def camera_path_to(camera, progress: float, bounds_xyz: np.ndarray, near) -> dict:
    """His ``camera_path`` with ``near`` = (position, target, up, view angle) as the close-up.

    Sets ``camera`` (and its explicit focus) exactly as his function does and returns his
    pose dict plus up and view angle.
    """
    with _close_up(near):
        return _pose(camera, camera_path(camera, progress, np.asarray(bounds_xyz)))
