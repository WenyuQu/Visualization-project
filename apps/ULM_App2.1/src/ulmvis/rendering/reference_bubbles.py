"""Run-viewer bubbles drawn the way Rongxi's Reference V1 draws them.

His ``reference_v1.py`` renders through the release look (``houdini_look.ViewerLook``,
ported as ``rendering/fittedflow_look.py``) and colours with his ``reference_style``.
This layer uses those same pieces: the same sphere mapper, matte material and three
camera lights from ``fittedflow_look``, the release's ID-based display radii from
``coloring.appearance_arrays``, and his ``focus_camera`` for the explicit focus.
Only the point set differs: the run viewer's observed or animated bubbles.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkActor

from ulmvis.fittedflow import reference_style
from ulmvis.fittedflow.coloring import CONFIG, appearance_arrays
from .fittedflow_look import add_release_lights, matte_material, sphere_mapper


def display_radii(ids: np.ndarray) -> np.ndarray:
    """The release's radii (CONFIG display radius, stable ±15 % per ID) via appearance_arrays."""
    ids = np.asarray(ids)
    return appearance_arrays(ids, np.zeros(len(ids)), np.zeros(len(ids)), palette="mono")[1]


def apply_release_lights(plotter) -> None:
    plotter.renderer.remove_all_lights()
    add_release_lights(plotter)


class ReferenceBubbles:
    def __init__(self, plotter, name: str = "reference_bubbles"):
        self.plotter = plotter
        self.cloud = pv.PolyData(np.zeros((1, 3)))
        self.cloud["houdini_rgb"] = np.zeros((1, 3), np.uint8)
        self.cloud["display_radius_mm"] = np.zeros(1, np.float32)
        self.mapper = sphere_mapper(self.cloud)
        self.actor = vtkActor()
        self.actor.SetMapper(self.mapper)
        matte_material(self.actor.GetProperty())
        plotter.add_actor(self.actor, name=name, reset_camera=False)
        self.actor.SetVisibility(False)

    def update(self, xyz: np.ndarray, rgb: np.ndarray, radius_mm: np.ndarray) -> None:
        data = pv.PolyData(np.asarray(xyz, dtype=float).reshape(-1, 3))
        data["houdini_rgb"] = np.asarray(rgb, np.uint8).reshape(-1, 3)
        data["display_radius_mm"] = np.asarray(radius_mm, np.float32).reshape(-1)
        self.cloud.copy_from(data)
        self.cloud.Modified()


def view_height(camera) -> float:
    if camera.parallel_projection:
        return 2*camera.parallel_scale
    return 2*float(camera.GetDistance())*np.tan(np.radians(camera.view_angle/2))


def apply_focus(plotter, disk: float) -> None:
    """DOF pass on/off as his Scene.dof does; focus set by his focus_camera."""
    camera, renderer = plotter.camera, plotter.renderer
    on = disk > 0 and not camera.parallel_projection
    if on != getattr(renderer, "_ulm_reference_dof", False):  # add/remove the pass only when it changes
        if on:
            renderer.enable_depth_of_field(automatic_focal_distance=False)
        else:
            renderer.disable_depth_of_field()
        renderer._ulm_reference_dof = on
    if on:
        reference_style.focus_camera(camera, disk)
