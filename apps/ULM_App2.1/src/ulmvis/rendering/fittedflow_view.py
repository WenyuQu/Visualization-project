"""Fitted-flow bubble scene as a reusable object on any PyVista plotter.

The teammates' ``viewer.py`` built its window at import time. Here the same scene is a
class: give it a ``pv.Plotter`` (or a pyvistaqt ``QtInteractor``) and a sampler, then
call ``show_time``/``tick`` from whatever loop or Qt timer owns the window.
"""
from __future__ import annotations
import time

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkRenderer

from ulmvis.fittedflow import reference_style
from ulmvis.fittedflow.inputs import resource_json
from .fittedflow_look import ViewerLook, add_speed_legend, install_controls, relative_text

DATA_SECONDS_PER_WALL_SECOND = .02


class FittedFlowView:
    def __init__(self, plotter, sampler, *, start_time: float = .04, look: str = "houdini",
                 dof: bool = True, view: str = "close", cached: bool = True, style: str = "reference"):
        pv.global_theme.allow_empty_mesh = True
        self.plotter = p = plotter
        self.sampler = sampler
        self.cached = cached
        self.paused = False
        self.visible = True
        self.display_time = start_time
        self.state = sampler.sample(start_time)
        xyz, speed, _, _ = self.state.frame()
        self.cloud = pv.PolyData(np.asarray(xyz, dtype=np.float32))
        self.cloud["speed"] = np.asarray(speed, dtype=np.float32)
        legacy = p.add_mesh(self.cloud, scalars="speed", cmap="viridis", clim=(0, 60), point_size=5.5,
                            render_points_as_spheres=True, lighting=False, show_scalar_bar=False)
        self.style = style
        self.look = ViewerLook(p, self.cloud, self.state, [legacy], preset=look, dof=dof, style=style)
        mapper = legacy.GetMapper()
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SelectColorArray("houdini_rgb")
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        p.enable_anti_aliasing("ssaa")
        self.title = relative_text(p, "R1 MICRO BUBBLES", .018, .95, font_size=15, color="white")
        self.legend = relative_text(p, "", .018, .84, font_size=9, color="#b9cbdc")
        self.clock = relative_text(p, "", .018, .065, font_size=10, color="#b9cbdc")
        self.help = relative_text(p, "F5: look   F6: focus blur   F7: color   F9/Space: pause   F10: close-up   F11: global",
                                  .018, .02, font_size=8, color="#a6b6cc")
        # Labels go to an overlay renderer so the depth-of-field pass does not blur them.
        self.hud = vtkRenderer()
        self.hud.SetLayer(1)
        self.hud.SetInteractive(False)
        self.hud.SetViewport(0, 0, 1, 1)
        p.ren_win.SetNumberOfLayers(2)
        p.ren_win.AddRenderer(self.hud)
        for actor in (self.title, self.legend, self.clock, self.help):
            p.renderer.RemoveViewProp(actor)
            self.hud.AddViewProp(actor)
        self.speed_bar = add_speed_legend(self.hud, style)
        (self.closeup if view == "close" else self.global_view)()
        self.refresh_titles()
        self.refresh()

    # Scene updates -------------------------------------------------------------------
    def refresh_titles(self):
        look = self.look
        section = look.palette == "section_speed"
        self.speed_bar.SetVisibility(self.visible and section)
        reference = self.style == "reference"
        self.title.SetInput(("R1 / REFERENCE V1" if reference and section else
                             "R1 / "+("CROSS-SECTION SPEED" if section else "SILVER PARTICLES"))
                            if look.is_matte(0) else "R1 / FAST POINT PREVIEW")
        if section and reference:
            color = "Blue / cyan: slower · gold / orange: faster (60+ saturated)\nOne center speed per local cross-section"
        elif section:
            color = "Blue: slower / Red: faster (60+ saturated)\nOne center speed per local cross-section"
        else:
            color = "Uniform silver white; appearance only"
        self.legend.SetInput(color+"\n1.0x geometry / current particles only / "
                             + ("DOF ON" if look.dof and look.is_matte(0) else "DOF OFF"))

    def refresh(self, state=None):
        if state is not None:
            self.state = state
        xyz, speed, _, _ = self.state.frame()
        data = pv.PolyData(np.asarray(xyz, dtype=np.float32))
        data["speed"] = np.asarray(speed, dtype=np.float32)
        self.cloud.copy_from(data)
        self.look.update(self.state)
        if self.visible:
            text = f"t = {self.state.t:.6f} s / {len(self.state.ids):,} moving bubbles"
            text += " / 2 s cache loop" if self.cached else ""
            text += " / PAUSED" if self.paused else ""
        else:
            text = "Bubbles hidden"
        self.clock.SetInput(text)

    def show_time(self, time_s: float):
        self.display_time = time_s
        self.refresh(self.sampler.sample(time_s))

    def tick(self, wall_seconds: float):
        """Advance by elapsed wall-clock time (data time runs at 0.02x)."""
        if not self.paused:
            self.show_time(self.display_time+wall_seconds*DATA_SECONDS_PER_WALL_SECOND)

    # Controls ------------------------------------------------------------------------
    def pause(self):
        self.paused = not self.paused
        self.refresh()

    def toggle_color(self):
        self.look.palette = "mono" if self.look.palette == "section_speed" else "section_speed"
        self.look.update(self.state)
        self.refresh_titles()

    def cycle_look(self):
        self.look.cycle()
        self.refresh_titles()

    def toggle_dof(self):
        self.look.toggle_dof()
        self.refresh_titles()

    def toggle_visible(self):
        self.visible = not self.visible
        self.look.set_visible(self.visible)
        self.refresh()
        self.refresh_titles()

    def show_bubbles(self):
        self.visible = True
        self.look.set_visible(True)
        self.refresh()
        self.refresh_titles()

    def closeup(self):
        ref = resource_json("houdini_camera.json")
        matrix = np.array(ref["camera_world_matrix"]).reshape(4, 4)
        camera = self.plotter.camera
        position = matrix[3, :3]
        camera.parallel_projection = False
        camera.position = position
        camera.focal_point = position-matrix[2, :3]*ref["camera_focus"]
        camera.up = matrix[1, :3]
        camera.view_angle = float(np.degrees(2*np.arctan(ref["old_aperture_mm"]/(2*ref["camera_focal_mm"]))))
        camera.clipping_range = (.01, 200.)
        self._set_focus(reference_style.SETTINGS["close_focal_disk"])  # selective close-up blur

    def _set_focus(self, disk: float):
        if self.style != "reference":
            return
        self.look.focal_disk = float(disk)
        if self.look.dof:
            self.look.apply()  # sets FocalDisk and an explicit FocalDistance

    def set_pose(self, pose: dict):
        """Apply one pose of the Reference V1 camera shot (reference_style.camera_pose)."""
        camera = self.plotter.camera
        camera.parallel_projection = False
        camera.position = pose["position"]
        camera.focal_point = pose["target"]
        camera.up = pose["up"]
        camera.view_angle = pose["view_angle"]
        camera.clipping_range = (.01, 200.)
        self.look.focal_disk = pose["focal_disk"]
        self.look.refocus()

    def global_view(self):
        bounds = self.state.source_xyz
        center = (bounds.min(axis=0)+bounds.max(axis=0))/2
        camera = self.plotter.camera
        camera.parallel_projection = True
        camera.position = center+[0, 0, 40]
        camera.focal_point = center
        camera.up = (0, 1, 0)
        camera.parallel_scale = 7.2
        camera.clipping_range = (.01, 200.)
        self._set_focus(reference_style.SETTINGS["overview_focal_disk"])  # overview stays sharp

    def key_bindings(self) -> dict:
        b = {"F5": self.cycle_look, "F6": self.toggle_dof, "F7": self.toggle_color, "F8": self.show_bubbles,
             "F9": self.pause, "F10": self.closeup, "F11": self.global_view, "space": self.pause}
        for keys, action in (("hH", self.cycle_look), ("dD", self.toggle_dof), ("cC", self.toggle_color),
                             ("bB", self.toggle_visible), ("rR", self.global_view), ("fF", self.closeup),
                             ("5", self.show_bubbles)):
            b.update(dict.fromkeys(keys, action))
        if hasattr(self.plotter, "close"):
            b["q"] = self.plotter.close
        return b

    def install_keys(self):
        return install_controls(self.plotter, self.key_bindings())

    # Standalone window loop ----------------------------------------------------------
    def run(self, benchmark_frames: int = 0) -> dict:
        p = self.plotter
        self.install_keys()
        p.show(interactive_update=True, auto_close=False)
        previous = started = time.perf_counter()
        draws = 0
        while not p._closed:
            now = time.perf_counter()
            self.tick(now-previous)
            previous = now
            try:
                p.iren.process_events()
                if p._closed or p.ren_win is None or p.iren is None or p.iren.interactor.GetDone():
                    break
                p.render()
                draws += 1
                if benchmark_frames and draws >= benchmark_frames:
                    break
            except (RuntimeError, AttributeError):
                break
            time.sleep(.005)
        elapsed = time.perf_counter()-started
        p.close()
        return dict(update_calls=draws, elapsed_s=elapsed, last_display_time_s=self.display_time,
                    updates_per_second=draws/elapsed if elapsed else None, look=self.look.metadata())
