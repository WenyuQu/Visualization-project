"""Native VTK approximation of the Houdini matte particle look for fitted-flow bubbles.

Ported from the teammates' ``houdini_look.py``, ``speed_legend.py`` and
``viewer_controls.py``. Colour arithmetic lives in ``ulmvis.fittedflow.coloring``.
"""
from __future__ import annotations
import numpy as np
import pyvista as pv
from vtkmodules.vtkCommonCore import vtkLookupTable, vtkUnsignedCharArray
from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor
from vtkmodules.vtkRenderingCore import vtkActor
from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLSphereMapper

from ulmvis.fittedflow.coloring import CONFIG, appearance_arrays, section_speed_colors, section_speed_for_state, vessel_flow_projection
from ulmvis.fittedflow import reference_style


# The release's three camera lights (Houdini key/fill/rim approximation), used by
# Rongxi's Reference V1 through ViewerLook and by the run viewer's bubbles.
RELEASE_LIGHTS = (((-.6, .8, 1), 4.0), ((.8, .2, .8), 1.5), ((.15, -.7, -.4), 2.0))


def sphere_mapper(cloud, color_array: str = "houdini_rgb", radius_array: str = "display_radius_mm"):
    mapper = vtkOpenGLSphereMapper()
    mapper.SetInputData(cloud)
    mapper.SetRadius(1.)
    mapper.SetScaleArray(radius_array)
    mapper.SetScalarModeToUsePointFieldData()
    mapper.SelectColorArray(color_array)
    mapper.SetColorModeToDirectScalars()
    mapper.ScalarVisibilityOn()
    return mapper


def matte_material(prop) -> None:
    prop.SetInterpolationToPBR()
    prop.SetRoughness(CONFIG["roughness"])
    prop.SetMetallic(0)
    prop.SetCoatStrength(0)
    # VTK PBR uses IOR rather than Houdini's specular lobe multiplier.
    prop.SetBaseIOR(prop.ComputeIORFromReflectance(CONFIG["target_dielectric_reflectance"], 1.0))
    prop.SetSpecular(.02)
    prop.SetAmbient(.12)
    prop.SetDiffuse(1.)
    prop.SetOpacity(1.)


def add_release_lights(plotter) -> None:
    for position, intensity in RELEASE_LIGHTS:
        plotter.add_light(pv.Light(position=position, focal_point=(0, 0, 0), color=(1., 1., 1.),
                                   intensity=intensity, light_type="camera light"), only_active=True)


class ViewerLook:
    def __init__(self, plotter, cloud, model, legacy_actors, preset="compare", dof=False, style="reference"):
        if style not in ("reference", "release"):
            raise ValueError("style must be 'reference' or 'release'")
        self.style = style  # reference = Rongxi's Reference V1 colours and explicit focus
        self.focal_disk = reference_style.SETTINGS["close_focal_disk"] if style == "reference" else CONFIG["vtk_focal_disk"]
        self.plotter = plotter
        self.cloud = cloud
        self.legacy = legacy_actors
        self.preset = preset
        self.dof = dof
        self.palette = CONFIG.get("default_palette", "direction")
        self.visible = True
        self.vessel_projection = vessel_flow_projection(model)
        self.supported_segments = int(np.count_nonzero(model.valid))
        self.actors = []
        self.mappers = []
        self.update(model)
        for i in range(len(self.legacy)):
            plotter.subplot(0, i)
            mapper = sphere_mapper(cloud)
            actor = vtkActor()
            actor.SetMapper(mapper)
            matte_material(actor.GetProperty())
            plotter.add_actor(actor, name=f"matte_bubbles_{i}", reset_camera=False)
            self.actors.append(actor)
            self.mappers.append(mapper)
        self.apply()

    def update(self, model):
        if len(model.ids) == 0:
            # VTK accepts zero RGB tuples; PyVista's shaped-empty-array adapter does not.
            colors = vtkUnsignedCharArray()
            colors.SetName("houdini_rgb")
            colors.SetNumberOfComponents(3)
            colors.SetNumberOfTuples(0)
            self.cloud.GetPointData().AddArray(colors)
            self.cloud["display_radius_mm"] = np.empty(0, dtype=np.float32)
            self.cloud.set_active_scalars("speed")
            return
        if hasattr(model, "display_rgb"):
            if self.palette == CONFIG["default_palette"] and self.style == "reference":
                self.cloud["houdini_rgb"] = reference_style.speed_rgb8(model.section_speed_mm_s)
            elif self.palette == CONFIG["default_palette"]:
                self.cloud["houdini_rgb"] = np.array(model.display_rgb, copy=True)
            else:
                mono = np.rint(255*np.asarray(CONFIG["mono_srgb"])).astype(np.uint8)
                self.cloud["houdini_rgb"] = np.tile(mono, (len(model.ids), 1))
            self.cloud["display_radius_mm"] = np.array(model.display_radius, copy=True)
            self.cloud.set_active_scalars("speed")
            return
        speed = np.asarray(self.cloud["speed"])
        rgb, radii = appearance_arrays(
            model.ids, model.peak[model.edge], speed, self.palette,
            direction_projection=self.vessel_projection[model.edge],
            section_speed=section_speed_for_state(model) if self.palette == "section_speed" else None)
        if self.palette == "section_speed" and self.style == "reference":
            rgb = reference_style.speed_rgb8(section_speed_for_state(model))  # same radii, new colours
        self.cloud["houdini_rgb"] = rgb
        self.cloud["display_radius_mm"] = radii
        self.cloud.set_active_scalars("speed")

    def is_matte(self, index):
        return self.preset == "houdini" or (self.preset == "compare" and index == 1)

    def apply(self):
        p = self.plotter
        for i in range(len(self.legacy)):
            p.subplot(0, i)
            renderer = p.renderer
            matte = self.is_matte(i)
            self.actors[i].SetVisibility(self.visible and matte)
            self.legacy[i].SetVisibility(self.visible and not matte)
            p.set_background(CONFIG["background"] if matte else "#0a1321", all_renderers=False)
            renderer.remove_all_lights()
            if matte:
                add_release_lights(p)
            else:
                p.add_light(pv.Light(light_type="headlight", intensity=1.), only_active=True)
            if matte and self.dof:
                renderer.enable_depth_of_field(automatic_focal_distance=False)
                p.camera.SetFocalDisk(self.focal_disk)
                if self.style == "reference":
                    reference_style.focus_camera(p.camera, self.focal_disk)  # Rongxi's focus_camera
            else:
                renderer.disable_depth_of_field()
        for bar in p.scalar_bars.values():
            bar.SetVisibility(self.visible and self.preset == "original")

    def refocus(self):
        """Explicit focal distance: with automatic focus off VTK uses FocalDistance, not the look-at."""
        reference_style.focus_camera(self.plotter.camera, self.focal_disk)  # Rongxi's focus_camera

    def set_visible(self, value: bool):
        self.visible = value
        self.apply()

    def cycle(self):
        values = ("houdini", "original") if len(self.legacy) == 1 else ("compare", "houdini", "original")
        self.preset = values[(values.index(self.preset)+1) % len(values)]
        self.apply()

    def toggle_dof(self):
        self.dof = not self.dof
        self.apply()

    def metadata(self):
        return dict(
            color_semantics="One RGB per local vessel cross-section from Uc(s)=2*abs(Q)/(pi*R(s)^2), mm/s; blue slow, red fast; fixed 0-60 scale; independent of particle rho/theta",
            supported_segments=self.supported_segments, color_quantity=CONFIG["section_speed_scalar"],
            color_encodes_direction=False, per_particle_color_jitter=False, preset=self.preset,
            palette=self.palette, dof=self.dof, style=self.style, focal_disk=self.focal_disk, renderer="VTK OpenGL rasterization; not Karma path tracing",
            sphere_mapper=self.mappers[0].GetClassName(),
            radius_semantics="world-mm display radius, not measured size",
            limitations=["Directional camera lights approximate the light arrangement, not area-light shadows.",
                         "DOF is a VTK screen-space pass; focal disk is not Houdini f/5.6.",
                         "ID jitter is stable but does not reproduce VEX rand bit for bit."])


def add_speed_legend(renderer, style: str = "reference"):
    """Screen-space speed scale using the same palette as the bubbles."""
    lut = vtkLookupTable()
    lut.SetNumberOfTableValues(256)
    lo, hi = CONFIG["section_speed_range_mm_s"]
    lut.SetRange(lo, hi)
    lut.Build()
    colours = reference_style.speed_rgb if style == "reference" else section_speed_colors
    for i, rgb in enumerate(colours(np.linspace(lo, hi, 256))):
        lut.SetTableValue(i, *rgb, 1.)
    actor = vtkScalarBarActor()
    actor.SetLookupTable(lut)
    actor.SetTitle("Section center speed (mm/s)")
    actor.SetOrientationToHorizontal()
    actor.SetPosition(.64, .885)
    actor.SetWidth(.33)
    actor.SetHeight(.105)
    actor.SetNumberOfLabels(5)
    actor.SetLabelFormat("%.0f")
    actor.SetUnconstrainedFontSize(True)
    actor.GetTitleTextProperty().SetFontSize(17)
    actor.GetLabelTextProperty().SetFontSize(14)
    for prop in (actor.GetTitleTextProperty(), actor.GetLabelTextProperty()):
        prop.SetColor(.91, .94, .98)
        prop.SetFontFamilyToArial()
        prop.SetBold(False)
        prop.SetItalic(False)
        prop.SetShadow(False)
    actor.DrawBackgroundOn()
    actor.GetBackgroundProperty().SetColor(.025, .04, .07)
    actor.GetBackgroundProperty().SetOpacity(.85)
    actor.DrawFrameOff()
    renderer.AddViewProp(actor)
    return actor


def install_controls(plotter, bindings):
    """Keep mouse interaction; accept only the application's keys (no VTK stereo/wireframe keys)."""
    plotter.iren.clear_key_event_callbacks()
    for key, callback in bindings.items():
        def invoke(callback=callback):
            callback()
            if not plotter._closed:
                plotter.render()
        plotter.add_key_event(key, invoke)
    # VTK also sends a CharEvent after KeyPress; swallow it so e.g. "3" does not enable stereo.
    style = plotter.iren.interactor.GetInteractorStyle()
    observer_id = style.AddObserver("CharEvent", lambda obj, event: None)
    plotter.ren_win.StereoRenderOff()
    return style, observer_id


def relative_text(plotter, text, x, y, **kwargs):
    """Text positioned relative to the viewport, so it stays in place on resize."""
    actor = plotter.add_text(text, position=(0, 0), **kwargs)
    actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    actor.GetPositionCoordinate().SetValue(x, y)
    actor.GetTextProperty().SetBackgroundColor(.025, .04, .07)
    actor.GetTextProperty().SetBackgroundOpacity(.78)
    return actor
