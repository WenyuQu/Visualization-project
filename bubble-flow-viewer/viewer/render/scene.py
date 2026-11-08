"""Draws a Dataset into a PyVista plotter for each view mode.

The UI calls `SceneRenderer.update(...)`; this class decides what meshes to
show. It knows nothing about Qt widgets.

Visual quality comes from a few real-time techniques borrowed from film and
scientific renderers (see `_setup_quality`): anti-aliasing, a three-point
light kit, shiny (specular) materials, ambient occlusion on solid vessels,
smooth vessel surfaces, and fading track trails behind each bubble.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter

from viewer.data import Dataset, visible_indices

from .flow_cloud import BACKGROUND as CLOUD_BACKGROUND, draw_flow_cloud

MODES = ("original", "vessels", "speed", "direction", "cloud", "density")
GRID_CELLS = 160        # density grid cells along the longest side (more = finer, slower)
TRAIL_FRAMES = 8        # how many past frames each bubble's trail shows

BACKGROUND_TOP = "#1A2533"
BACKGROUND_BOTTOM = "#06090D"


def bar_args(title: str) -> dict:
    """One consistent, readable colour bar on the right of the view."""
    return {"title": title + "\n", "vertical": True, "position_x": 0.87, "position_y": 0.22,
            "width": 0.04, "height": 0.45, "title_font_size": 14, "label_font_size": 12,
            "n_labels": 5, "fmt": "%.3g", "color": "#E6EDF3"}


# Material settings: how shiny and how lit each kind of object looks.
SHINY = {"ambient": 0.08, "diffuse": 0.9, "specular": 0.5, "specular_power": 35}
GLASS = {"ambient": 0.2, "diffuse": 0.5, "specular": 0.9, "specular_power": 60}


@dataclass
class Layers:
    vessel_surface: bool = True
    bubbles: bool = True
    context: bool = False
    trails: bool = True


@dataclass
class ViewSettings:
    mode: str = "speed"
    speed_range: tuple[float, float] = (0.0, 80.0)
    layers: Layers = field(default_factory=Layers)
    persistence: float = 0.3     # flow cloud: share of the recording kept on screen


def trail_lines(ds: Dataset, idx: np.ndarray, frame: int) -> pv.PolyData | None:
    """Line segments joining each bubble to its previous detection on the same track.

    Adds 'speed' and 'age_opacity' (1 = newest, fading to 0.1) per point.
    """
    if len(idx) < 2:
        return None
    order = np.lexsort((ds.frames[idx], ds.track_ids[idx]))
    ordered = idx[order]
    same_track = ds.track_ids[ordered][1:] == ds.track_ids[ordered][:-1]
    starts = np.flatnonzero(same_track)
    if len(starts) == 0:
        return None
    lines = np.column_stack([np.full(len(starts), 2), starts, starts + 1]).ravel()
    mesh = pv.PolyData(ds.positions[ordered], lines=lines)
    age = (frame - ds.frames[ordered]) / max(TRAIL_FRAMES, 1)
    mesh["speed"] = ds.speed[ordered]
    mesh["age_opacity"] = np.clip(1.0 - age, 0.1, 1.0)
    return mesh


def resample_tracks(ds: Dataset, step: float) -> np.ndarray:
    """Points spaced `step` apart along every track (straight lines between detections).

    Building density from these, rather than from raw detections, makes each
    track count equally per millimetre: a slow bubble detected many times in
    one spot no longer creates a false hotspot, and sparse tracks still trace
    continuous vessels. This is how ULM papers accumulate tracks.
    """
    out = []
    order = np.lexsort((ds.frames, ds.track_ids))
    tids = ds.track_ids[order]
    bounds = np.flatnonzero(np.diff(tids)) + 1
    for track in np.split(order, bounds):
        p = ds.positions[track]
        if len(p) < 2:
            out.append(p)
            continue
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] == 0:
            out.append(p[:1])
            continue
        n = max(int(np.ceil(s[-1] / step)) + 1, 2)
        si = np.linspace(0.0, s[-1], n)
        out.append(np.column_stack([np.interp(si, s, p[:, k]) for k in range(3)]))
    return np.vstack(out)


def robust_max(values: np.ndarray) -> float:
    """99.5th percentile of the non-zero values: a 'maximum' that ignores rare hotspots."""
    nz = values[values > 0]
    return float(np.percentile(nz, 99.5)) if len(nz) else 1.0


def latest_per_track(ds: Dataset, idx: np.ndarray) -> np.ndarray:
    """For each track among `idx`, its most recent detection.

    Works when detections arrive at irregular times (a bubble need not have a
    detection on exactly the current frame).
    """
    if len(idx) == 0:
        return idx
    order = np.lexsort((ds.frames[idx], ds.track_ids[idx]))
    ordered = idx[order]
    last = np.append(ds.track_ids[ordered][1:] != ds.track_ids[ordered][:-1], True)
    return ordered[last]


class SceneRenderer:
    def __init__(self, plotter: pv.Plotter):
        self.plotter = plotter
        self.dataset: Dataset | None = None
        self._density: pv.ImageData | None = None
        self._surface: pv.PolyData | None = None
        self._ssao_on = False
        self.size = 1.0          # data extent (mm); glyph and marker sizes scale with it
        self.shown_indices = np.array([], dtype=int)
        self._background = None
        self.plotter.theme.font.color = "#E6EDF3"   # readable colour-bar labels
        self._setup_quality()

    def _setup_quality(self) -> None:
        """Global settings that make everything look smoother and more 3D."""
        p = self.plotter
        self._set_background("gradient")                         # soft vertical gradient
        p.enable_lightkit()                                       # key, fill and back lights
        p.add_light(pv.Light(position=(1, -1, 2), focal_point=(0, 0, 0),  # extra side light
                             intensity=0.35, light_type="camera light"))
        p.enable_depth_peeling(number_of_peels=6)                 # correct see-through surfaces
        try:
            p.enable_anti_aliasing("fxaa")                        # smooth jagged edges
        except Exception:                                         # unsupported on some GPUs
            pass

    def _set_background(self, kind: str) -> None:
        if kind == self._background:
            return
        if kind == "black":
            self.plotter.set_background(CLOUD_BACKGROUND)
        else:
            self.plotter.set_background(BACKGROUND_BOTTOM, top=BACKGROUND_TOP)
        self._background = kind

    def _set_ssao(self, on: bool) -> None:
        """Ambient occlusion darkens creases where vessels meet: strong depth cue.

        Only used for solid vessels; it does not suit see-through surfaces.
        """
        if on == self._ssao_on:
            return
        try:
            if on:
                self.plotter.enable_ssao(radius=0.03 * self.size, bias=0.0005 * self.size,
                                         kernel_size=64, blur=True)
            else:
                self.plotter.disable_ssao()
            self._ssao_on = on
        except Exception:
            self._ssao_on = False

    # ------------------------------------------------------------ data
    def set_dataset(self, ds: Dataset) -> None:
        self.dataset = ds
        self.size = float(np.ptp(ds.positions, axis=0).max()) or 1.0
        self._ssao_on = False
        try:
            self.plotter.disable_ssao()         # re-enabled with the new size when needed
        except Exception:
            pass
        self._density = self._make_density(ds)
        self._surface = self._make_surface(self._density)
        # clear_actors(), not clear(): clear() also deletes the lights,
        # which leaves every surface flat and unshaded
        self.plotter.clear_actors()
        self.plotter.add_axes(color="#E6EDF3")

    @staticmethod
    def _make_density(ds: Dataset) -> pv.ImageData:
        extent = float(np.ptp(ds.positions, axis=0).max()) or 1.0
        voxel = extent / GRID_CELLS
        lo = ds.positions.min(axis=0) - 5 * voxel
        hi = ds.positions.max(axis=0) + 5 * voxel
        bins = np.maximum(np.ceil((hi - lo) / voxel).astype(int), 2)
        samples = resample_tracks(ds, step=voxel / 2)
        counts, _ = np.histogramdd(samples, bins=bins, range=list(zip(lo, hi)))
        counts = gaussian_filter(counts, sigma=1.4)
        grid = pv.ImageData(dimensions=counts.shape, spacing=(voxel,) * 3, origin=lo)
        grid["density"] = counts.ravel(order="F")
        return grid

    @staticmethod
    def _make_surface(density: pv.ImageData) -> pv.PolyData | None:
        surface = density.contour([0.12 * robust_max(density["density"])], scalars="density")
        if not surface.n_points:
            return None
        # Taubin smoothing removes the voxel "staircase" without shrinking vessels
        surface = surface.smooth_taubin(n_iter=60, pass_band=0.05)
        return surface.compute_normals(auto_orient_normals=True)

    # ------------------------------------------------------------ drawing
    def update(self, frame: int, view: ViewSettings, reset_camera: bool = False) -> None:
        ds = self.dataset
        if ds is None:
            return
        p = self.plotter
        for name in ("bubbles", "arrows", "surface", "density", "context", "trails",
                     "cloud_0", "cloud_1", "cloud_2", "cloud_dashes"):
            p.remove_actor(name, render=False)
        for title in list(p.scalar_bars.keys()):
            p.remove_scalar_bar(title, render=False)

        idx = visible_indices(ds, frame, TRAIL_FRAMES)
        mode, layers = view.mode, view.layers
        self._set_ssao(mode == "vessels")
        self._set_background("black" if mode == "cloud" else "gradient")

        if mode == "cloud":
            self.shown_indices = draw_flow_cloud(
                p, ds, frame, view.persistence,
                {**bar_args("Flow vs probe"), "n_labels": 0})
            if reset_camera:
                self.reset_view()
            p.render()
            return

        if layers.context:
            p.add_points(ds.positions[::10], color="#5A6A7C", point_size=2,
                         opacity=0.15, name="context", pickable=False)

        if mode == "density":
            p.add_volume(self._density, scalars="density", cmap="magma",
                         clim=(0, robust_max(self._density["density"])),
                         opacity="sigmoid", shade=True, name="density",
                         scalar_bar_args=bar_args("Bubble density"))
        elif self._surface is not None and (mode == "vessels" or layers.vessel_surface):
            if mode == "vessels":
                p.add_mesh(self._surface, color="#D8C3B0", smooth_shading=True,
                           name="surface", pickable=False, **SHINY)
            else:  # glassy shell so bubbles inside stay visible
                p.add_mesh(self._surface, color="#9FB4CC", opacity=0.14, smooth_shading=True,
                           name="surface", pickable=False, **GLASS)

        if len(idx) == 0 or not layers.bubbles or mode in ("vessels", "density"):
            self.shown_indices = np.array([], dtype=int)
            if reset_camera:
                self.reset_view()
            p.render()
            return

        # Bubbles are drawn only at their newest position; older ones form the trail.
        newest = latest_per_track(ds, idx) if mode != "original" else idx
        self.shown_indices = newest if len(newest) else idx

        if mode in ("speed", "direction") and layers.trails:
            trails = trail_lines(ds, idx, frame)
            if trails is not None:
                p.add_mesh(trails, scalars="speed", cmap="viridis", clim=view.speed_range,
                           opacity="age_opacity", line_width=3, render_lines_as_tubes=True,
                           show_scalar_bar=False, name="trails", pickable=False)

        pts = pv.PolyData(ds.positions[self.shown_indices])
        if mode == "original":
            p.add_points(pts, color="#C8D2DE", point_size=6,
                         render_points_as_spheres=True, name="bubbles", **SHINY)
        elif mode == "speed":
            pts["Speed (mm/s)"] = ds.speed[self.shown_indices]
            p.add_points(pts, scalars="Speed (mm/s)", cmap="viridis",
                         clim=view.speed_range, point_size=10,
                         scalar_bar_args=bar_args("Speed (mm/s)"),
                         render_points_as_spheres=True, name="bubbles", **SHINY)
        elif mode == "direction":
            v = ds.velocities[self.shown_indices]
            pts["vectors"] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
            pts["Angle (deg)"] = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
            arrow = pv.Arrow(tip_length=0.35, tip_radius=0.18, shaft_radius=0.07)
            arrows = pts.glyph(orient="vectors", scale=False, factor=0.035 * self.size, geom=arrow)
            p.add_mesh(arrows, scalars="Angle (deg)", cmap="twilight", clim=(-180, 180),
                       smooth_shading=True, name="arrows", pickable=False,
                       scalar_bar_args=bar_args("Flow angle (deg)"), **SHINY)
            # invisible points (no scalars, so no colour bar) so clicking still finds a bubble
            p.add_points(pv.PolyData(pts.points), opacity=0.0, point_size=10, name="bubbles")

        if reset_camera:
            self.reset_view()
        p.render()

    def reset_view(self) -> None:
        """A three-quarter view from above: shows depth far better than straight on."""
        self.plotter.view_isometric()
        self.plotter.camera.elevation = -10
        self.plotter.reset_camera()
        self.plotter.camera.zoom(1.3)

    def highlight(self, position) -> None:
        """Ring the selected bubble; pass None to clear it."""
        self.plotter.remove_actor("selection", render=False)
        if position is not None:
            self.plotter.add_mesh(pv.Sphere(radius=0.015 * self.size, center=position), color="#5AA9FF",
                                  style="wireframe", line_width=2, name="selection",
                                  pickable=False)
        self.plotter.render()
