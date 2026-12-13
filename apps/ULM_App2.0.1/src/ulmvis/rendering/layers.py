"""Stable support-aware layers; consumes snapshots and never evaluates trajectories."""
from __future__ import annotations
from time import perf_counter
from typing import TYPE_CHECKING
import numpy as np
from .batch import RawBatch
from .camera import capture_camera_state
from .colors import DisplayColors
from ulmvis.spatial.geometry import roi_mask, depth_factors
if TYPE_CHECKING:
    from ulmvis.data.scene_assets import SceneAssets as Assets

class DeclutterScene:
    def __init__(self, plotter, assets: Assets, *, mode: str, view: str, color_override: dict | None = None):
        self.plotter, self.assets, self.config = plotter, assets, assets.config
        self.static = assets.cache.static
        self._snapshot = None
        self.color_override = color_override
        self.size = tuple(plotter.window_size)
        self.mode, self.view = mode, view
        self.batches = [RawBatch(plotter, name=name, sphere=False, scale=.01, emissive=False)
                        for name in ("structure", "detail", "heads", "tails")]
        self.structure, self.detail, self.heads, self.tails = self.batches
        self.history = self.structure  # camera/viewer adapter, never an extra actor
        self.heads.actor.visibility = self.tails.actor.visibility = False
        plotter.set_background("black")
        plotter.disable_anti_aliasing()
        plotter.enable_anti_aliasing("ssaa", multi_samples=4)
        self.restore_camera(view)

    def _configure(self) -> None:
        cfg, mode = self.config, self.mode
        self.bounds = cfg["roi_bounds_mm"] if self.view == "closeup" else None
        within = roi_mask(self.static["xyz_mm"], self.bounds)
        self.reference_xyz = self.static["xyz_mm"][within]
        partition = "global" if mode == "R2-E" else "closeup" if mode == "R2-F" else "comparison"
        levels = self.assets.support["level_"+partition]
        self.layer_masks = {"structure": within if mode == "Baseline" else within & (levels > 0) if mode == "R2-A" else within & (levels == 2),
                            "detail": within & (levels == 1) if mode not in ("Baseline", "R2-A") else np.zeros(len(within), bool)}
        visible = self.layer_masks["structure"] | self.layer_masks["detail"]
        self.static_xyz, self.static_speed = self.static["xyz_mm"][visible], self.static["speed_mm_s"][visible]
        self.static_indices = self.static["source_vertex_indices"][visible]
        if mode in ("Baseline", "R2-A"):
            base = cfg["base_C"]
            self.style = {name: {"sigma_px_540": base["sigma_pixels"][key], "max_sigma_mm": base[key+"_scale_mm"],
                                 "alpha": base["static_alpha" if key == "static" else "head_alpha"]}
                          for name, key in (("structure", "static"), ("detail", "static"), ("head", "head"), ("tail", "tail"))}
        else:
            self.style = cfg["styles"]["layered" if mode in ("R2-B", "R2-C") else "tuned_"+self.view]
        self.defocus = .65 if mode in ("Baseline", "R2-A", "R2-B", "R2-C") else .30
        if self.color_override is not None:
            color = self.color_override
        elif mode in ("Baseline", "R2-A", "R2-B"):
            color = {"limits": None, "gamma": 1., "label": "C0 original range"}
        elif mode in ("R2-C", "R2-D"):
            color = {"limits": cfg["display_ranges_from_retained_points"]["comparison"]["P5_P95"], "gamma": 1.,
                     "label": "C1 retained global P5-P95"}
        else:
            percentiles = [2, 98] if self.view == "global" else [5, 95]
            color = {"limits": np.percentile(self.static_speed, percentiles).tolist(), "gamma": 1.,
                     "label": f"C3 {self.view} retained P{percentiles[0]}-P{percentiles[1]}"}
        self.colors = DisplayColors(cfg["original_color_scale"], **color)
        threshold = cfg["recommended_dynamic_display"][self.view+"_min_path_support"]
        self.allowed_paths = (self.assets.support["path_support_mean"] >= threshold) if mode in ("R2-E", "R2-F") else np.ones(len(self.static["path_speeds"]), bool)

    def restore_camera(self, view: str) -> None:
        self.view = view
        self._configure()
        state, c = self.config["cameras"][view], self.plotter.camera
        c.position, c.focal_point, c.up = state["position"], state["focal_point"], state["view_up"]
        c.parallel_projection, c.parallel_scale = True, state["parallel_scale"]
        c.view_angle, c.clipping_range = state["view_angle"], state["clipping_range"]
        self._camera_key = None
        self.refresh_camera(force=True, geometry=True)

    def set_mode(self, mode: str) -> None:
        if mode not in ("Baseline", "R2-A", "R2-B", "R2-C", "R2-D", "R2-E", "R2-F"):
            raise ValueError(mode)
        self.mode = mode
        self._configure()
        self.refresh_camera(force=True, geometry=True)

    def _appearance(self, xyz, raw, alpha, layer: str):
        static = layer in ("structure", "detail")
        factor = depth_factors(xyz, self.camera_spec, *self.focus_depths, .45 if static else .75)
        forward = np.asarray(self.camera_spec["focal_point"])-self.camera_spec["position"]
        forward /= np.linalg.norm(forward)
        depths = (xyz-np.asarray(self.camera_spec["position"]))@forward
        near, far = self.focus_depths
        focus = near+.35*(far-near)
        behind = np.clip((depths-focus)/max(far-focus, 1e-12), 0, 1)
        sigma_px = self.scales[layer]*self.size[1]/(2*self.camera_spec["parallel_scale"])
        multiplier = np.sqrt(1+(behind*self.defocus*(self.size[1]/540)/sigma_px)**2)
        rgba = self.colors.rgba(raw, alpha*factor/(multiplier*multiplier))
        return rgba, multiplier

    def refresh_camera(self, *, force=False, geometry=False) -> bool:
        camera = capture_camera_state(self.plotter, gaussian_scale_mm=.015, point_size=.8)
        self.size = tuple(self.plotter.window_size)
        key = (tuple(camera["position"]), tuple(camera["focal_point"]), tuple(camera["view_up"]), camera["parallel_scale"], self.size)
        if not force and key == self._camera_key:
            return False
        self.camera_spec, self._camera_key = camera, key
        self.scales = {name: min(style["max_sigma_mm"], 2*camera["parallel_scale"]*style["sigma_px_540"]/540)
                       for name, style in self.style.items()}
        forward = np.asarray(camera["focal_point"])-camera["position"]
        forward /= np.linalg.norm(forward)
        self.focus_depths = np.quantile((self.reference_xyz-np.asarray(camera["position"]))@forward, [.02, .98])
        for batch, name in zip(self.batches, ("structure", "detail", "head", "tail")):
            batch.actor.mapper.scale_factor = self.scales[name]
        for batch, name in ((self.structure, "structure"), (self.detail, "detail")):
            mask = self.layer_masks[name]
            xyz, raw = self.static["xyz_mm"][mask], self.static["speed_mm_s"][mask]
            rgba, multipliers = self._appearance(xyz, raw, self.style[name]["alpha"], name)
            if geometry:
                batch.update(xyz, raw, rgba, multipliers)
            else:
                for field, values in (("display_rgba", rgba), ("splat_multiplier", multipliers)):
                    batch.mesh.point_data[field][:] = values
                    batch.mesh.GetPointData().GetArray(field).Modified()
        self.geometry_mtimes = [b.mesh.GetPoints().GetMTime() for b in (self.structure, self.detail)]
        if self._snapshot is not None:
            self.display(self._snapshot)
        return True

    def display(self, snapshot) -> dict:
        start = perf_counter()
        self._snapshot = snapshot
        frame = snapshot.frame
        keep = roi_mask(frame.positions_mm, self.bounds) & self.allowed_paths[frame.path_indices]
        self.displayed_slot_indices = np.flatnonzero(keep)
        xyz, raw = frame.positions_mm[keep], frame.representative_speed_mm_s[keep]
        rgba, multipliers = self._appearance(xyz, raw, self.style["head"]["alpha"]*frame.opacity[keep], "head")
        self.heads.update(xyz, raw, rgba, multipliers)
        xyz, paths, alpha = snapshot.tails
        keep_tail = roi_mask(xyz, self.bounds) & self.allowed_paths[paths]
        xyz, raw = xyz[keep_tail], self.static["path_speeds"][paths[keep_tail]]
        rgba, multipliers = self._appearance(xyz, raw, self.style["tail"]["alpha"]*alpha[keep_tail], "tail")
        self.tails.update(xyz, raw, rgba, multipliers)
        assert self.geometry_mtimes == [b.mesh.GetPoints().GetMTime() for b in (self.structure, self.detail)]
        return {"update_rgba_buffer_ms": 1000*(perf_counter()-start), "structure_count": self.structure.mesh.n_points,
                "detail_count": self.detail.mesh.n_points, "dynamic_count": int(keep.sum()), "tail_count": int(keep_tail.sum())}

    def draw(self) -> float:
        start = perf_counter()
        self.plotter.render()
        self.plotter.ren_win.WaitForCompletion()
        return 1000*(perf_counter()-start)

    def metadata(self) -> dict:
        return {"mode": self.mode, "view": self.view, "colors": self.colors.metadata(), "layer_style": self.style,
                "defocus_px_540": self.defocus, "world_sigmas_mm": self.scales, "camera": self.camera_spec,
                "size": self.size, "support_bounds_mm": self.bounds, "static_points": len(self.static_xyz),
                "structure_count": self.structure.mesh.n_points, "detail_count": self.detail.mesh.n_points,
                "dynamic_display_count": self.heads.mesh.n_points, "scientific_dynamic_count": 45000,
                "raw_speed_fields_unchanged": True, "actor_count": 4, "no_lines": all(b.mesh.n_lines == 0 for b in self.batches),
                "dynamic_selection": "same original cached slots; time-independent source-path support mask; ROI applied independently"}

    def close(self) -> None:
        self.plotter.close()
