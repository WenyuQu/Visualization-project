"""Depth-aware stable scene over unchanged R2 layer appearance."""
from __future__ import annotations
from copy import deepcopy
from time import perf_counter
from typing import TYPE_CHECKING
import numpy as np
from .layers import DeclutterScene
from .camera import capture_camera_state
from ulmvis.spatial.depth import CameraDepth
from ulmvis.spatial.controller import DepthController, DepthParameters
if TYPE_CHECKING:
    from ulmvis.data.scene_assets import SceneAssets as DepthAssets
NAMES = ("structure", "detail", "head", "tail")

class DepthScene(DeclutterScene):
    def __init__(self, plotter, assets: DepthAssets, *, view="global", controller=None):
        self.depth_controller = controller or DepthController(DepthParameters(**assets.r3_config["depth_defaults"], focus_roi=assets.r3_config["focus_rois_mm"][view]))
        self.camera_depth = None
        self.layer_base, self.layer_xyz, self.layer_depths, self.layer_weights, self.coverage = {}, {}, {}, {}, {}
        self.depth_camera_key = None
        self.camera_revision = 0
        self.last_depth_update_ms = self.last_camera_update_ms = 0.
        self.depth_update_count = 0
        super().__init__(plotter, assets, mode=assets.r3_config["baseline_modes"][view], view=view)

    def restore_camera(self, view: str) -> None:
        self.mode = self.assets.r3_config["baseline_modes"][view]
        self.depth_controller.set_focus_roi(self.assets.r3_config["focus_rois_mm"][view])
        self.layer_base.clear()
        self.layer_xyz.clear()
        self.layer_depths.clear()
        self.layer_weights.clear()
        self.coverage.clear()
        super().restore_camera(view)

    def refresh_camera(self, *, force=False, geometry=False) -> bool:
        camera = capture_camera_state(self.plotter, gaussian_scale_mm=.015, point_size=.8)
        key = (tuple(camera["position"]), tuple(camera["focal_point"]), tuple(camera["view_up"]), camera["parallel_scale"],
               bool(camera["parallel_projection"]), camera["view_angle"], tuple(camera["clipping_range"]), tuple(self.plotter.window_size))
        if not force and key == self.depth_camera_key:
            return False
        start = perf_counter()
        self.camera_depth = CameraDepth.from_camera(camera, self.static_xyz)
        self.depth_camera_key = key
        self.camera_revision += 1
        changed = super().refresh_camera(force=True, geometry=geometry)
        self.last_camera_update_ms = 1000*(perf_counter()-start)
        return changed

    def _appearance(self, xyz, raw, alpha, layer):
        rgba, multipliers = super()._appearance(xyz, raw, alpha, layer)
        self.layer_base[layer] = rgba.copy()
        self.layer_xyz[layer] = xyz
        self.layer_depths[layer] = self.camera_depth.depths(xyz)
        return self._depth_rgba(layer), multipliers

    def _depth_rgba(self, layer: str) -> np.ndarray:
        xyz, base, depths = self.layer_xyz[layer], self.layer_base[layer], self.layer_depths[layer]
        weights = self.depth_controller.weights(xyz, self.camera_depth, depths=depths)
        rgba = base.copy()
        rgba[:, 3] = np.rint(base[:, 3].astype(float)*weights).astype(np.uint8)
        self.layer_weights[layer] = weights
        near, far = self.camera_depth.clipping_mm
        within_clip = (depths >= near) & (depths <= far)
        p = self.depth_controller.parameters
        if p.mode == "D" and p.focus_roi is not None:
            roi = np.asarray(p.focus_roi)
            focus = np.all((xyz >= roi[:, 0]) & (xyz <= roi[:, 1]), axis=1)
        else:
            focus = np.abs(self.camera_depth.normalize(depths)-p.focus) <= p.thickness/2
        self.coverage[layer] = {"total": len(xyz), "full_weight": int(np.sum(weights >= 1-1e-12)),
            "attenuated": int(np.sum((weights > 0) & (weights < 1-1e-12))), "factor_clipped": int(np.sum(weights == 0)),
            "positive_byte_alpha": int(np.sum(rgba[:, 3] > 0)), "positive_alpha_within_camera_clip": int(np.sum((rgba[:, 3] > 0) & within_clip)),
            "quantized_to_zero_from_positive_base": int(np.sum((base[:, 3] > 0) & (weights > 0) & (rgba[:, 3] == 0))),
            "focus_region": int(focus.sum()), "context_region": int((~focus).sum()),
            "behind_camera": int(np.sum(depths <= 0)), "outside_near_far": int(np.sum(~within_clip)),
            "mean_depth_factor": float(weights.mean()) if len(weights) else 0.}
        return rgba

    def refresh_depth(self) -> float:
        """Parameter-only updates write RGBA, never points, verts, velocity or scale."""
        start = perf_counter()
        for batch, name in zip(self.batches, NAMES):
            if name in self.layer_base:
                rgba = self._depth_rgba(name)
                batch.mesh.point_data["display_rgba"][:] = rgba
                batch.mesh.GetPointData().GetArray("display_rgba").Modified()
        self.last_depth_update_ms = 1000*(perf_counter()-start)
        self.depth_update_count += 1
        return self.last_depth_update_ms

    def set_depth_mode(self, mode: str) -> None:
        self.depth_controller.set_depth_mode(mode)
        self.refresh_depth()

    def metadata(self) -> dict:
        return {**super().metadata(), "depth_parameters": self.depth_controller.serialize(),
                "camera_depth": self.camera_depth.metadata(), "physical_window": self.depth_controller.physical_window(self.camera_depth),
                "display_coverage": deepcopy(self.coverage), "camera_revision": self.camera_revision,
                "last_camera_update_ms": self.last_camera_update_ms, "last_parameter_update_ms": self.last_depth_update_ms,
                "alpha_semantics": "round(existing R2 byte alpha * extra display factor), original RGB untouched; point-centre slab, not analytic splat-plane intersection",
                "execution": "CPU cached per-layer depth/alpha; GPU Gaussian/native blending/SSAA; static xyz/verts MTime unchanged on slider updates; actual driver transfer not isolated"}
