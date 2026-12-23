"""Four reusable native point batches with independently owned VTK arrays."""
from __future__ import annotations
import numpy as np

class Batch:
    """Keep the dataset, actor, vtkPoints and vtk data arrays across frames."""
    def __init__(self, plotter, *, name: str, sphere: bool, scale: float, emissive: bool):
        from ulmvis.rendering.point_actor import create_point_actor
        self.actor = create_point_actor(plotter, np.zeros((1, 3)), style="points_gaussian", point_size=.8,
            opacity=1., color="white", gaussian_scale_mm=scale, name=name,
            sprite_shape="sphere_imposter" if sphere else "soft_gaussian")
        self.mesh = self.actor.mapper.dataset
        self.mesh.point_data["display_rgba"] = np.zeros((1, 4), np.uint8)
        self.mesh.point_data["V_total_representative"] = np.zeros(1)
        self.mesh.point_data["splat_multiplier"] = np.ones(1)
        self.mesh.set_active_scalars("display_rgba")
        self.actor.mapper.SetArrayName("display_rgba")
        self.actor.mapper.scalar_map_mode, self.actor.mapper.color_mode = "point", "direct"
        self.actor.mapper.scalar_visibility = True
        if not sphere:
            self.actor.mapper.emissive = emissive
            self.actor.mapper.SetBoundScale(3.)
            self.actor.mapper.SetScaleArray("splat_multiplier")
        self.ids = (self.actor.__this__, self.mesh.__this__, self.mesh.GetPoints().__this__)
        self.last_count = 1

    def update(self, xyz: np.ndarray, speed: np.ndarray, colors: np.ndarray, multiplier=None) -> None:
        from vtkmodules.util.numpy_support import vtk_to_numpy
        if xyz.shape != (len(speed), 3) or colors.shape != (len(speed), 4) or not np.isfinite(xyz).all():
            raise ValueError("Aligned finite display arrays required")
        size = len(xyz)
        array = self.mesh.GetPoints().GetData()
        array.SetNumberOfTuples(size)
        vtk_to_numpy(array)[:] = xyz
        array.Modified(); self.mesh.GetPoints().Modified()
        for key, value in (("V_total_representative", speed), ("display_rgba", colors),
                           ("splat_multiplier", np.ones(size) if multiplier is None else multiplier)):
            array = self.mesh.GetPointData().GetArray(key)
            array.SetNumberOfTuples(size)
            vtk_to_numpy(array)[:] = value
            array.Modified()
        if self.last_count != size:
            # One shared vertex cell array, not per-particle geometry/actors.
            self.mesh.verts = np.column_stack((np.ones(size, np.int64), np.arange(size))).ravel()
            self.last_count = size
        self.mesh.Modified()
        self.actor.visibility = bool(size)
        assert self.ids == (self.actor.__this__, self.mesh.__this__, self.mesh.GetPoints().__this__)
        assert not np.shares_memory(self.mesh.points, xyz)
        assert self.mesh.n_lines == 0

class RawBatch(Batch):
    def update(self, xyz, speed, colors, multiplier=None) -> None:
        super().update(xyz, speed, colors, multiplier)
        # An explicit named raw field prevents display-normalised numbers being
        # confused with physical mm/s. Both owned VTK arrays remain unchanged.
        from vtkmodules.util.numpy_support import vtk_to_numpy
        key = "V_total_representative_raw"
        if key not in self.mesh.point_data:
            self.mesh.point_data[key] = np.array(speed, dtype=float, copy=True)
        else:
            array = self.mesh.GetPointData().GetArray(key)
            array.SetNumberOfTuples(len(speed))
            vtk_to_numpy(array)[:] = speed
            array.Modified()
