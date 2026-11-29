"""Create one batch point actor, with no per-point sphere geometry."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import pyvista as pv


def create_point_actor(plotter: pv.Plotter, positions_mm: NDArray, *, style: str,
                       point_size: float, opacity: float, color: str,
                       gaussian_scale_mm: float | None = None,
                       name: str = "structural_localisations",
                       sprite_shape: str = "soft_gaussian") -> pv.Actor:
    """Render finite [x,y,z] mm (N,3) through a single points/Gaussian mapper.

    Coordinates are copied at the rendering boundary, retaining float dtype;
    they are not centered or independently normalized. Gaussian point_size is
    PyVista's visual scale control (in 0.49 it uses dataset length / 1300), not
    a measured particle diameter or a guaranteed pixel diameter. Plain points
    use pixel size. ``sphere_imposter`` uses a native batch mapper; its explicit
    gaussian_scale_mm parameter is a display radius in world mm. Opacity is a
    uniform display property. Raise ValueError for
    invalid coordinates/options. The caller owns the plotter lifetime.
    """
    values = np.asarray(positions_mm)
    if values.ndim != 2 or values.shape[1] != 3 or values.dtype.kind != "f":
        raise ValueError("positions_mm must be a floating array of shape (N,3)")
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Renderer requires nonempty finite coordinates")
    if style not in ("points_gaussian", "points"):
        raise ValueError("Point style must be points_gaussian or points")
    if sprite_shape not in ("soft_gaussian", "compact", "sphere_imposter"):
        raise ValueError("sprite_shape must be soft_gaussian, compact or sphere_imposter")
    if not np.isfinite(point_size) or point_size <= 0 or not np.isfinite(opacity) or not 0 <= opacity <= 1:
        raise ValueError("point_size must be positive and opacity between 0 and 1")
    import pyvista as pv

    mesh = pv.PolyData(np.array(values, copy=True, order="C"))
    if sprite_shape == "sphere_imposter":
        if style != "points_gaussian" or gaussian_scale_mm is None:
            raise ValueError("sphere_imposter requires points_gaussian and an explicit world-mm radius")
        from ulmvis.rendering.sphere_mapper import NativeSphereMapper

        mapper = NativeSphereMapper(mesh, radius_mm=gaussian_scale_mm)
        mapper.scalar_visibility = False
        actor = pv.Actor(mapper=mapper)
        actor.prop.color = color
        actor.prop.opacity = float(opacity)
        actor.prop.point_size = float(point_size)
        actor.prop.lighting = True
        actor.prop.ambient = .24
        actor.prop.diffuse = .70
        actor.prop.specular = .18
        actor.prop.specular_power = 20
        plotter.add_actor(actor, name=name, reset_camera=True)
        # create_scene starts without lights. Add one shared camera light only
        # when needed, never per frame or per point; existing light kits persist.
        if not plotter.renderer.lights:
            plotter.add_light(pv.Light(light_type="headlight", intensity=1.0))
        return actor
    actor = plotter.add_points(
        mesh, style=style, point_size=float(point_size), opacity=float(opacity), color=color,
        lighting=False, render_points_as_spheres=sprite_shape == "compact", emissive=False,
        show_scalar_bar=False, name=name, reset_camera=True,
    )
    if style == "points_gaussian":
        # vtkProperty stores point_size as a C float; Gaussian scale is a double.
        # Preserve the configured size instead of propagating that extra rounding.
        actor.mapper.scale_factor *= float(point_size) / actor.prop.point_size
        if gaussian_scale_mm is not None:
            if not np.isfinite(gaussian_scale_mm) or gaussian_scale_mm < 0:
                raise ValueError("gaussian_scale_mm must be nonnegative and finite")
            actor.mapper.scale_factor = float(gaussian_scale_mm)
    return actor

