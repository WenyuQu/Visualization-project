"""Native batch sphere imposters with the existing PyVista mapper data API.

This wrapper follows PyVista 0.49's mapper inheritance pattern and uses its
private ``_BaseDataSetMapper``. It is verified with PyVista 0.49.0 / VTK 9.7.1;
version changes need the isolated renderer smoke test. VTK generates native
imposters, without custom shader code or per-point sphere meshes. Import only
at the rendering boundary; numerical/data modules must not import this file.
"""

from __future__ import annotations

import math

from pyvista.plotting.mapper import _BaseDataSetMapper
from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLSphereMapper


class NativeSphereMapper(_BaseDataSetMapper, vtkOpenGLSphereMapper):
    """One PolyData mapper with a fixed world-coordinate display radius.

    Coordinates are mm in this project. Radius is a visual parameter, never a
    measured bubble size. ``scale_factor`` aliases that radius so the existing
    fixed-camera/scale validation and coherent input updates remain usable.
    VTK 9.7 stores radius as a C float: callers should record the actual getter
    value after setting it and keep that value fixed across rendered frames.
    """

    def __init__(self, dataset: object, *, radius_mm: float) -> None:
        """Wrap the input once, without constructing any sphere geometry."""
        super().__init__(dataset=dataset)
        self.scale_factor = radius_mm

    @property
    def scale_factor(self) -> float:
        """Return the display radius in the input's world coordinates (mm)."""
        return float(self.GetRadius())

    @scale_factor.setter
    def scale_factor(self, value: float) -> None:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Sphere imposter radius must be positive and finite")
        self.SetRadius(float(value))
