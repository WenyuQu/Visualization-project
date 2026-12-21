"""Small, resolution-limited integration example for the ULMvis reconstruction API v1.

This illustrates the interface. A smoothed sample count does not measure vessel walls.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes


def reconstruct(job):
    """Return XYZ vertices in mm and zero-based triangles in the same physical frame."""
    lower, upper = job.bounds_mm
    extent = upper - lower
    step = float(extent.max()) / 96
    if step <= 0:
        raise ValueError("The density example needs distinct spatial positions.")
    origin = lower - 4 * step
    grid = np.zeros(np.ceil(extent / step).astype(int) + 9, dtype=np.float32)
    for batch in job.batches():
        finite = np.isfinite(batch.xyz_mm).all(axis=1) & np.isfinite(batch.time_ms)
        index = np.rint((batch.xyz_mm[finite] - origin) / step).astype(int)
        np.add.at(grid, tuple(index.T), 1)
    job.progress(0.7, "Smoothing the sample counts")
    density = gaussian_filter(grid, sigma=1.0)
    job.progress(0.9, "Extracting the example surface")
    vertices, faces, _, _ = marching_cubes(
        density, level=0.10 * float(density.max()), spacing=(step,) * 3, allow_degenerate=False
    )
    return vertices + origin, faces
