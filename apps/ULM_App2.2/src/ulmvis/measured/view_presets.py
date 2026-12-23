"""Camera bookmarks used by the run viewer, independent of film framing and flow colour."""
from __future__ import annotations

import hashlib

import numpy as np

from .film import Shot


# The archived gold_blue_full view was framed on a specific rat-brain branch.
# Check the measured geometry and counts before using its physical coordinates.
# Sorting the counts makes the match independent of file order, paths and names.
_BRANCH_BOUNDS_MM = (
    (0.08269037306308746, -0.008620224893093109, 0.0009719537338241935),
    (10.58167552947998, 11.120452880859375, 13.727362632751465),
)
_BRANCH_COUNTS_SHA256 = "d761d910f3387c6ff10cc93c017e6892cd3740656c3a5c428ad1fb5d75ef2c5d"


def _has_branch_view(meta: dict) -> bool:
    if (meta.get("blocks"), meta.get("heads"), meta.get("tracks")) != (168, 16626256, 5747763):
        return False
    counts = meta.get("counts_per_block")
    if not isinstance(counts, list) or len(counts) != 168 or not all(isinstance(n, int) for n in counts):
        return False
    bounds = np.asarray(meta.get("world_bounds", ()), dtype=float)
    if bounds.shape != (2, 3) or not np.allclose(bounds, _BRANCH_BOUNDS_MM, atol=1.e-6, rtol=0.):
        return False
    signature = ",".join(map(str, sorted(counts))).encode("ascii")
    return hashlib.sha256(signature).hexdigest() == _BRANCH_COUNTS_SHA256


def viewer_home(dataset, mode: str, aspect: float):
    """Fit the original 16:9 branch view without cropping it on narrower screens."""
    if mode != "detail" or not _has_branch_view(dataset.meta):
        return dataset.home(mode, aspect)
    return Shot(
        center=np.array([5.279999999999999, 8.379999999999999, 8.745000000000001]),
        axes=np.array([
            [-0.029975391669679885, -0.758499895206843, -0.6509833983024892],
            [-0.5215464863221135, 0.5674589722354022, -0.6371652669712924],
            [0.8526961583702054, 0.32041882560291157, -0.4126027601700506],
        ]),
        height=max(2.18 * 9 / 16, 2.18 / aspect),
        slab=0.76,
    )
