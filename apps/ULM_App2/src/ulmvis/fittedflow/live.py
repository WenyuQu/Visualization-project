"""Jerry's fitted-flow model, sampled live for the run viewer (30,000 density).

His model places every bubble inside a fitted tube: centreline + radius from
``geometry.npz``, cross-section position (rho, theta) and Poiseuille speed
2|Q|/(pi R^2)(1-rho^2). His ``geometry.npz`` is Rongxi's ``regularized_centerlines.npz``
of the 15-file reference reconstruction, array for array. Any other run gets its own
``geometry.npz`` + ``fit_input.npz`` from Jerry's fit (``ulmvis.fittedflow.fit``, start-window
stage *Fitted flow*), so the bubbles flow inside exactly the vessels drawn in the viewer.

Colours, radii and section speed come from Rongxi's ``display_arrays`` (Reference V1),
run from his own file through ``ulmvis.fittedflow.reference_style``.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from .inputs import INPUT_NAMES, FittedInputs

DENSITY = 30000  # Jerry's lighter supported density; 500,000 needs his precomputed cache


def sampler(inputs_dir: Path, density: int):
    """A fresh DenseSampler (Jerry's cohorts) for exports, e.g. Rongxi's 500,000 film."""
    from .dense import DenseSampler
    return DenseSampler(FittedInputs.load(Path(inputs_dir), verify=False), density)


def matches(inputs_dir: Path, centrelines: Path) -> bool:
    """True when the run's tube centrelines are exactly the fitted model's geometry."""
    try:
        if not all((Path(inputs_dir)/name).is_file() for name in INPUT_NAMES) or not Path(centrelines).is_file():
            return False
        with np.load(Path(inputs_dir)/"geometry.npz", allow_pickle=False) as a, \
                np.load(centrelines, allow_pickle=False) as b:
            return all(np.array_equal(a[k], b[k]) for k in ("xyz_mm", "radius_mm", "offsets"))
    except (OSError, ValueError, KeyError):
        return False


class LiveFittedFlow:
    def __init__(self, inputs_dir: Path, density: int = DENSITY):
        from .dense import DenseSampler
        # verify=False: a run's own fit is not the release file; ``matches`` checked its geometry.
        self._fresh = DenseSampler(FittedInputs.load(Path(inputs_dir), verify=False), density)
        self._sampler = None
        self._projection = None
        self.state = None

    def at(self, time_s: float):
        """Model state at ``time_s`` model seconds; going back restarts from t = 0."""
        time_s = max(0., float(time_s))
        last = self._sampler.samplers[0].last_time if self._sampler is not None else None
        if self._sampler is None or time_s < last-1e-12:
            self._sampler = copy.deepcopy(self._fresh)  # the sampler only runs forwards
        self.state = self._sampler.sample(time_s)
        return self.state

    def arrays(self):
        """xyz, ids, rgb (uint8), radius, section speed of the current state (Rongxi's rule)."""
        from . import reference_style
        state = self.state
        xyz, _speed, centre, radius = state.frame()
        rgb, radii, section = reference_style.rongxi.display_arrays(state, "reference")
        if self._projection is None:  # Jerry's per-vessel flow direction against his fixed world axis
            from .coloring import vessel_flow_projection
            self._projection = vessel_flow_projection(self._fresh.models[0])
        from .coloring import appearance_arrays
        direction, _ = appearance_arrays(state.ids, state.peak[state.edge], _speed, palette="direction",
                                         direction_projection=self._projection[state.edge])
        return dict(xyz=xyz, ids=np.asarray(state.ids), rgb=np.asarray(rgb, np.uint8), radius=np.asarray(radii),
                    direction_rgb=np.asarray(direction, np.uint8),
                    section=np.asarray(section), centre=centre, tube_radius=radius, edge=np.asarray(state.edge),
                    rho=np.asarray(state.rho))
