"""Two unchanged R1 simulation cohorts matching the reference 500k scene."""
from __future__ import annotations
import numpy as np

from .inputs import FittedInputs
from .model import FittedModel
from .sampling import DisplaySampler

DENSE_ID_OFFSET = 1 << 48
COHORTS = ((0, 30000, 20261105), (1, 470000, 20261107))


class DenseState:
    def __init__(self, parts, time_s):
        self.parts = parts
        self.prototype = parts[0]
        self.t = float(time_s)
        self.edge = np.concatenate([s.edge for s in parts])
        self.position = np.concatenate([s.position for s in parts])
        self.rho = np.concatenate([s.rho for s in parts])
        self.theta = np.concatenate([s.theta for s in parts])
        self.local_simulation_id = np.concatenate([s.ids for s in parts])
        self.cohort = np.concatenate([np.full(len(s.ids), i, dtype=np.int8) for i, s in enumerate(parts)])
        self.ids = self.local_simulation_id+self.cohort.astype(np.int64)*DENSE_ID_OFFSET
        # Original Houdini identity kept for comparison; the 64-bit key above stays unique.
        self.houdini_ids = self.local_simulation_id+self.cohort.astype(np.int64)*10000000
        self._frame = None

    def __getattr__(self, name):
        return getattr(self.prototype, name)

    def frame(self):
        if self._frame is None:
            self._frame = FittedModel.frame(self)
        return self._frame


class DenseSampler:
    def __init__(self, inputs: FittedInputs, density: int = 500000):
        if density not in (30000, 500000):
            raise ValueError("Supported density: 30000 or 500000")
        cohorts = COHORTS[:1 if density == 30000 else 2]
        self.density = density
        self.models = [FittedModel(inputs, expected_bubbles=count, seed=seed) for _, count, seed in cohorts]
        self.samplers = [DisplaySampler(model) for model in self.models]
        self.model = self.models[0]
        self.meta = dict(
            target_count=density,
            cohorts=[dict(cohort=i, target_count=n, seed=s) for i, n, s in cohorts],
            source_model_step_s=.001, geometry_radius_scale=1., static_surface_points=0, history_points=0,
            viewer_global_id="local_simulation_id + cohort * 2^48",
            houdini_reference_id="local_simulation_id + cohort * 10000000",
            interpretation="Synthetic display density, not measured microbubble concentration")

    def sample(self, time_s):
        return DenseState([s.sample(time_s) for s in self.samplers], time_s)
