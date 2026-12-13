"""Segment-wise visualisation of trajectory-fitted flow (not conserved network transport).

Ported unchanged in arithmetic and RNG call order from the teammates' ``fitted_model.py``;
the only changes are explicit inputs and no files written as a side effect.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import cumulative_trapezoid

from .inputs import FittedInputs

SAMPLES_PER_SEGMENT = 96


class FittedModel:
    def __init__(self, inputs: FittedInputs, expected_bubbles: int = 30000, seed: int = 20261105):
        self.peak = inputs.peak
        self.reference = inputs.reference
        self.source_xyz = inputs.source_xyz
        self.source_radius = inputs.source_radius
        self.offsets = inputs.offsets
        self.valid = np.isfinite(self.peak) & (np.abs(self.peak) > 1e-10)
        self.q = np.where(self.valid, self.peak*np.pi*self.reference**2/2, 0.)
        self.absq = np.abs(self.q)
        self.supported = np.flatnonzero(self.valid)
        ne = len(self.peak)
        n_s = SAMPLES_PER_SEGMENT
        self.vol = np.zeros(ne)
        self.length = np.zeros(ne)
        self.xyz = np.empty((ne, n_s, 3))
        self.radius = np.empty((ne, n_s))
        self.normal = np.empty_like(self.xyz)
        self.binormal = np.empty_like(self.xyz)
        for e, (lo, hi) in enumerate(zip(self.offsets[:-1], self.offsets[1:])):
            c = self.source_xyz[lo:hi]
            r = self.source_radius[lo:hi]
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
            volume = cumulative_trapezoid(np.pi*r*r, arc, initial=0)
            self.vol[e] = volume[-1]
            self.length[e] = arc[-1]
            at = np.linspace(0, volume[-1], n_s)
            self.xyz[e] = np.column_stack([np.interp(at, volume, c[:, k]) for k in range(3)])
            self.radius[e] = np.interp(at, volume, r)
            t = np.gradient(self.xyz[e], axis=0)
            t /= np.maximum(np.linalg.norm(t, axis=1)[:, None], 1e-20)
            axis = np.eye(3)[np.argmin(np.max(np.abs(t), axis=0))]
            n = np.cross(t, axis)
            n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-20)
            self.normal[e] = n
            self.binormal[e] = np.cross(t, n)
        # Parameters only control concentration and randomness, never fitted speeds.
        if expected_bubbles <= 0:
            raise ValueError("expected_bubbles must be positive")
        self.rng = np.random.default_rng(seed)
        self.concentration = expected_bubbles/self.vol[self.valid].sum()
        self.source_cdf = np.cumsum(self.absq[self.valid])
        self.source_sum = float(self.source_cdf[-1])
        self.source_cdf /= self.source_sum
        n = self.rng.poisson(expected_bubbles)
        self.edge = self.rng.choice(self.supported, n, p=self.vol[self.valid]/self.vol[self.valid].sum())
        self.position = self.rng.random(n)*self.vol[self.edge]
        self.rho = np.sqrt(self.rng.random(n))
        self.theta = self.rng.uniform(0, 2*np.pi, n)
        self.ids = np.arange(n)
        self.next_id = n
        self.initial = n
        self.injected = 0
        self.exited = 0
        self.t = 0.
        self.meta = dict(
            fitted_segments=int(self.valid.sum()), unsupported_segments=int((~self.valid).sum()),
            total_segments=ne, expected_bubbles=expected_bubbles, seed=seed, playback_scale=.02,
            training_files="tracks_001.mat-tracks_010.mat",
            fit="Umax = median[v_axial*(Rlocal/Rref)^2/(1-rho^2)]; one observation per track per segment",
            flow="Q=pi*Rref^2*Umax/2; signed Q sets direction; not rescaled",
            transport="Independent injection/removal per segment; no cross-junction identity or conservation",
            temporal_flow_enabled=False, color_limit_mm_s=60,
            interpretation="Fitted speeds are constrained by real tracks; animated bubbles are synthetic tracers, not track playback")

    def advance(self, dt: float) -> None:
        if dt < 0:
            raise ValueError("time cannot go backwards")
        # Local steady transport per segment; independent inlet births, outlet removal.
        self.position += 2*self.absq[self.edge]*(1-self.rho**2)*dt
        old_alive = self.position < self.vol[self.edge]
        self.exited += int((~old_alive).sum())
        for key in ("edge", "position", "rho", "theta", "ids"):
            setattr(self, key, getattr(self, key)[old_alive])
        new = self.rng.poisson(self.concentration*self.source_sum*dt)
        e = self.supported[np.searchsorted(self.source_cdf, self.rng.random(new))]
        rho = np.sqrt(1-np.sqrt(1-self.rng.random(new)))
        theta = self.rng.uniform(0, 2*np.pi, new)
        # Arrival times are uniform within the step; particles that already left are dropped.
        age = self.rng.random(new)*dt
        pos = 2*self.absq[e]*(1-rho*rho)*age
        alive = pos < self.vol[e]
        ids = np.arange(self.next_id, self.next_id+new)
        self.injected += new
        self.next_id += new
        self.exited += int((~alive).sum())
        for key, value in (("edge", e), ("rho", rho), ("theta", theta), ("position", pos), ("ids", ids)):
            setattr(self, key, np.r_[getattr(self, key), value[alive]])
        self.t += dt
        assert len(self.ids) == self.initial+self.injected-self.exited

    def frame(self):
        """Return (points, speed, centreline point, local radius) per particle."""
        e = self.edge
        fraction = self.position/self.vol[e]
        fraction = np.where(self.q[e] >= 0, fraction, 1-fraction)
        last = self.xyz.shape[1]-1
        at = np.clip(fraction*last, 0, last)
        left = np.minimum(at.astype(int), last-1)
        a = at-left

        def interp(array):
            return array[e, left]+(array[e, left+1]-array[e, left])*(a[:, None] if array.ndim == 3 else a)
        c = interp(self.xyz)
        r = interp(self.radius)
        n = interp(self.normal)
        b = interp(self.binormal)
        n /= np.linalg.norm(n, axis=1)[:, None]
        b -= np.sum(b*n, axis=1)[:, None]*n
        b /= np.linalg.norm(b, axis=1)[:, None]
        points = c+(self.rho*r)[:, None]*(np.cos(self.theta)[:, None]*n+np.sin(self.theta)[:, None]*b)
        speed = 2*self.absq[e]/(np.pi*r*r)*(1-self.rho**2)
        return points, speed, c, r
