"""Original D8-V analytic path motion; no renderer or measured-clock claim."""
from __future__ import annotations
import numpy as np
from .paths import PathBank
from ulmvis.data.display import DisplayFrame

class FlowSchedule:
    def __init__(self, bank: PathBank, paths: np.ndarray, phase_s: np.ndarray, *, fade_fraction: float = .08):
        self.bank = bank
        self.paths = np.array(paths, dtype=np.int64, copy=True)
        self.phase = np.array(phase_s, dtype=float, copy=True)
        if (self.paths.ndim != 1 or self.paths.shape != self.phase.shape or not len(paths)
                or np.any(self.paths < 0) or np.any(self.paths >= len(bank.length_mm))
                or not np.isfinite(self.phase).all() or not 0 < fade_fraction <= .25):
            raise ValueError("Valid slots, phases and fade fraction required")
        self.duration = bank.duration_data_s[self.paths]
        if np.any(self.phase < 0) or np.any(self.phase >= self.duration):
            raise ValueError("Initial time phase must be in [0,T)")
        self.speed = bank.V_total_representative[self.paths]
        self.fade_fraction = fade_fraction
        self.paths.flags.writeable = False
        self.phase.flags.writeable = False

    def frame(self, t_sim_s: float) -> DisplayFrame:
        if not np.isfinite(t_sim_s) or t_sim_s < 0:
            raise ValueError("Simulation time must be finite and nonnegative")
        total = self.phase+t_sim_s
        ratio = total/self.duration
        if np.max(ratio)*len(self.paths) > np.iinfo(np.int64).max/2:
            raise ValueError("Instance ID capacity exceeded")
        generation = np.floor(ratio).astype(np.int64)
        age = total-generation*self.duration
        # Correct one-ULP division boundary errors without changing physical dt.
        over, under = age >= self.duration, age < 0
        generation += over.astype(np.int64)-under.astype(np.int64)
        age = np.where(over, age-self.duration, np.where(under, age+self.duration, age))
        arc = age*self.speed
        arc = np.minimum(arc, self.bank.length_mm[self.paths])
        xyz, tangent, edge = self.bank.evaluate(self.paths, arc)
        fraction = age/self.duration
        opacity = np.minimum(np.minimum(fraction, 1-fraction)/self.fade_fraction, 1.)
        return DisplayFrame(float(t_sim_s), self.paths, generation*len(self.paths)+np.arange(len(self.paths)),
                            generation, age, generation*self.duration-self.phase, arc, xyz, tangent, edge,
                            self.speed, opacity)

    def tails(self, frame: DisplayFrame, *, fraction: float, samples: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Past arc positions within the CURRENT instance; points, never wrap lines."""
        if samples == 0:
            return np.empty((0, 3)), np.empty(0, np.int64), np.empty(0)
        lags = np.minimum(frame.age_sim_s, self.duration*fraction)[:, None]*np.linspace(1/(samples+1), 1, samples)
        age = frame.age_sim_s[:, None]-lags
        paths = np.repeat(self.paths, samples)
        arc = (age*self.speed[:, None]).ravel()
        positions = self.bank.evaluate(paths, arc)[0]
        opacity = (frame.opacity[:, None]*(1-np.arange(1, samples+1)/(samples+1))[None, :]*.45).ravel()
        opacity[np.repeat(frame.age_sim_s <= 0, samples)] = 0
        return positions, paths, opacity

    def events_between(self, previous: DisplayFrame, current: DisplayFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All endpoint completions, including multiple entire cycles between frames."""
        if current.t_sim_s < previous.t_sim_s:
            raise ValueError("Lifecycle interval must move forward")
        counts = current.generation-previous.generation
        slots = np.repeat(np.arange(len(self.paths)), counts)
        if not len(slots):
            return slots, slots.copy(), np.empty(0)
        start = np.repeat(np.cumsum(counts)-counts, counts)
        ended_generation = previous.generation[slots]+np.arange(len(slots))-start
        time = (ended_generation+1)*self.duration[slots]-self.phase[slots]
        return slots, ended_generation, time
