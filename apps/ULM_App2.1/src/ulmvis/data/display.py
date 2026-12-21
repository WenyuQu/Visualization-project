"""Immutable synthetic display snapshots, distinct from measured Track identities."""
from __future__ import annotations
from dataclasses import dataclass, fields
import numpy as np

@dataclass(frozen=True)
class DisplayFrame:
    t_sim_s: float
    path_indices: np.ndarray
    instance_ids: np.ndarray
    generation: np.ndarray
    age_sim_s: np.ndarray
    birth_sim_s: np.ndarray
    arc_mm: np.ndarray
    positions_mm: np.ndarray
    tangents: np.ndarray
    edge_left: np.ndarray
    representative_speed_mm_s: np.ndarray
    opacity: np.ndarray

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, np.ndarray):
                value.flags.writeable = False

@dataclass(frozen=True)
class Snapshot:
    frame: DisplayFrame
    tails: tuple[np.ndarray, np.ndarray, np.ndarray]

    @property
    def nbytes(self) -> int:
        return sum(getattr(self.frame, f.name).nbytes for f in fields(self.frame)
                   if isinstance(getattr(self.frame, f.name), np.ndarray)) + sum(x.nbytes for x in self.tails)
