"""Deterministic spatial round robin, not first-N or point-count weighting."""
from __future__ import annotations
import numpy as np
from .paths import PathBank


def voxel_keys(xyz: np.ndarray, cell_mm: float) -> np.ndarray:
    return np.floor(np.asarray(xyz)/cell_mm).astype(np.int32)


def spatial_order(xyz: np.ndarray, cell_mm: float, rng: np.random.Generator) -> np.ndarray:
    """Random within each occupied cell, then one candidate/cell/round."""
    _, group = np.unique(voxel_keys(xyz, cell_mm), axis=0, return_inverse=True)
    order = np.lexsort((rng.random(len(xyz)), group))
    starts = np.r_[0, np.flatnonzero(np.diff(group[order]))+1]
    rank = np.arange(len(order))-np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    return order[np.lexsort((rng.random(len(order)), rank))]


def allocate(bank: PathBank, config: dict, budget: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(config["seed"])
    ids = np.arange(len(bank.length_mm))
    midpoint = bank.evaluate(ids, bank.length_mm/2)[0]
    order = spatial_order(midpoint, config["coverage_cell_mm"], rng)
    count = min(budget or config["particle_budget"], len(order)*config["max_particles_per_path"])
    paths = np.tile(order, config["max_particles_per_path"])[:count]
    totals = np.bincount(paths, minlength=len(ids))
    rank = np.arange(count)//len(order)
    phase = (rank+rng.random(count))/totals[paths]*bank.duration_data_s[paths]
    return paths, phase


def static_indices(bank: PathBank, config: dict) -> np.ndarray:
    budget = min(config["static_point_budget"], len(bank.xyz_mm))
    # Reserve an original point per path before LOD, when the budget permits.
    representatives = (bank.offsets[:-1]+bank.offsets[1:]-1)//2
    rng = np.random.default_rng(config["seed"]+1)
    if budget < len(representatives):
        return np.sort(representatives[spatial_order(bank.xyz_mm[representatives], config["static_lod_cell_mm"], rng)[:budget]])
    remaining = np.ones(len(bank.xyz_mm), bool)
    remaining[representatives] = False
    candidates = np.flatnonzero(remaining)
    order = spatial_order(bank.xyz_mm[candidates], config["static_lod_cell_mm"], rng)
    return np.sort(np.r_[representatives, candidates[order[:budget-len(representatives)]]])
