"""Transparent, speed-independent support heuristics on historical display points."""
from __future__ import annotations

from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree


DEFAULT = {"radius_mm": .12, "neighbor_cap": 64, "batch_size": 10000,
           "density_percentile": 90, "track_count_percentile": 90,
           "length_percentile": 75, "length_reference_mm": .15,
           "weights": [.40, .35, .25], "isolated_multiplier": .35,
           "boundary_margin_mm": .20, "boundary_multiplier": .85,
           "flagged_turn_multiplier": .8,
           "high_threshold": .74, "mid_threshold": .48,
           "high_min_tracks": 3, "mid_min_tracks": 2,
           "global_mid_threshold": .68, "closeup_mid_threshold": .42,
           "global_high_threshold": .84, "closeup_high_threshold": .74}


def support_scores(xyz: np.ndarray, track_ids: np.ndarray, length_mm: np.ndarray,
                   flagged_turn: np.ndarray, cfg: dict) -> tuple[dict, dict]:
    """No velocity is an input. Unique source tracks, not sample count, add support.

    Radius count is exact on the frozen 500k LOD point set. Unique track count
    uses up to 64 nearest points inside that radius, hence is a lower bound in
    dense regions. Boundary means cloud AABB, never a vessel wall.
    """
    xyz = np.asarray(xyz)
    n = len(xyz)
    if (xyz.shape != (n, 3) or n < 2 or any(np.asarray(x).shape != (n,) for x in (track_ids, length_mm, flagged_turn))
            or not np.isfinite(xyz).all() or not np.isfinite(length_mm).all() or np.any(length_mm <= 0)):
        raise ValueError("Finite aligned source geometry/length/flags required")
    start = perf_counter()
    tree = cKDTree(xyz)
    built = perf_counter()
    counts = tree.query_ball_point(xyz, cfg["radius_mm"], workers=1, return_length=True).astype(np.int32)
    counted = perf_counter()
    unique_tracks = np.empty(n, np.int32)
    k = min(cfg["neighbor_cap"], n)
    sentinel = int(np.max(track_ids))+1
    for first in range(0, n, cfg["batch_size"]):
        last = min(first+cfg["batch_size"], n)
        distance, neighbors = tree.query(xyz[first:last], k=k, workers=1)
        labels = np.where(distance <= cfg["radius_mm"], track_ids[neighbors], sentinel)
        labels.sort(axis=1)
        distinct = np.column_stack((np.ones(last-first, dtype=bool), labels[:, 1:] != labels[:, :-1]))
        unique_tracks[first:last] = np.sum(distinct & (labels != sentinel), axis=1)
    queried = perf_counter()
    density_norm = max(float(np.percentile(counts-1, cfg["density_percentile"])), 1.)
    track_norm = max(float(np.percentile(unique_tracks, cfg["track_count_percentile"])), 2.)
    length_norm = max(float(np.percentile(length_mm, cfg["length_percentile"])), cfg["length_reference_mm"])
    density = np.clip(np.log1p(counts-1)/np.log1p(density_norm), 0, 1)
    passes = np.clip(np.log1p(unique_tracks)/np.log1p(track_norm), 0, 1)
    length = np.clip(np.log1p(length_mm/cfg["length_reference_mm"])/np.log1p(length_norm/cfg["length_reference_mm"]), 0, 1)
    isolated = (unique_tracks <= 1) | (counts <= 3)
    bounds = np.column_stack((xyz.min(axis=0), xyz.max(axis=0)))
    edge_distance = np.min(np.minimum(xyz-bounds[:, 0], bounds[:, 1]-xyz), axis=1)
    boundary = edge_distance < cfg["boundary_margin_mm"]
    weights = np.asarray(cfg["weights"], dtype=float)
    if len(weights) != 3 or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError("Support weights must sum to one")
    score = weights[0]*density+weights[1]*passes+weights[2]*length
    score *= np.where(isolated, cfg["isolated_multiplier"], 1.)
    score *= np.where(boundary, cfg["boundary_multiplier"], 1.)
    score *= np.where(flagged_turn, cfg["flagged_turn_multiplier"], 1.)
    arrays = {"support_score": score, "radius_neighbor_count": counts, "unique_track_count_lower_bound": unique_tracks,
              "local_density_score": density, "trajectory_pass_score": passes, "trajectory_length_score": length,
              "isolated": isolated, "aabb_boundary": boundary, "flagged_turn": np.asarray(flagged_turn, dtype=bool)}
    timing = {"tree_build_s": built-start, "exact_radius_count_s": counted-built,
              "bounded_unique_track_query_s": queried-counted, "score_combination_s": perf_counter()-queried,
              "total_support_score_s": perf_counter()-start, "density_norm": density_norm,
              "track_norm": track_norm, "length_norm_mm": length_norm,
              "neighbor_cap_fraction": float(np.mean(counts > k)), "bounds_mm": bounds.tolist(),
              "semantics": "display evidence on frozen LOD, not anatomical confidence or independent detection count"}
    return arrays, timing


def partitions(data: dict, cfg: dict, *, view: str = "comparison") -> np.ndarray:
    score, tracks = data["support_score"], data["unique_track_count_lower_bound"]
    mid = cfg[{"comparison": "mid_threshold", "global": "global_mid_threshold", "closeup": "closeup_mid_threshold"}[view]]
    levels = np.zeros(len(score), dtype=np.uint8)
    levels[(score >= mid) & (tracks >= cfg["mid_min_tracks"])] = 1
    high = cfg["high_threshold" if view == "comparison" else view+"_high_threshold"]
    levels[(score >= high) & (tracks >= cfg["high_min_tracks"])] = 2
    return levels
