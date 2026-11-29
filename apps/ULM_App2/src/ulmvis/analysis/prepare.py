"""Offline support/velocity analysis of a prepared path bank, independent of graphics."""
from __future__ import annotations
import numpy as np
from .support import support_scores, partitions
from .statistics import speed_stats, coverage


def analyse_paths(bank, indices: np.ndarray, records: list[dict], settings: dict) -> tuple[dict, dict, dict]:
    """Score the fixed source-position LOD; velocities are never support inputs."""
    paths = np.searchsorted(bank.offsets, indices, side="right")-1
    flags = np.array(["turn_over_120deg" in r["quality_flags"] for r in records], dtype=bool)
    xyz, raw = bank.xyz_mm[indices], bank.V_total_representative[paths]
    support, timing = support_scores(xyz, bank.path_cell[paths], bank.length_mm[paths], flags[paths], settings)
    support.update({"level_"+view: partitions(support, settings, view=view) for view in ("comparison", "global", "closeup")})
    support.update(source_vertex_indices=indices, source_path_indices=paths, source_track_cell=bank.path_cell[paths],
                   V_total_representative_raw=raw)
    count = np.bincount(paths, minlength=len(bank.length_mm))
    support["path_support_mean"] = np.divide(np.bincount(paths, weights=support["support_score"], minlength=len(bank.length_mm)),
                                           count, out=np.zeros(len(bank.length_mm)), where=count > 0)
    static = {"xyz_mm": xyz, "source_vertex_indices": indices, "speed_mm_s": raw, "path_speeds": bank.V_total_representative}
    report = {"guide_paths": len(bank.length_mm), "path_vertices": len(bank.xyz_mm), "static_points": len(indices),
              "raw_path_speeds_mm_s": speed_stats(bank.V_total_representative), "static_speeds_mm_s": speed_stats(raw),
              "coverage": coverage(xyz), "support_timing": timing,
              "partitions": {v: np.bincount(support['level_'+v], minlength=3).tolist() for v in ("comparison", "global", "closeup")}}
    return support, static, report
