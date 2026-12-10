"""Extract original contiguous moving polylines using the unchanged D8-V policy."""
from __future__ import annotations
from collections import Counter
from collections.abc import Sequence
import numpy as np
from ulmvis.data.models import Track
from ulmvis.analysis.segments import split_valid_segments
from .paths import PathBank, pack_paths


def build_paths(tracks: Sequence[Track], *, max_edge_length_mm: float) -> tuple[PathBank, list[dict], dict]:
    if not np.isfinite(max_edge_length_mm) or max_edge_length_mm <= 0:
        raise ValueError("A positive display jump bound in mm is required")
    parts, records, exclusions, jumps = [], [], [], []
    reasons: Counter = Counter()
    for track in tracks:
        prepared = split_valid_segments(track)
        if prepared.rejected_reason:
            reasons[prepared.rejected_reason] += 1
            exclusions.append({"track_id": track.track_id, "reason": prepared.rejected_reason})
            continue
        for segment in prepared.segments:
            xyz = np.asarray(track.xyz_mm[segment.start:segment.stop], float)
            distance = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
            cut = np.flatnonzero(distance > max_edge_length_mm)
            for index in cut:
                jumps.append({"track_id": track.track_id, "left_row": int(track.source_sample_indices[segment.start+index]),
                              "edge_length_mm": float(distance[index])})
            bounds = np.r_[0, cut+1, len(xyz)]
            for a,b in zip(bounds[:-1], bounds[1:]):
                start, stop = segment.start+int(a), segment.start+int(b)
                points = np.asarray(track.xyz_mm[start:stop], float)
                times, rows = track.time_s[start:stop], track.source_sample_indices[start:stop]
                length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
                if len(points) < 2 or not length > 0 or not np.isfinite(length):
                    reason = "singleton_no_positive_speed" if len(points) < 2 else "zero_or_nonfinite_length"
                    reasons[reason] += 1
                    exclusions.append({"track_id": track.track_id, "reason": reason, "rows": rows.tolist()})
                    continue
                duration = float(np.diff(times).sum())
                if not np.isfinite(length/duration) or length/duration <= 0:
                    reasons["invalid_representative_speed"] += 1
                    exclusions.append({"track_id": track.track_id, "reason": "invalid_representative_speed"})
                    continue
                path_index = len(parts)
                parts.append((points, times, rows, track.cell_index))
                delta = np.diff(points, axis=0)
                ds = np.linalg.norm(delta, axis=1)
                tangent = delta[ds > 0]/ds[ds > 0, None]
                turn = np.degrees(np.arccos(np.clip(np.sum(tangent[1:]*tangent[:-1], axis=1), -1, 1)))
                records.append({"path_index": path_index, "path_id": f"{track.block_id}|{track.track_id}|rows:{rows[0]}-{rows[-1]}",
                    "source_block_id": track.block_id, "source_trajectory_id": track.track_id,
                    "source_segment_id": segment.segment_id, "source_member": track.source_file,
                    "cell_index_matlab": track.cell_index, "row_first_zero_based": int(rows[0]),
                    "row_last_zero_based": int(rows[-1]), "samples": len(points),
                    "t_data_start_s": float(times[0]), "t_data_end_s": float(times[-1]),
                    "length_mm": length, "duration_data_s": duration, "V_total_representative_mm_s": length/duration,
                    "maximum_step_mm": float(ds.max()), "zero_length_edges": int((ds == 0).sum()),
                    "maximum_turn_degrees": float(turn.max(initial=0)),
                    "quality_flags": "A_C_continuous;display_step_bound;"+("turn_over_120deg_not_anatomically_validated" if np.any(turn > 120) else "anatomy_unverified")})
    return pack_paths(parts), records, {"reasons": dict(reasons), "excluded": exclusions, "cut_edges": jumps}
