"""Lossless, pickle-free normalized Track storage, grouped by coordinate dtype."""
from __future__ import annotations
from dataclasses import asdict, fields
from pathlib import Path
import numpy as np
from .models import Track
from ulmvis.common.io import read_json, write_json, verify_payload, commit_manifest

SCHEMA = "ulmvis-tracks-1.0"
ARRAY_FIELDS = ("xyz_mm", "time_s", "source_sample_indices", "valid_samples", "valid_edges")


def save_dataset(directory: Path, tracks: tuple[Track, ...], *, provenance: dict) -> None:
    """Save every row, including invalid, empty and singleton tracks; no repair."""
    groups: dict[str, list[Track]] = {}
    for track in tracks:
        if track.valid_edges is None:
            raise ValueError("Continuity validation must precede normalized caching")
        groups.setdefault(track.xyz_mm.dtype.str, []).append(track)
    arrays, metadata = {}, {}
    for group, (dtype, members) in enumerate(groups.items()):
        prefix, start, edge_start = f"g{group}", 0, 0
        for name in ARRAY_FIELDS:
            arrays[f"{prefix}_{name}"] = np.concatenate([getattr(t, name) for t in members], axis=0)
        for track in members:
            row = {f.name: getattr(track, f.name) for f in fields(track) if f.name not in ARRAY_FIELDS}
            if track.track_id in metadata:
                raise ValueError("Duplicate composite trajectory identity")
            row.update(group=prefix, dtype=dtype, start=start, stop=start+len(track.time_s), edge_start=edge_start,
                       edge_stop=edge_start+len(track.valid_edges))
            metadata[track.track_id] = row
            start, edge_start = row["stop"], row["edge_stop"]
    with (directory / "tracks.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    write_json(directory / "tracks.json", [metadata[t.track_id] for t in tracks])
    commit_manifest(directory, schema=SCHEMA, names=["tracks.npz", "tracks.json", "config.json", "audit.json"],
                    provenance=provenance, time_reference="unknown", track_count=len(tracks),
                    sample_count=sum(len(t.time_s) for t in tracks))


def load_dataset(directory: Path) -> tuple[Track, ...]:
    manifest = read_json(directory / "manifest.json")
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unsupported normalized trajectory cache schema")
    verify_payload(directory, manifest)
    with np.load(directory / "tracks.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    for value in arrays.values():
        if value.dtype.kind not in "biuf":
            raise ValueError("Numeric/mask arrays required; pickle is forbidden")
        value.flags.writeable = False
    result = []
    for record in read_json(directory / "tracks.json"):
        row = dict(record)
        group, dtype = row.pop("group"), row.pop("dtype")
        start, stop = row.pop("start"), row.pop("stop")
        left, right = row.pop("edge_start"), row.pop("edge_stop")
        for name in ARRAY_FIELDS:
            row[name] = arrays[f"{group}_{name}"][left:right] if name == "valid_edges" else arrays[f"{group}_{name}"][start:stop]
        if row["xyz_mm"].dtype.str != dtype:
            raise ValueError("Coordinate precision does not match source metadata")
        for name in ("cell_subscripts", "original_shape", "processing_records"):
            row[name] = tuple(row[name])
        result.append(Track(**row))
    if len(result) != manifest["track_count"] or sum(len(t.time_s) for t in result) != manifest["sample_count"]:
        raise ValueError("Normalized data count mismatch")
    return tuple(result)
