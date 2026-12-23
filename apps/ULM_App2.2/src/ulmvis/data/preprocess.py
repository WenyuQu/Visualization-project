"""Bounded one-member loading through the audited Level-5 adapter."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from .discovery import discover_files
from .materialize import materialize_source
from .mat_reader import load_tracks
from .normalize import normalize_track
from .quality import validate_track
from .dataset import save_dataset
from ulmvis.common.io import contained_path, write_json, sha256


def preprocess(root: Path, settings: dict, directory: Path, *, actual_config: dict) -> dict:
    """Prepare the explicitly selected member; limits apply after whole cell load."""
    started = perf_counter()
    inventory = discover_files(tuple(contained_path(root, p) for p in settings["sources"]), root)
    selected = [s for s in inventory if s.source_file == settings["source_file"]]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one configured source {settings['source_file']!r}; found {len(selected)}")
    source = selected[0]
    path = materialize_source(source, contained_path(root, settings["raw_cache"]), max_bytes=settings["max_mat_bytes"])
    loaded = load_tracks(path, source, variable="tracks", max_tracks=settings["max_tracks"], max_points=settings["max_input_points"],
                         strategy=settings["sampling_strategy"], seed=settings["seed"])
    pairs = [validate_track(normalize_track(t), max_time_gap_s=settings["max_time_gap_s"]) for t in loaded.tracks]
    directory.mkdir(parents=True, exist_ok=False)
    report = {"schema": "ulmvis-preprocess-audit-1.0", "selected_source": source.source_file,
              "inventory": [{"source_file": s.source_file, "bytes": s.size_bytes, "crc32": s.crc32} for s in inventory],
              "total_cells": loaded.total_cells, "inspected_cells": len(loaded.selected_cell_indices),
              "accepted_tracks": len(pairs), "retained_rows": loaded.points_retained, "rejected_cells": loaded.rejected_cells,
              "quality": [asdict(q) for _,q in pairs], "whole_variable_load": True,
              "max_time_gap_s": settings["max_time_gap_s"], "elapsed_s": perf_counter()-started}
    write_json(directory / "config.json", actual_config)
    write_json(directory / "audit.json", report)
    save_dataset(directory, tuple(t for t,_ in pairs), provenance={"source_file": source.source_file, "member_crc32": source.crc32,
                 "member_bytes": source.size_bytes, "member_sha256": sha256(path), "coordinate_unit": "mm", "time_unit": "s"})
    return {k:v for k,v in report.items() if k not in ("quality", "inventory", "rejected_cells")}
