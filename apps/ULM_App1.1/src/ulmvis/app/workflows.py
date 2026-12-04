"""Application orchestration only: shared data, analysis and flow implementations."""
from __future__ import annotations
from dataclasses import fields
from pathlib import Path
from time import perf_counter
import numpy as np
from .config import ProjectConfig
from ulmvis.common.io import read_json, write_json, sha256, verify_payload, commit_manifest, frame_hash, array_hash


def analyse(config: ProjectConfig, source: Path, directory: Path) -> dict:
    from ulmvis.data.dataset import load_dataset
    from ulmvis.flow.build_paths import build_paths
    from ulmvis.flow.selection import allocate, static_indices
    from ulmvis.analysis.prepare import analyse_paths

    started = perf_counter()
    tracks = load_dataset(source)
    flow = config.values["flow"]
    bank, records, excluded = build_paths(tracks, max_edge_length_mm=flow["max_edge_length_mm"])
    del tracks
    chosen, phases = allocate(bank, flow)
    indices = static_indices(bank, flow)
    support, static, report = analyse_paths(bank, indices, records, config.values["rendering"]["support"])
    directory.mkdir(parents=True, exist_ok=False)
    config.save(directory/"config.json")
    bank.save(directory/"guide_paths.npz")
    for name, arrays in (("schedule", {"slot_paths": chosen, "initial_phase_s": phases, "static_indices": indices}),
                         ("static", static), ("display_support",support)):
        with (directory / (name+".npz")).open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    write_json(directory/"path_sources.json",records)
    write_json(directory/"excluded.json",excluded)
    report["elapsed_s"] = perf_counter()-started
    report["particle_slots"] = len(chosen)
    write_json(directory/"statistics.json",report)
    commit_manifest(directory,schema="ulmvis-analysis-1.0",names=["config.json","guide_paths.npz","schedule.npz","static.npz",
                    "display_support.npz","path_sources.json","excluded.json","statistics.json"],
                    dataset_manifest_sha256=sha256(source/"manifest.json"), source_member=read_json(source/"manifest.json")["provenance"])
    return {k:v for k,v in report.items() if k not in ("raw_path_speeds_mm_s", "static_speeds_mm_s", "support_timing")}


def simulate(config: ProjectConfig, source: Path, directory: Path) -> dict:
    """Stream scientific snapshots to disk, publishing both manifests last."""
    import shutil
    from ulmvis.flow.paths import PathBank
    from ulmvis.flow.simulation import FlowSchedule
    from ulmvis.data.display_cache import SCHEMA

    started = perf_counter()
    manifest = read_json(source/"manifest.json")
    if manifest["schema"] != "ulmvis-analysis-1.0":
        raise ValueError("Unsupported analysis schema")
    verify_payload(source,manifest)
    prepared_config = read_json(source/"config.json")
    # Allocation/selection must match; duration/fps/fade/tails are evaluated here.
    evaluated = {"duration_display_s","fps","playback_time_scale","fade_fraction","tail_fraction","tail_samples"}
    for key,value in config.values["flow"].items():
        if key not in evaluated and value != prepared_config["flow"][key]:
            raise ValueError(f"Analysis must be regenerated after changing flow.{key}")
    if config.values["rendering"]["support"] != prepared_config["rendering"]["support"]:
        raise ValueError("Analysis must be regenerated after changing support settings")
    bank = PathBank.load(source/"guide_paths.npz")
    with np.load(source/"schedule.npz", allow_pickle=False) as archive:
        schedule_arrays = {name: archive[name] for name in archive.files}
    f = config.values["flow"]
    schedule = FlowSchedule(bank,schedule_arrays["slot_paths"],schedule_arrays["initial_phase_s"],fade_fraction=f["fade_fraction"])
    directory.mkdir(parents=True,exist_ok=False)
    cache = directory/"cache"
    (cache/"frames").mkdir(parents=True)
    config.save(directory/"config.json")
    shutil.copy2(source/"display_support.npz",directory/"display_support.npz")
    shutil.copy2(source/"static.npz",cache/"static.npz")
    count = round(f["duration_display_s"]*f["fps"])
    viewer_config = {"schema":SCHEMA,"frame_count":count,"fps":f["fps"],"duration_display_s":count/f["fps"],
                     "simulation_rate":f["playback_time_scale"],"particle_count":len(schedule.paths),
                     "static_count":len(schedule_arrays["static_indices"]),"resolution":config.values["export"]["resolution"],
                     "time_reference":"unknown","mode":"synthetic_track_mean_display_only"}
    write_json(cache/"viewer_config.json",viewer_config)
    records=[]
    for index in range(count):
        frame = schedule.frame((index/f["fps"])*f["playback_time_scale"])
        tails = schedule.tails(frame,fraction=f["tail_fraction"],samples=f["tail_samples"])
        path = cache/"frames"/f"{index:05d}.npz"
        with path.open("xb") as stream:
            np.savez(stream,**{field.name:getattr(frame,field.name) for field in fields(frame)},
                     tail_xyz=tails[0],tail_paths=tails[1],tail_alpha=tails[2])
        records.append({"index":index,"t_sim_s":frame.t_sim_s,"t_display_s":index/f["fps"],"sha256":sha256(path),
                        "bytes":path.stat().st_size,"science":frame_hash(frame),"tails":[array_hash(x) for x in tails]})
        if index % 75 == 0:
            print(f"Prepared scientific frame {index+1}/{count}",flush=True)
    commit_manifest(cache,schema=SCHEMA,names=["static.npz","viewer_config.json"],source_identity={},frames=records,
                    provenance={"analysis_manifest_sha256":sha256(source/"manifest.json"),"analysis":manifest,
                                "engine":"ulmvis.flow.simulation.FlowSchedule","version":"0.2.0"},
                    preparation_wall_s=perf_counter()-started)
    commit_manifest(directory,schema="ulmvis-scene-1.0",names=["config.json","display_support.npz"],
                    cache_manifest_sha256=sha256(cache/"manifest.json"))
    return {"frames":count,"static_points":viewer_config["static_count"],"particle_slots":len(schedule.paths),
            "elapsed_s":perf_counter()-started,"science":"representative path motion; not synchronized measured flow"}
