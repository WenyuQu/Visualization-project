"""Strict, portable configuration with explicit workspace ownership."""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
from importlib.resources import files
import json
from pathlib import Path
import numpy as np
from ulmvis.common.io import contained_path, read_json, write_json
from ulmvis.spatial.controller import DepthParameters

PRESETS = ("stable", "scientific", "presentation", "flow", "depth", "export")


def preset(name: str = "stable") -> dict:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset: {name}")
    return json.loads(files("ulmvis.presets").joinpath(name+".json").read_text(encoding="utf-8"))


def workspace(root: str | Path | None = None) -> Path:
    if root is not None:
        result = Path(root).resolve()
        if not result.is_dir():
            raise FileNotFoundError(f"Workspace does not exist: {result}")
        return result
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            return parent
    raise ValueError("Installed outside a checkout: supply --root with your data workspace")


def _keys(value: dict, template: dict, label: str) -> None:
    if not isinstance(value, dict) or set(value) != set(template):
        raise ValueError(f"Missing/unknown keys in {label}")


def _positive(value, label: str, *, integer: bool = False, zero: bool = False) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int,float)) or (integer and type(value) is not int)
            or not np.isfinite(value) or (value < 0 if zero else value <= 0)):
        raise ValueError(f"Invalid positive {'integer' if integer else 'number'}: {label}")


def validate(value: dict) -> None:
    base = preset()
    _keys(value, base, "configuration")
    if value["schema"] != "ulmvis-config-1.0" or not isinstance(value["name"], str):
        raise ValueError("Unsupported configuration schema/name")
    for section in ("paths", "data", "flow", "viewer", "export", "spatial", "rendering"):
        _keys(value[section], base[section], section)
    if not isinstance(value["data"]["sources"],list):
        raise ValueError("data.sources must be a list of relative paths")
    for path in list(value["paths"].values()) + value["data"]["sources"] + [value["data"]["raw_cache"]]:
        if not isinstance(path,str) or not path or Path(path).is_absolute() or ":" in path or "\\" in path or ".." in Path(path).parts:
            raise ValueError("Configuration paths must be workspace-relative POSIX paths")
    data, flow = value["data"], value["flow"]
    if not data["sources"] or not isinstance(data["source_file"],str) or data["sampling_strategy"] not in ("first", "seeded_random", "seeded_prefix"):
        raise ValueError("Explicit source and supported sampling strategy required")
    for key in ("max_tracks", "max_input_points", "max_mat_bytes"):
        _positive(data[key], key, integer=True)
    _positive(data["max_time_gap_s"], "max_time_gap_s")
    _positive(data["seed"], "data.seed", integer=True, zero=True)
    for key in ("seed", "particle_budget", "max_particles_per_path", "static_point_budget", "fps"):
        _positive(flow[key], key, integer=True, zero=key=="seed")
    for key in ("max_edge_length_mm", "coverage_cell_mm", "static_lod_cell_mm", "playback_time_scale", "duration_display_s"):
        _positive(flow[key], key)
    for key in ("fade_fraction", "tail_fraction"):
        if isinstance(flow[key],bool) or not isinstance(flow[key],(float,int)) or not 0 < flow[key] <= .25:
            raise ValueError(f"{key} must be in (0,.25]")
    if type(flow["tail_samples"]) is not int or not 0 <= flow["tail_samples"] <= 8:
        raise ValueError("tail_samples must be an integer in [0,8]")
    if round(flow["fps"] * flow["duration_display_s"]) < 2:
        raise ValueError("A cached playback requires at least two frames")
    v, ex, spatial, rendering = value["viewer"], value["export"], value["spatial"], value["rendering"]
    if v["view"] not in ("global", "closeup") or v["depth_mode"] not in ("A","B","C","D"):
        raise ValueError("Unknown view/depth mode")
    _positive(v["initial_frame"], "initial_frame", integer=True, zero=True)
    DepthParameters(**spatial["depth_defaults"])
    if spatial["baseline_modes"]!={"global":"R2-E","closeup":"R2-F"}:
        raise ValueError("The stable spatial backend uses R2-E/global and R2-F/closeup")
    for view in ("global", "closeup"):
        DepthParameters(focus_roi=spatial["focus_rois_mm"][view])
        camera = rendering["cameras"][view]
        for key in ("position","focal_point","view_up"):
            a=np.asarray(camera[key],dtype=float)
            if a.shape!=(3,) or not np.isfinite(a).all():raise ValueError(f"Invalid camera {key}")
        if not camera.get("parallel_projection",True):
            raise ValueError("Stable saved cameras are parallel; perspective is an interactive display control")
        from ulmvis.spatial.depth import CameraDepth
        CameraDepth.from_camera(camera, np.asarray([camera["focal_point"]]))
        for key in ("parallel_scale", "view_angle"):
            _positive(camera[key], key)
        style = rendering["styles"]["tuned_"+view]
        for layer in ("structure", "detail", "head", "tail"):
            _keys(style[layer], {"sigma_px_540":0,"max_sigma_mm":0,"alpha":0}, "style")
            _positive(style[layer]["sigma_px_540"], "sigma_px_540")
            _positive(style[layer]["max_sigma_mm"], "max_sigma_mm")
            if not 0 <= style[layer]["alpha"] <= 1:
                raise ValueError("Layer alpha must be in [0,1]")
    for key in ("slider_throttle_ms", "camera_throttle_ms"):
        _positive(spatial[key],key,integer=True)
    if ex["kind"] not in ("png", "mp4") or type(ex["overlay"]) is not bool:
        raise ValueError("Export kind must be png or mp4 with boolean overlay")
    if len(ex["resolution"]) != 2 or any(type(n) is not int or n < 200 for n in ex["resolution"]):
        raise ValueError("Export resolution must be two integers >=200")
    _positive(ex["start_frame"], "start_frame", integer=True, zero=True)
    _positive(ex["frame_count"], "frame_count", integer=True)
    s = rendering["support"]
    _keys(s, base["rendering"]["support"], "support")
    for key in ("radius_mm", "length_reference_mm", "boundary_margin_mm"):
        _positive(s[key], key)
    for key in ("neighbor_cap", "batch_size", "high_min_tracks", "mid_min_tracks"):
        _positive(s[key], key, integer=True)
    if s["neighbor_cap"] < 2:
        raise ValueError("Support unique-track query needs at least two neighbors")
    for key,val in s.items():
        if not np.isfinite(np.asarray(val,dtype=float)).all():
            raise ValueError(f"Nonfinite support setting: {key}")
    if len(s["weights"]) != 3 or np.any(np.asarray(s["weights"]) < 0) or not np.isclose(sum(s["weights"]),1):
        raise ValueError("Three nonnegative support weights summing to one required")
    for key,val in s.items():
        if key.endswith(("threshold", "multiplier")) and not 0 <= val <= 1:
            raise ValueError(f"Invalid support parameter: {key}")
        if key.endswith("percentile") and not 0 < val <= 100:
            raise ValueError(f"Invalid support percentile: {key}")


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    values: dict

    def path(self, key: str) -> Path:
        return contained_path(self.root, self.values["paths"][key])

    def save(self, path: Path) -> None:
        write_json(path, self.values)


def load_config(path: str | Path | None = None, *, root: str | Path | None = None, name: str = "stable") -> ProjectConfig:
    root_path = workspace(root)
    value = read_json(contained_path(root_path,path)) if path is not None else preset(name)
    validate(value)
    for configured in value["paths"].values():
        contained_path(root_path,configured)
    return ProjectConfig(root_path,deepcopy(value))
