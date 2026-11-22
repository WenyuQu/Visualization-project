"""Headless run plan behind the launcher: selected tracks → reconstruction → bubble scene.

No Qt here. Every stage is a separate Python process whose stdout lines are turned into
progress by ``Stage.parse``. A run lives in its own folder, which is also the workspace
the existing tools expect::

    <workspace>/runs/<name>/
        run.json                 selection and stage history
        ulmvis_config.json       stable preset pointed at the selected bubble source
        tracks/*.mat             links (or copies) of the selected files
        outputs/full_space_20um/            Rongxi's stage 1
        outputs/no_scale_no_cap/assets/     stages 2-3 (tubular_vessels.vtp)
        outputs/ulmvis/{tracks,analysis,scene}/  preprocess / analyse / flow
        failed/                  partial outputs moved aside before a retry (never deleted)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Callable

RUN_SCHEMA = "ulmvis-run-1.0"
MIN_FILES, MAX_FILES = 4, 16  # Rongxi's default segmentation needs >= 4 seed files
MAX_BUBBLE_SOURCE_BYTES = 268435456  # data.max_mat_bytes in the stable preset
CONFIG_NAME = "ulmvis_config.json"
VESSEL_MESH = "outputs/no_scale_no_cap/assets/tubular_vessels.vtp"
CENTRELINES = "outputs/no_scale_no_cap/assets/regularized_centerlines.npz"  # the tubes' centrelines and radii
SCENE = "outputs/ulmvis/scene"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def checkout_root() -> Path:
    """Repository root of an editable install (where ``reconstruction/`` lives)."""
    for parent in Path(__file__).resolve().parents:
        if (parent/"pyproject.toml").is_file() and (parent/"reconstruction"/"run_reconstruction.py").is_file():
            return parent
    raise FileNotFoundError("Reconstruction scripts not found: install the project from a checkout (pip install -e .)")


# --- progress parsing ----------------------------------------------------------------
@dataclass
class Progress:
    fraction: float | None = None  # None: stage running but no measurable progress
    message: str | None = None


def _json(line: str) -> dict | None:
    line = line.strip()
    if not line.startswith("{"):
        return None
    try:
        value = json.loads(line)
    except ValueError:
        return None
    return value if isinstance(value, dict) and "event" in value else None


def _ratio(event: dict, low: float, high: float) -> float:
    total = event.get("total") or 0
    return low+(high-low)*min(1., event.get("completed", 0)/total) if total else low


FULL_SPACE = {"memory": (.01, "Checking memory"), "check_source": (.02, "Checking cached votes"),
              "reuse_counts": (.6, "Reusing verified track votes"), "grid": (.15, "Building the voxel grid"),
              "smoothing": (.62, "Smoothing density"), "segment": (.7, "Segmenting vessels"),
              "marching_cubes": (.78, "Extracting the surface"), "surface": (.85, "Surface ready"),
              "skeletonize": (.88, "Skeletonising"), "validate": (.96, "Validating"), "complete": (1., "Density model complete")}
CONTINUOUS = {"memory": (.02, "Checking memory"), "recover_supported_network": (.05, "Recovering the supported network"),
              "check_short_gaps": (.2, "Bridging short gaps"), "recovery_complete": (.4, "Network recovered"),
              "surface": (.5, "Building the surface"), "smooth_surface": (.65, "Smoothing the surface"),
              "simplify_surface": (.75, "Simplifying"), "keep_full_topology": (.8, "Keeping full topology"),
              "skeleton": (.85, "Skeleton"), "preserve_detached_observations": (.95, "Keeping detached observations"),
              "complete": (1., "Connected network complete")}
TUBULAR = {"estimate_support_radii": (.05, "Estimating radii"), "radius_statistics": (.12, "Radius statistics"),
           "regularize_centerlines": (.15, "Regularising centrelines"), "reuse_verified_field": (.8, "Reusing field"),
           "tube_surface": (.82, "Extracting tube surface"), "tube_topology": (.9, "Checking topology"),
           "complete": (1., "Tube model complete")}
_FLOW_FRAME = re.compile(r"Prepared scientific frame (\d+)/(\d+)")
_FIT_FILE = re.compile(r"Fitted flow (\d+)/(\d+): (\S+)")
FITTED_FLOW = "outputs/fittedflow"  # Jerry's fit for this run: geometry.npz + fit_input.npz


class ProgressParser:
    """Turns stdout lines of one stage run into progress (unknown lines give an empty Progress)."""

    def __init__(self, stage: str, *, files: int = 1):
        self.stage = stage
        self.files = max(files, 1)
        self.scans = 0
        self.fraction = 0.

    def feed(self, line: str) -> Progress:
        result = self._parse(line)
        if result.fraction is not None:
            # Progress never goes backwards on screen, even if a script logs out of order.
            result.fraction = self.fraction = max(self.fraction, min(result.fraction, 1.))
        return result

    def _parse(self, line: str) -> Progress:
        stage, event = self.stage, _json(line)
        if stage == "prepare" and event and event["event"] == "copy":
            return Progress(_ratio(event, 0, 1), f"Linking track files {event['completed']}/{event['total']}")
        if stage in ("full_space", "continuous", "tubular") and event:
            name = event["event"]
            if stage == "full_space" and name == "scan":
                self.scans += 1
                return Progress(.02+.13*min(1, self.scans/self.files), f"Scanning {event.get('file', '')}")
            if stage == "full_space" and name == "accumulate":
                return Progress(_ratio(event, .15, .6), f"Voting tracks into voxels {event['completed']}/{event['total']}")
            if stage == "tubular" and name == "tube_field":
                return Progress(_ratio(event, .2, .8), f"Tube field {event['completed']}/{event['total']} slices")
            table = {"full_space": FULL_SPACE, "continuous": CONTINUOUS, "tubular": TUBULAR}[stage]
            if name in table:
                fraction, message = table[name]
                return Progress(fraction, message)
            return Progress()
        if stage == "fit":
            match = _FIT_FILE.search(line)
            if match:
                done, total, name = int(match.group(1)), int(match.group(2)), match.group(3)
                return Progress(.95*done/total, f"Fitting flow from {name} ({done}/{total})")
            return Progress()
        if stage == "flow":
            match = _FLOW_FRAME.search(line)
            if match:
                done, total = map(int, match.groups())
                return Progress(done/total, f"Animation frame {done}/{total}")
        return Progress()


# --- stages --------------------------------------------------------------------------
@dataclass(frozen=True)
class Stage:
    key: str
    title: str
    weight: float
    marker: str  # file that exists only after the stage completed

    def done(self, run: Path) -> bool:
        return (run/self.marker).is_file()


STAGES = (
    Stage("prepare", "Prepare selected track files", 2, "tracks/.complete"),
    Stage("full_space", "Reconstruction 1/3 · density segmentation", 40, "outputs/full_space_20um/assets/reconstruction_report.json"),
    Stage("continuous", "Reconstruction 2/3 · connected network", 15, "outputs/no_scale_no_cap/assets/reconstruction_report.json"),
    Stage("tubular", "Reconstruction 3/3 · tube model", 20, "outputs/no_scale_no_cap/assets/tubular_report.json"),
    Stage("fit", "Fitted flow · Jerry's speed fit", 12, FITTED_FLOW+"/fit_report.json"),
    Stage("preprocess", "Playback 1/3 · load tracks (observed bubbles)", 5, "outputs/ulmvis/tracks/manifest.json"),
    Stage("analyse", "Playback 2/3 · timeline", 10, "outputs/ulmvis/analysis/manifest.json"),
    Stage("flow", "Playback 3/3 · timeline frames", 8, "outputs/ulmvis/scene/manifest.json"),
)
BY_KEY = {stage.key: stage for stage in STAGES}
_OUTPUTS = {"full_space": ("outputs/full_space_20um", "outputs/no_scale_no_cap", FITTED_FLOW),
            "continuous": (FITTED_FLOW,), "tubular": (FITTED_FLOW,), "fit": (FITTED_FLOW,),
            "preprocess": ("outputs/ulmvis/tracks", "outputs/ulmvis/analysis", "outputs/ulmvis/scene"),
            "analyse": ("outputs/ulmvis/analysis", "outputs/ulmvis/scene"), "flow": ("outputs/ulmvis/scene",)}


def overall(run: Path, current: str | None = None, fraction: float | None = None) -> float:
    total = sum(s.weight for s in STAGES)
    value = sum(s.weight for s in STAGES if s.done(run))
    if current is not None and not BY_KEY[current].done(run) and fraction is not None:
        value += BY_KEY[current].weight*fraction
    return value/total


def pending(run: Path) -> list[Stage]:
    return [s for s in STAGES if not s.done(run)]


def command(run: Path, stage: str) -> list[str]:
    """Command line of one stage. Moves partial output of a failed earlier attempt aside."""
    python = sys.executable
    if stage in ("prepare", "fit"):
        return [python, "-m", "ulmvis.app.pipeline", stage, str(run)]
    if stage in ("full_space", "continuous", "tubular"):
        script = checkout_root()/"reconstruction"/f"rebuild_{stage}.py"
        result = [python, str(script), "--root", str(run)]
        if stage == "continuous" and (run/"outputs/no_scale_no_cap").exists():
            result.append("--resume-incomplete")
        return result
    return [python, "-m", "ulmvis", stage, "--root", str(run), "--config", CONFIG_NAME]


def set_aside_partial(run: Path, stage: str) -> list[Path]:
    """Before (re)running ``stage``, move outputs it would refuse to overwrite into failed/."""
    moved = []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for relative in _OUTPUTS.get(stage, ()):
        source = run/relative
        if source.exists():
            target = run/"failed"/f"{stamp}_{source.name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
            moved.append(target)
    return moved


def environment(run: Path) -> dict:
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
               MPLCONFIGDIR=str(run/"cache/ulmvis/matplotlib"), PYVISTA_USERDATA_PATH=str(run/"cache/ulmvis/pyvista"))
    return env


# --- run folders ---------------------------------------------------------------------
@dataclass
class TrackChoice:
    path: Path
    name: str = field(init=False)

    def __post_init__(self):
        self.path = Path(self.path).resolve()
        self.name = self.path.stem.lower()+".mat"


def check_selection(files: list[Path], bubble_source: Path) -> list[TrackChoice]:
    choices = [TrackChoice(p) for p in files]
    if not MIN_FILES <= len(choices) <= MAX_FILES:
        raise ValueError(f"Select {MIN_FILES}-{MAX_FILES} track files (reconstruction seeds need at least {MIN_FILES})")
    for c in choices:
        if c.path.suffix.lower() != ".mat" or not c.path.is_file():
            raise ValueError(f"Not a .mat file: {c.path}")
    names = [c.name for c in choices]
    if len(set(names)) != len(names):
        raise ValueError("Two selected files have the same name; rename one")
    if Path(bubble_source).resolve() not in [c.path for c in choices]:
        raise ValueError("The bubble animation file must be one of the selected files")
    if Path(bubble_source).stat().st_size > MAX_BUBBLE_SOURCE_BYTES:
        raise ValueError("The bubble animation file is larger than 256 MiB; choose a smaller one")
    return choices


def create_run(workspace: Path, name: str, files: list[Path], bubble_source: Path) -> Path:
    """Create the run folder and its config; the file links themselves are the 'prepare' stage."""
    from .config import preset, validate
    if not _NAME.match(name):
        raise ValueError("Run name: letters, digits, '-', '_' or '.', up to 64 characters")
    choices = check_selection(files, bubble_source)
    run = Path(workspace)/"runs"/name
    if run.exists():
        raise FileExistsError(f"A run called {name!r} already exists")
    config = preset("stable")
    config["name"] = f"run {name}"
    config["data"]["sources"] = ["tracks"]
    config["data"]["source_file"] = "tracks/"+TrackChoice(bubble_source).name
    # The viewer shows Jerry's fitted flow and the recorded detections; the ULMvis track animation
    # only drives its clock and timeline, so keep it small.
    config["flow"]["particle_budget"] = 1000
    config["flow"]["static_point_budget"] = 1000
    validate(config)
    run.mkdir(parents=True)
    (run/CONFIG_NAME).write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    write_run(run, {"schema": RUN_SCHEMA, "name": name, "created": now(),
                    "tracks": [{"name": c.name, "source": str(c.path), "bytes": c.path.stat().st_size} for c in choices],
                    "bubble_source": TrackChoice(bubble_source).name, "stages": {}})
    return run


def read_run(run: Path) -> dict:
    value = json.loads((Path(run)/"run.json").read_text(encoding="utf-8"))
    if value.get("schema") != RUN_SCHEMA:
        raise ValueError(f"{run} is not a launcher run")
    return value


def write_run(run: Path, value: dict) -> None:
    temp = Path(run)/"run.json.tmp"
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(Path(run)/"run.json")


def record(run: Path, stage: str, **values) -> None:
    value = read_run(run)
    value["stages"].setdefault(stage, {}).update(values)
    write_run(run, value)


@dataclass(frozen=True)
class RunSummary:
    path: Path
    name: str
    created: str
    files: int
    bubble_source: str
    complete: bool
    next_stage: str | None
    last_error: str | None


def list_runs(workspace: Path) -> list[RunSummary]:
    result = []
    for run in sorted((Path(workspace)/"runs").glob("*/run.json")):
        try:
            value = read_run(run.parent)
        except (OSError, ValueError):
            continue
        todo = pending(run.parent)
        errors = [s.get("error") for s in value["stages"].values() if s.get("status") == "failed"]
        result.append(RunSummary(run.parent, value["name"], value["created"], len(value["tracks"]), value["bubble_source"],
                                 not todo, todo[0].key if todo else None, errors[-1] if errors else None))
    return sorted(result, key=lambda r: r.created, reverse=True)


def prepare_tracks(run: Path, report: Callable[[dict], None] = lambda e: print(json.dumps(e), flush=True)) -> None:
    """Hard-link selected files into run/tracks (copy if another drive); never modify sources."""
    value = read_run(run)
    folder = Path(run)/"tracks"
    folder.mkdir(exist_ok=True)
    total = len(value["tracks"])
    for i, track in enumerate(value["tracks"]):
        source, target = Path(track["source"]), folder/track["name"]
        if source.stat().st_size != track["bytes"]:
            raise ValueError(f"{source} changed size since it was selected")
        if not target.exists():
            temp = target.with_suffix(".partial")
            if temp.exists():
                temp.unlink()
            try:
                os.link(source, temp)
            except OSError:
                shutil.copyfile(source, temp)
            temp.replace(target)
        elif target.stat().st_size != track["bytes"]:
            raise ValueError(f"{target} differs from the selected file")
        report({"event": "copy", "completed": i+1, "total": total, "file": track["name"]})
    extra = sorted(p.name for p in folder.glob("*.mat") if p.name not in {t["name"] for t in value["tracks"]})
    if extra:
        raise ValueError(f"Unexpected files in {folder}: {extra}")
    (folder/".complete").write_text(now(), encoding="utf-8")


def fit_flow(run: Path) -> None:
    """Jerry's R1 fit on this run's tracks and Rongxi's centrelines (ulmvis.fittedflow.fit)."""
    from ulmvis.fittedflow.fit import fit_run
    run = Path(run)
    tracks = sorted((run/"tracks").glob("*.mat"))
    fit_run(tracks, run/CENTRELINES, run/FITTED_FLOW, report=lambda m: print(m, flush=True))


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[0] not in ("prepare", "fit"):
        print("usage: python -m ulmvis.app.pipeline prepare|fit <run folder>", file=sys.stderr)
        return 2
    (prepare_tracks if args[0] == "prepare" else fit_flow)(Path(args[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
