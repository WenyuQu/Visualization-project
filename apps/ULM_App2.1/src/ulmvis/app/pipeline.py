"""Headless run plan behind the launcher: selected tracks → reconstruction → measured bubbles.

No Qt here. Every stage is a separate Python process whose stdout lines are turned into
progress by ``Stage.parse``. A run lives in its own folder, which is also the workspace
the existing tools expect::

    <workspace>/runs/<name>/
        run.json                 selection and stage history
        ulmvis_config.json       stable preset (the viewer's export folder)
        tracks/*.mat             links (or copies) of the selected files
        outputs/jerman/          Wenyu's Jerman reconstruction (vessel_surface.vtp, run.json, ...)
        outputs/custom/          selected local plug-in (vessel_surface.vtp and run.json)
        outputs/measured/        the rat-brain viewer's playback cache for this selection (bubbles.json names it)
        failed/                  partial outputs moved aside before a retry (never deleted)

Wenyu's reconstruction and the bubble reader run in his own Python 3.14 environment
(``reconstruction/jerman_vesselvio/.venv314``, set up as his README says): his code needs
numba, igraph, h5py and PyQt5, which the app's environment does not have.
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

from . import reconstruction_plugins as plugins
from .validation import file_size, positive, validate_manifest

RUN_SCHEMA = "ulmvis-run-1.0"
MIN_FILES, MAX_FILES = 1, 168  # Wenyu's method has no minimum; the rat-brain set has 168 files
NO_LIMIT = 2**62
CONFIG_NAME = "ulmvis_config.json"
JERMAN = "outputs/jerman"  # Wenyu's output folder (his reconstruct.py --out; must be new)
CUSTOM = "outputs/custom"
VESSEL_MESH = JERMAN+"/vessel_surface.vtp"
MEASURED = "outputs/measured"  # bubbles.json + selections/<key>/ (the rat-brain viewer's playback cache)
# SL_link files store native positions and frame numbers; Wenyu's --sl-unit-um / --sl-frame-ms.
SL_DEFAULTS = {"sl_unit_um": 9., "sl_frame_ms": 2.5}  # rat_brain_250225 (9 µm was conditional for it)
# Kept for the code that is no longer a stage (Rongxi's tubes, Jerry's fit):
CENTRELINES = "outputs/no_scale_no_cap/assets/regularized_centerlines.npz"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def checkout_root() -> Path:
    """Repository root of an editable install (where ``reconstruction/`` lives)."""
    for parent in Path(__file__).resolve().parents:
        if (parent/"pyproject.toml").is_file() and (parent/"reconstruction"/"jerman_vesselvio"/"reconstruct.py").is_file():
            return parent
    raise FileNotFoundError("Wenyu's reconstruction not found: install the project from a checkout (pip install -e .)")


def jerman_dir() -> Path:
    return checkout_root()/"reconstruction"/"jerman_vesselvio"


def jerman_python() -> Path:
    """Python of Wenyu's own environment, created once as in his README."""
    folder = jerman_dir()
    python = folder/".venv314"/("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not python.is_file():
        raise FileNotFoundError(
            f"Wenyu's Python 3.14 environment is missing ({python}). Set it up once, in PowerShell:\n"
            f"cd \"{folder}\"\npy -3.14 -m venv .venv314\n"
            ".\\.venv314\\Scripts\\python.exe -m pip install -r requirements.txt")
    return python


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
FITTED_FLOW = "outputs/fittedflow"  # Jerry's fit (no longer a stage; code kept)
# The reconstruction reports completed files and filter scales as they finish.
_JERMAN_GRID = re.compile(r"20 um grid")
_JERMAN_FILE = re.compile(r"Acquisition (\d+)/(\d+): (\d+) tracks")
_JERMAN_SCALE = re.compile(r"^sigma (\d+) voxels complete")
_JERMAN_DONE = re.compile(r"Reconstruction saved to")
# The rat-brain viewer's selection.prepare_selection reports these lines.
_CHECK_FILE = re.compile(r"Checking (\d+)/(\d+): (.+)")
_READ_FILE = re.compile(r"Reading (\d+)/(\d+): (.+)")


class ProgressParser:
    """Turns stdout lines of one stage run into progress (unknown lines give an empty Progress)."""

    def __init__(self, stage: str, *, files: int = 1):
        self.stage = stage
        self.files = max(files, 1)
        self.scans = 0
        self.fraction = 0.

    def feed(self, line: str) -> Progress:
        try:
            result = self._parse(line)
        except (KeyError, ValueError, TypeError, OverflowError, RecursionError):
            # Worker logs may contain unrelated or incomplete structured messages.
            return Progress()
        if result.fraction is not None:
            # Progress never goes backwards on screen, even if a script logs out of order.
            result.fraction = self.fraction = max(self.fraction, min(result.fraction, 1.))
        return result

    def _parse(self, line: str) -> Progress:
        stage, event = self.stage, _json(line)
        if stage == "prepare" and event and event["event"] == "copy":
            return Progress(_ratio(event, 0, 1), f"Linking track files {event['completed']}/{event['total']}")
        if stage == "reconstruct":
            if event and event["event"] == "plugin_progress":
                fraction = event.get("fraction")
                if isinstance(fraction, (int, float)) and 0 <= fraction <= 1:
                    return Progress(.60 + .39 * fraction, str(event.get("message", "")))
                return Progress()
            if event and event["event"] == "decoding":
                done, total = event["completed"], event["total"]
                action = "Reused tracks" if event.get("reader") == "cache" else "Read tracks"
                if done:
                    message = f"{action} · {done}/{total} files ready · {event['file']}"
                else:
                    workers = event["workers"]
                    label = "reader" if workers == 1 else "readers"
                    message = f"Preparing vessels and bubbles · 0/{total} files · {workers} {label}"
                return Progress(_ratio(event, 0., .60), message)
            if line.startswith("Reused verified vessel"):
                return Progress(.98, line)
            if _JERMAN_GRID.search(line):
                return Progress(.60, "Voting tracks into the 20 µm grid")
            match = _JERMAN_FILE.search(line)
            if match:
                done, total, tracks = map(int, match.groups())
                message = (f"Voted file {done}/{total} ({tracks:,} tracks)" if done < total else
                           "Jerman filter · starting scale 1 of 4")
                return Progress(.60+.07*done/total, message)
            match = _JERMAN_SCALE.search(line)
            if match:
                scale = int(match.group(1))
                return Progress(.67+.04*scale, f"Jerman filter · {scale} of 4 scales complete")
            if line.startswith("Segmenting vessels"):
                return Progress(.84, line)
            if line.startswith("Building surface and vascular graph"):
                return Progress(.87, line)
            if _JERMAN_DONE.search(line):
                return Progress(1., "Reconstruction saved")
            return Progress()
        if stage == "bubbles":
            for pattern, low, high, verb in ((_CHECK_FILE, 0., .15, "Checking"), (_READ_FILE, .15, .7, "Reading")):
                match = pattern.search(line)
                if match:
                    done, total = int(match.group(1)), int(match.group(2))
                    return Progress(low+(high-low)*done/total, f"{verb} file {done}/{total}: {match.group(3)}")
            if line.startswith("Measured input readers"):
                return Progress(.15, line)
            if line.startswith("Reused verified playback"):
                return Progress(.85, line)
            if line.startswith("Calculating density"):
                return Progress(.75, "Density, reference view and playback cache")
            if line.startswith("Scoring track visibility"):
                return Progress(.9, "Scoring track visibility")
            if line.startswith("Measured bubbles saved"):
                return Progress(1., "Measured bubbles saved")
            return Progress()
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
        marker = run/self.marker
        if self.key == "bubbles" and marker.is_file():
            # Check the receipt, never hash the full point cloud during a list refresh.
            try:
                report = json.loads(marker.read_text(encoding="utf-8"))
                if not isinstance(report, dict):
                    return False
                if report.get("schema") == "ulmvis-plane-1":
                    files = report.get("files")
                    return (isinstance(files, list) and bool(files) and all(
                        isinstance(row, dict) and isinstance(row.get("cache"), str)
                        and Path(row["cache"]).name == row["cache"]
                        and (marker.parent / row["cache"]).is_file() for row in files))
                return (_cache_folder(run, report) / "scene.json").is_file()
            except (OSError, ValueError, RecursionError):
                return False
        if self.marker == CUSTOM + "/run.json":
            if not marker.is_file() or not (marker.parent/"vessel_surface.vtp").is_file():
                return False
            try:
                report = json.loads(marker.read_text(encoding="utf-8"))
                return isinstance(report, dict) and report.get("reconstruction_plugin") == read_run(run)["reconstruction_plugin"]
            except (OSError, ValueError, KeyError):
                return False
        return marker.is_file()


STAGES = (
    Stage("prepare", "Prepare selected track files", 2, "tracks/.complete"),
    Stage("reconstruct", "Reconstruction", 91, JERMAN+"/run.json"),
    Stage("bubbles", "Measured bubbles", 7, MEASURED+"/bubbles.json"),
)
BY_KEY = {stage.key: stage for stage in STAGES}
_OUTPUTS = {"reconstruct": (JERMAN,), "bubbles": (MEASURED,)}


def has_vessels(run: Path) -> bool:
    """False for a *Render only* run: no reconstruction, the viewer shows the bubbles alone."""
    return read_run(run).get("vessels", True) is not False


def vessel_mesh(run: Path) -> Path | None:
    value = read_run(run)
    if not value.get("vessels", True):
        return None
    return run/CUSTOM/"vessel_surface.vtp" if "reconstruction_plugin" in value else run/VESSEL_MESH


def stages(run: Path) -> tuple[Stage, ...]:
    value = read_run(run)
    if value.get("planar"):
        return (BY_KEY["prepare"], Stage("bubbles", "2D tracks",
                                         BY_KEY["bubbles"].weight, BY_KEY["bubbles"].marker))
    if spec := value.get("reconstruction_plugin"):
        method = Stage("reconstruct", f"Reconstruction · {spec['id']}",
                       BY_KEY["reconstruct"].weight, CUSTOM + "/run.json")
        return BY_KEY["prepare"], method, BY_KEY["bubbles"]
    return STAGES if value.get("vessels", True) else tuple(s for s in STAGES if s.key != "reconstruct")


def overall(run: Path, current: str | None = None, fraction: float | None = None) -> float:
    active = stages(run)
    total = sum(s.weight for s in active)
    value = 0.
    for stage in active:
        if stage.done(run):
            value += stage.weight
        elif stage.key == current and fraction is not None:
            value += stage.weight * fraction
    return value/total


def pending(run: Path) -> list[Stage]:
    return [s for s in stages(run) if not s.done(run)]


def previous_caches(run: Path) -> list[Path]:
    """Share verified inputs across methods, including playback from render-only runs."""
    earlier = set(run.parent.glob("*/cache/decoded_tracks"))
    earlier.update(p.parent/"decoded_tracks" for p in run.parent.glob("*/cache/playback_blocks"))
    return sorted(earlier - {run/"cache/decoded_tracks"})


def playback_root(run: Path) -> Path:
    """Allow for the selection hash, staging subfolder and derived filenames on Windows."""
    path = Path(run).resolve()
    if os.name != "nt" or len(str(path)) + 140 < 248:
        return path
    prefix = "\\\\?\\"
    raw = str(path)
    if raw.startswith(prefix):
        return path
    if raw.startswith("\\\\"):
        return Path(prefix + "UNC\\" + raw[2:])
    return Path(prefix + raw)


def command(run: Path, stage: str) -> list[str]:
    """Resolve the command line before moving any partial outputs aside."""
    run = Path(run)
    if stage == "prepare":
        return [sys.executable, "-m", "ulmvis.app.pipeline", stage, str(run)]
    value = read_run(run)
    if value.get("planar"):
        if stage != "bubbles":
            raise ValueError("Planar tracks cannot be used for 3D surface reconstruction.")
        return [sys.executable, "-m", "ulmvis.app.planar", str(run)]
    if stage == "reconstruct":
        if not value.get("vessels", True):
            raise ValueError("Render only does not include reconstruction.")
        if spec := value.get("reconstruction_plugin"):
            plugins.verified_source(spec)
            worker = Path(__file__).resolve().with_name("reconstruct_custom.py")
            return [str(jerman_python()), "-I", "-B", "-X", "utf8", "-u", str(worker), str(run.resolve())]
        scale = sl_scale(run)
        # Wenyu's command from his README, on this run's track folder.
        # The wrapper stops flat (2D) files after reading, before any surface is built.
        checked = Path(__file__).resolve().with_name("reconstruct_checked.py")
        result = [str(jerman_python()), str(checked), str(jerman_dir()/"reconstruct.py"), str(run/"tracks"), "--out", str(run/JERMAN)]
        cache = run/"cache"/"decoded_tracks"
        result += ["--track-cache", str(cache), "--playback-cache", str(run/"cache/playback_blocks")]
        for previous in previous_caches(run):
            result += ["--reuse-cache", str(previous)]
        for previous in sorted(run.parent.glob("*/outputs/jerman/run.json"), reverse=True):
            if previous.parent != run/JERMAN:
                result += ["--reuse-output", str(previous.parent)]
        for key, flag in (("sl_unit_um", "--sl-unit-um"), ("sl_frame_ms", "--sl-frame-ms")):
            if key in scale:
                result += [flag, str(scale[key])]
        return result
    if stage == "bubbles":
        script = Path(__file__).resolve().parents[1]/"measured"/"prepare_bubbles.py"
        return [str(jerman_python()), "-I", "-X", "utf8", str(script), str(playback_root(run)), "--repo", str(checkout_root())]
    raise ValueError(f"Unknown stage {stage!r}")


def bubble_cache(run: Path) -> Path:
    """The rat-brain viewer's playback cache written by the *Measured bubbles* stage."""
    try:
        report = json.loads((Path(run)/MEASURED/"bubbles.json").read_text(encoding="utf-8"))
    except (ValueError, OSError, RecursionError) as exc:
        raise ValueError(f"{run.name}: cannot read bubbles.json. Restore the cache or start a new Render only run.") from exc
    return _cache_folder(run, report)


def _cache_folder(run, report):
    root = (playback_root(run)/MEASURED).resolve()
    entry = report.get("cache") if isinstance(report, dict) else None
    if isinstance(entry, str) and entry:
        cache = (root/entry).resolve()
        if cache != root and cache.is_relative_to(root) and cache.is_dir():
            return cache
    raise ValueError(f"{run.name}: missing or invalid playback cache. Restore it or use Render only in a new run.")


def sl_scale(run: Path) -> dict:
    """SL_link fallback values saved with this run; older runs may lack either field."""
    value = read_run(run)
    return {key: float(value[key]) for key in SL_DEFAULTS if value.get(key) is not None}


def set_aside_partial(run: Path, stage: str) -> list[Path]:
    """Before (re)running ``stage``, move outputs it would refuse to overwrite into failed/."""
    moved = []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    outputs = _OUTPUTS.get(stage, ())
    if stage == "reconstruct" and "reconstruction_plugin" in read_run(run):
        outputs = (CUSTOM,)
    for relative in outputs:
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


def check_selection(files: list[Path]) -> list[TrackChoice]:
    choices = [TrackChoice(p) for p in files]
    if not MIN_FILES <= len(choices) <= MAX_FILES:
        raise ValueError(f"Select {MIN_FILES}-{MAX_FILES} track files")
    seen = set()
    for choice in choices:
        file_size(choice.path)
        if choice.name.casefold() in seen:
            raise ValueError(f"Two selected files have the same name ({choice.name}). Rename one or deselect it.")
        seen.add(choice.name.casefold())
    return choices


def create_run(workspace: Path, name: str, files: list[Path], *, sl_unit_um: float = SL_DEFAULTS["sl_unit_um"],
               sl_frame_ms: float = SL_DEFAULTS["sl_frame_ms"], vessels: bool = True,
               planar: dict | None = None, plugin: str | None = None) -> Path:
    """Create the run folder and its config; the file links themselves are the 'prepare' stage."""
    from .config import preset, validate
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("Run name: letters, digits, '-', '_' or '.', up to 64 characters")
    if name.endswith(".") or re.match(r"^(CON|NUL|PRN|AUX|COM[1-9]|LPT[1-9])(?:\.|$)", name, re.I):
        raise ValueError("Choose a different run name. Windows reserves this name or its ending.")
    for label, value in (("SL_link unit", sl_unit_um), ("SL_link frame interval", sl_frame_ms)):
        if not positive(value):
            raise ValueError(f"{label} must be a positive number")
    if planar is not None:
        from .planar import UNITS
        if vessels:
            raise ValueError("Use Render only for a 2D acquisition.")
        if (not isinstance(planar, dict) or not positive(planar.get("fps"))
                or not isinstance(planar.get("unit"), str) or planar["unit"] not in UNITS):
            raise ValueError("Enter the 2D acquisition rate in Hz and check the coordinate unit.")
        planar = dict(fps=float(planar["fps"]), unit=planar["unit"])
    if plugin is not None and (not vessels or planar is not None):
        raise ValueError("Reconstruction plug-ins require a 3D Reconstruct and render run.")
    spec = plugins.identify(plugin) if plugin is not None else None
    choices = check_selection(files)
    run = Path(workspace)/"runs"/name
    if run.exists():
        raise FileExistsError(f"A run called {name!r} already exists")
    config = preset("stable")
    config["name"] = f"run {name}"
    config["data"]["sources"] = ["tracks"]
    config["data"]["source_file"] = "tracks/"+choices[0].name
    for key in ("max_mat_bytes", "max_tracks", "max_input_points"):  # no size limit
        config["data"][key] = NO_LIMIT
    validate(config)
    metadata = {
        "schema": RUN_SCHEMA, "name": name, "created": now(),
        "tracks": [{"name": c.name, "source": str(c.path), "bytes": c.path.stat().st_size} for c in choices],
        "vessels": bool(vessels), "stages": {},
    }
    if planar:
        metadata["planar"] = planar
    else:
        metadata.update(sl_unit_um=float(sl_unit_um), sl_frame_ms=float(sl_frame_ms))
    if spec:
        metadata["reconstruction_plugin"] = spec
    run.mkdir(parents=True)
    try:
        (run/CONFIG_NAME).write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        write_run(run, metadata)
    except OSError:
        # Only roll back files created here. Never touch existing runs or original inputs.
        from contextlib import suppress
        with suppress(OSError):
            (run/"run.json.tmp").unlink(missing_ok=True)
            (run/CONFIG_NAME).unlink(missing_ok=True)
            run.rmdir()
        raise
    return run


def read_run(run: Path) -> dict:
    run = Path(run)
    try:
        value = json.loads((run/"run.json").read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as error:
        raise ValueError(f"{run.name}/run.json is unreadable. Restore the run or create a new one.") from error
    validate_manifest(value, run, RUN_SCHEMA, MAX_FILES)
    if "reconstruction_plugin" in value:
        plugins.validate(value["reconstruction_plugin"])
        if value.get("planar") or not value.get("vessels", True):
            raise ValueError("A reconstruction plug-in requires a 3D vessel run.")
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
    complete: bool
    next_stage: str | None
    last_error: str | None
    next_title: str | None = None
    method: str = "Jerman"


def list_runs(workspace: Path, *, on_error=None) -> list[RunSummary]:
    result = []
    for run in sorted((Path(workspace)/"runs").glob("*/run.json")):
        try:
            value = read_run(run.parent)
            todo = pending(run.parent)
        except (OSError, ValueError) as error:
            if on_error is not None:
                on_error(run.parent.name, error)
            continue
        method = ("2D" if value.get("planar") else "Render only" if not value.get("vessels", True)
                  else value.get("reconstruction_plugin", {}).get("id", "Jerman"))
        errors = [s.get("error") for k, s in value["stages"].items() if k in BY_KEY and s.get("status") == "failed"]
        result.append(RunSummary(run.parent, value["name"], value["created"], len(value["tracks"]),
                                 not todo, todo[0].key if todo else None, errors[-1] if errors else None,
                                 todo[0].title if todo else None, method))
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
                try:
                    if shutil.disk_usage(folder).free < track["bytes"]:
                        raise OSError(28, "Not enough disk space to copy " + source.name + ". Choose another workspace.")
                    shutil.copyfile(source, temp)
                except OSError:
                    temp.unlink(missing_ok=True)
                    raise
            temp.replace(target)
        elif target.stat().st_size != track["bytes"]:
            raise ValueError(f"{target} differs from the selected file")
        report({"event": "copy", "completed": i+1, "total": total, "file": track["name"]})
    extra = sorted(p.name for p in folder.glob("*.mat") if p.name not in {t["name"] for t in value["tracks"]})
    if extra:
        raise ValueError(f"Unexpected files in {folder}: {extra}")
    (folder/".complete").write_text(now(), encoding="utf-8")


def fit_flow(run: Path) -> None:
    """Jerry's R1 fit on this run's tracks and Rongxi's centrelines (no longer a stage; kept)."""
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
