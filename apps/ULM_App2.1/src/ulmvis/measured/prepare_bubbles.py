"""Start-window stage *Measured bubbles*: the rat-brain viewer's own preparation of a MAT selection.

Runs in Wenyu's Python 3.14 environment (``reconstruction/jerman_vesselvio/.venv314``: h5py, scipy,
numba, OpenCV); it does not import ``ulmvis``. Calls from ``rendering/rat_brain_viewer/app``:

* ``selection.prepare_selection``: reads every file (``SL_linked`` centroids or ``tracks`` [z, x, y, t]),
  calibrates it, calculates track speeds, the brightness grid and the selection's own reference axis,
  and writes its playback cache (``scene.json``, points, index, track speeds);
* ``visibility.evidence``: its track-visibility table, so the viewer does not compute it on opening.

Each SL_linked file uses the same spacing and frame interval as vessel reconstruction. Each missing
field uses its corresponding start-window value. Physical tracks keep their timestamps. Writes ``outputs/measured/bubbles.json`` last (the
stage's completion marker), naming the cache folder.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys


def check_previous_reconstruction(run, files, space, interval):
    """A resumed older run can already contain vessels built with the former UI-only scale."""
    saved = run/"outputs/jerman/run.json"
    if not saved.is_file():
        return
    report = json.loads(saved.read_text(encoding="utf-8"))
    legacy = {row["file"] for row in report["input_files"] if "calibration" not in row}
    if not legacy:
        return
    from mat_input import describe
    prior = report["parameters"]
    for path in files:
        if path.name not in legacy:
            continue
        fmt = describe(path)
        if fmt.kind == "SL_linked":
            cal = fmt.resolve(space, interval)
            if (fmt.also_has_tracks or (cal.spacing != prior.get("sl_unit_um")).any()
                    or cal.dt != prior.get("sl_frame_ms") or cal.coord_base != 1
                    or cal.frame_base != 1 or cal.origin.any()):
                raise ValueError(f"{path.name}: the saved vessel reconstruction used a different calibration "
                                 "or track array. Start a new Reconstruct and render run to align the two outputs.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args(argv)
    run, repo = args.run.resolve(), args.repo.resolve()
    app = repo/"rendering/rat_brain_viewer/app"
    out = run/"outputs/measured"
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(out/"numba"))
    sys.path.insert(0, str(app))
    from renderer import Dataset
    from selection import prepare_selection
    from visibility import evidence
    value = json.loads((run/"run.json").read_text(encoding="utf-8"))
    files = [run/"tracks"/t["name"] for t in value["tracks"]]
    spec = json.loads((app/"dataset_spec.json").read_text(encoding="utf-8-sig"))
    space = value.get("sl_unit_um")
    interval = value.get("sl_frame_ms")
    if "reconstruction_plugin" in value:
        vessel_report = run/"outputs/custom/run.json"
    else:
        check_previous_reconstruction(run, files, space, interval)
        vessel_report = run/"outputs/jerman/run.json"
    (out/"bubbles.json").unlink(missing_ok=True)
    verified = {}
    if vessel_report.is_file():
        records = json.loads(vessel_report.read_text(encoding="utf-8"))["input_files"]
        verified = {row["file"]: row for row in records}
    previous = [p for p in run.parent.glob("*/outputs/measured/selections") if p != out/"selections"]
    blocks = run/"cache/playback_blocks"
    earlier_blocks = [p for p in run.parent.glob("*/cache/playback_blocks") if p != blocks]
    cache = prepare_selection(files, out/"selections", spec, space, interval,
                              block_cache=blocks, previous_blocks=earlier_blocks,
                              parallel=True, verified=verified, previous=previous,
                              report=lambda message: print(message, flush=True))
    print("Scoring track visibility…", flush=True)
    evidence(Dataset(cache))
    meta = json.loads((cache/"scene.json").read_text(encoding="utf-8"))
    kinds = [entry["kind"] for entry in meta["inputs"]]
    report = {"method": "rat-brain viewer (feature/rat-brain-interpolated-viewer): selection.prepare_selection",
              "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "cache": cache.relative_to(out).as_posix(), "kinds": kinds,
              "sl_values_passed": "SL_linked" in kinds and (space is not None or interval is not None), "inputs": meta["inputs"]}
    # A cancelled write must never look like a complete playback stage.
    marker = out / "bubbles.partial"
    marker.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    marker.replace(out / "bubbles.json")
    print(f"Measured bubbles saved: {meta['heads']:,} positions in {meta['tracks']:,} tracks", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
