"""Start-window stage *Measured bubbles*: the rat-brain viewer's own preparation of a MAT selection.

Runs in Wenyu's Python 3.14 environment (``reconstruction/jerman_vesselvio/.venv314``: h5py, scipy,
numba, OpenCV); it does not import ``ulmvis``. Calls, unchanged, from ``rendering/rat_brain_viewer/app``:

* ``selection.prepare_selection``: reads every file (``SL_linked`` centroids or ``tracks`` [z, x, y, t]),
  calibrates it, calculates track speeds, the brightness grid and the selection's own reference axis,
  and writes its playback cache (``scene.json``, points, index, track speeds);
* ``visibility.evidence``: its track-visibility table, so the viewer does not compute it on opening.

Calibration follows its selector: a file's own metadata wins (a verified rat_brain_250225 file has its
preset of 9 µm and 2.5 ms); the start window's SL_link values are passed only when the selection contains
SL_link files, and are used for files that have no calibration of their own. ``tracks`` files then use
their own times (or the median sample spacing). Writes ``outputs/measured/bubbles.json`` last (the
stage's completion marker), naming the cache folder.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--repo", type=Path, required=True)
    args = parser.parse_args(argv)
    run, repo = args.run.resolve(), args.repo.resolve()
    app = repo/"rendering/rat_brain_viewer/app"
    out = run/"outputs/measured"
    out.mkdir(parents=True, exist_ok=True)
    (out/"bubbles.json").unlink(missing_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(out/"numba"))
    sys.path.insert(0, str(app))
    from mat_input import describe  # rat-brain viewer, unchanged
    from renderer import Dataset
    from selection import prepare_selection
    from visibility import evidence
    value = json.loads((run/"run.json").read_text(encoding="utf-8"))
    files = [run/"tracks"/t["name"] for t in value["tracks"]]
    spec = json.loads((app/"dataset_spec.json").read_text(encoding="utf-8-sig"))
    kinds = [describe(p).kind for p in files]  # only the kind here: its own reading checks each file
    space = interval = None
    if "SL_linked" in kinds and value.get("sl_unit_um") is not None:
        space, interval = [float(value["sl_unit_um"])], float(value["sl_frame_ms"])
    cache = prepare_selection(files, out/"selections", spec, space, interval, False,
                              report=lambda message: print(message, flush=True))
    print("Scoring track visibility…", flush=True)
    evidence(Dataset(cache))
    meta = json.loads((cache/"scene.json").read_text(encoding="utf-8"))
    report = {"method": "rat-brain viewer (feature/rat-brain-interpolated-viewer): selection.prepare_selection",
              "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "cache": cache.relative_to(out).as_posix(), "kinds": kinds,
              "sl_values_passed": space is not None, "inputs": meta["inputs"]}
    (out/"bubbles.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Measured bubbles saved: {meta['heads']:,} positions in {meta['tracks']:,} tracks", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
