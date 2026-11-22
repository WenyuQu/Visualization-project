"""Regression check asked for in Jerry's handoff README: rerun the R1 fit from the raw MAT files.

Runs (1) Jerry's unchanged prepare_flow.fit_model() in his required layout and (2) the app's
adapter (ulmvis.fittedflow.fit), on the same 15 track files and centrelines, and compares both
with the shared fit_input.npz (arrays and NaN masks).

    python fitting/check_jerry_fit.py --tracks D:\\path\\to\\tracks
        [--centrelines runs\\<run>\\outputs\\no_scale_no_cap\\assets\\regularized_centerlines.npz]
        [--reference assets\\fittedflow\\fit_input.npz]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO/"src"))
from ulmvis.fittedflow import fit as app_fit  # noqa: E402


def _place(source: Path, target: Path):
    try:
        os.link(source, target)  # no copy of ~1.6 GB when on the same drive
    except OSError:
        shutil.copy2(source, target)


def run_jerry(root: Path, tracks: list[Path], centrelines: Path) -> dict:
    for part in ("scripts/prepare_flow.py", "source/flow/fit_pipeline.py", "source/flow/settings.json"):
        (root/part).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(app_fit.SOURCE/part, root/part)
    assets = root/"work/outputs/no_scale_no_cap/assets"
    assets.mkdir(parents=True)
    shutil.copy2(centrelines, assets/"regularized_centerlines.npz")
    (root/"work/tracks").mkdir(parents=True)
    for path in tracks:
        _place(path, root/"work/tracks"/path.name)
    (root/"data").mkdir()
    (root/"reports").mkdir()
    # UTF-8 mode: his fit_pipeline writes a Chinese JSON note with the locale encoding, which
    # fails on non-Chinese Windows settings. His files are not changed.
    code = ("import importlib.util; "
            f"spec = importlib.util.spec_from_file_location('jerry_prepare_flow', {str(root/'scripts/prepare_flow.py')!r}); "
            "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); module.fit_model()")
    subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=root, check=True)
    with np.load(root/"data/fit_input.npz") as f:
        return {k: f[k] for k in f.files}


def compare(name: str, got: dict, want: dict) -> bool:
    ok = True
    for key in ("fitted_peak", "reference_radius_mm"):
        a, b = np.asarray(got[key], float), np.asarray(want[key], float)
        same_mask = a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b))
        exact = same_mask and np.array_equal(a, b, equal_nan=True)
        diff = float(np.nanmax(np.abs(a-b))) if same_mask and np.isfinite(a).any() else float("nan")
        print(f"  {name:22s} {key:20s} NaN mask {'same' if same_mask else 'DIFFERENT'}; "
              f"{'identical' if exact else f'max difference {diff:.3g}'}; fitted {int(np.isfinite(a).sum()):,}")
        ok &= exact
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tracks", type=Path, required=True, help="folder with tracks_001.mat ... tracks_015.mat")
    parser.add_argument("--centrelines", type=Path,
                        default=REPO/"runs/run_20261118_1936/outputs/no_scale_no_cap/assets/regularized_centerlines.npz")
    parser.add_argument("--reference", type=Path, default=REPO/"assets/fittedflow/fit_input.npz")
    args = parser.parse_args()
    tracks = [args.tracks/name for name in app_fit.REFERENCE_NAMES]
    missing = [p.name for p in tracks if not p.is_file()]
    if missing:
        parser.error("missing "+", ".join(missing))
    with np.load(args.reference) as f:
        reference = {k: f[k] for k in f.files}
    with tempfile.TemporaryDirectory(dir=REPO) as tmp:
        tmp = Path(tmp)
        started = time.perf_counter()
        print("1/2 Jerry's unchanged prepare_flow.fit_model() …", flush=True)
        his = run_jerry(tmp/"jerry", tracks, args.centrelines)
        print(f"    done in {time.perf_counter()-started:.0f} s", flush=True)
        started = time.perf_counter()
        print("2/2 App adapter ulmvis.fittedflow.fit …", flush=True)
        app_fit.fit_run(tracks, args.centrelines, tmp/"app", report=lambda m: print("   ", m, flush=True))
        with np.load(tmp/"app/fit_input.npz") as f:
            ours = {k: f[k] for k in f.files}
        print(f"    done in {time.perf_counter()-started:.0f} s", flush=True)
    print("Comparison with", args.reference)
    a = compare("Jerry's scripts", his, reference)
    b = compare("App adapter", ours, reference)
    c = compare("App vs Jerry's scripts", ours, his)
    print("RESULT:", "PASS" if a and b and c else "DIFFERENT (send this output to Claude/Jerry)")
    return 0 if a and b and c else 1


if __name__ == "__main__":
    raise SystemExit(main())
