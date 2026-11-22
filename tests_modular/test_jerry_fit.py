"""The app's flow fit gives exactly what Jerry's unchanged scripts give on the same tracks."""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

scipy_io = pytest.importorskip("scipy.io")

from ulmvis.fittedflow import fit as app_fit


def _geometry(path: Path):
    """Six straight vessels of different radii, sampled every 8 µm like Rongxi's centrelines."""
    xyz, radius, offsets = [], [], [0]
    for e in range(6):
        s = np.arange(0, 1.2, .008)
        line = np.column_stack([s, np.full_like(s, e*.6), np.full_like(s, .1*e)])
        xyz.append(line)
        radius.append(.03+.004*e+.002*np.sin(s*5))
        offsets.append(offsets[-1]+len(s))
    np.savez(path, xyz_mm=np.vstack(xyz).astype(np.float32), radius_mm=np.concatenate(radius).astype(np.float32),
             offsets=np.array(offsets))


def _tracks(folder: Path, names, seed=0):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for n, name in enumerate(names):
        cells = np.empty((40, 1), dtype=object)
        for k in range(40):
            e = k % 6
            speed = (8+3*e)*(1 if e % 2 else -1)/1000  # mm per ms
            t = np.cumsum(rng.uniform(.8, 1.2, 60))+100*n   # ms, ~1 ms steps
            x = .2+(t-t[0])*abs(speed) if speed > 0 else 1.0-(t-t[0])*abs(speed)
            off = rng.normal(0, .008, (len(t), 2))
            y, z = e*.6+off[:, 0], .1*e+off[:, 1]
            cells[k, 0] = np.column_stack([z, x, y, t])  # [z_mm, x_mm, y_mm, time_ms]
        if n == 3:
            cells[0, 0] = np.zeros((2, 4))  # too short: skipped by both
        scipy_io.savemat(folder/name, {"tracks": cells})


def _run_jerry(tmp: Path, tracks: Path, centrelines: Path) -> dict:
    """His prepare_flow.fit_model() in his required layout, files unchanged."""
    root = tmp/"jerry"
    for part in ("scripts/prepare_flow.py", "source/flow/fit_pipeline.py", "source/flow/settings.json"):
        (root/part).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(app_fit.SOURCE/part, root/part)
    (root/"work/outputs/no_scale_no_cap/assets").mkdir(parents=True)
    shutil.copy2(centrelines, root/"work/outputs/no_scale_no_cap/assets/regularized_centerlines.npz")
    shutil.copytree(tracks, root/"work/tracks")
    (root/"data").mkdir()
    (root/"reports").mkdir()
    # His fit_pipeline writes a JSON note in Chinese with the locale's default encoding, which
    # fails under cp1252 (English Windows). UTF-8 mode makes it locale-independent; his files
    # stay unchanged. Run in a fresh interpreter so his sys.path / env edits stay contained.
    code = ("import importlib.util, warnings; warnings.simplefilter('ignore'); "
            f"spec = importlib.util.spec_from_file_location('jerry_prepare_flow', {str(root/'scripts/prepare_flow.py')!r}); "
            "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); module.fit_model()")
    done = subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=root, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stderr[-3000:]
    with np.load(root/"data/fit_input.npz") as f:
        return {k: f[k] for k in f.files}


def test_app_fit_matches_jerrys_scripts_on_his_15_file_layout(tmp_path):
    import hashlib
    for part, digest in json.loads((app_fit.SOURCE/"SHA256.json").read_text()).items():
        # Byte-exact: .gitattributes stops git changing line endings in his folder
        # (his prepare_flow.py mixes LF and one CRLF line, and his checksum is of that).
        data = (app_fit.SOURCE/part).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, f"{part} differs from Jerry's file"
    centrelines = tmp_path/"regularized_centerlines.npz"
    _geometry(centrelines)
    tracks = tmp_path/"tracks"
    _tracks(tracks, app_fit.REFERENCE_NAMES)
    his = _run_jerry(tmp_path, tracks, centrelines)
    summary = app_fit.fit_run(sorted(tracks.glob("*.mat")), centrelines, tmp_path/"app", report=lambda m: None)
    with np.load(tmp_path/"app/fit_input.npz") as f:
        ours = {k: f[k] for k in f.files}
    assert np.isfinite(his["fitted_peak"]).sum() == 6  # every synthetic vessel was fitted
    np.testing.assert_array_equal(ours["fitted_peak"], his["fitted_peak"])  # bit-identical, NaN mask included
    np.testing.assert_array_equal(ours["reference_radius_mm"], his["reference_radius_mm"])
    assert summary["training_files"] == app_fit.REFERENCE_NAMES[:10]
    assert summary["held_out_files"] == app_fit.REFERENCE_NAMES[10:]
    signs = np.sign(ours["fitted_peak"])
    assert signs.tolist() == [-1, 1, -1, 1, -1, 1]  # direction follows the tracks


def test_app_fit_runs_on_any_file_set(tmp_path):
    centrelines = tmp_path/"c.npz"
    _geometry(centrelines)
    tracks = tmp_path/"tracks"
    _tracks(tracks, ["a.mat", "b.mat", "c.mat", "d.mat"], seed=3)
    summary = app_fit.fit_run(sorted(tracks.glob("*.mat")), centrelines, tmp_path/"out", report=lambda m: None)
    assert summary["held_out_files"] == [] and len(summary["training_files"]) == 4
    with np.load(tmp_path/"out/fit_input.npz") as f:
        peaks = f["fitted_peak"]
    assert np.isfinite(peaks).sum() == 6
    with np.load(tmp_path/"out/geometry.npz") as a, np.load(centrelines) as b:
        assert all(np.array_equal(a[k], b[k]) for k in b.files)


def test_app_fit_without_usable_tracks_gives_all_nan(tmp_path):
    centrelines = tmp_path/"c.npz"
    _geometry(centrelines)
    folder = tmp_path/"tracks"
    folder.mkdir()
    cells = np.empty((1, 1), dtype=object)
    cells[0, 0] = np.zeros((2, 4))
    scipy_io.savemat(folder/"x.mat", {"tracks": cells})
    summary = app_fit.fit_run([folder/"x.mat"], centrelines, tmp_path/"out", report=lambda m: None)
    assert summary["fitted_segments"] == 0
