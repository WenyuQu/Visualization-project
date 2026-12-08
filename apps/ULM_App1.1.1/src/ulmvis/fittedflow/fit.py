"""Jerry's R1 flow fit for any reconstructed run: tracks + centrelines -> ``fit_input.npz``.

Adapter of his original scripts, kept unchanged in ``fitting/jerry_fit_r1/``:
``source/flow/fit_pipeline.py`` (``extract``) and ``scripts/prepare_flow.py`` (``fit_model``).
The window, matching, filtering, aggregation and fit lines below are his, in the same
order and with the same operations, so results are identical for the same inputs
(``tests_modular/test_jerry_fit.py`` runs both on the same tracks and compares the arrays).

What the adapter changes, as his README asks for app integration:
- input files are an explicit list (any names, any count); his extractor requires exactly
  ``tracks_001.mat`` ... ``tracks_015.mat``;
- the training/held-out split is explicit; for those 15 names it is his split (001-010
  train, 011-015 held out), for any other set every file is used for fitting;
- files or runs without usable windows are reported, not crashed on;
- outputs go to a run folder; his simulation and legacy comparison entry points are not used.
His settings (10 ms windows, rho < 0.85, >= 12 training tracks per segment) are read from
his ``settings.json``.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO/"fitting"/"jerry_fit_r1"
REFERENCE_NAMES = [f"tracks_{i:03d}.mat" for i in range(1, 16)]


def jerry_settings() -> dict:
    return json.loads((SOURCE/"source"/"flow"/"settings.json").read_text(encoding="utf-8"))


def split_for(names: Sequence[str], settings: dict) -> tuple[list[int], list[int]]:
    """File ids (1-based, in the given order) used for fitting and held out."""
    if list(names) == REFERENCE_NAMES:
        return list(settings["training_files"]), list(settings["test_files"])
    return list(range(1, len(names)+1)), []


def _read_tracks(path: Path):
    from scipy.io import loadmat
    try:
        return loadmat(path, variable_names=["tracks"])["tracks"].ravel(order="F")
    except NotImplementedError as error:  # MATLAB v7.3 (HDF5)
        raise ValueError(f"{Path(path).name}: MATLAB v7.3 files are not supported by Jerry's reader") from error


def extract(track_files: Sequence[Path], geometry: Path, settings: dict,
            report: Callable[[str], None] = print) -> tuple[np.ndarray, np.ndarray, dict]:
    """His ``extract``: one observation per file/track/segment. Returns rows, R_ref, inventory."""
    from scipy.spatial import cKDTree
    with np.load(geometry) as f:
        xyz = f['xyz_mm'].astype(float); radius = f['radius_mm'].astype(float); offsets = f['offsets']
    branch = np.repeat(np.arange(len(offsets)-1), np.diff(offsets)); tree = cKDTree(xyz)
    ref = np.array([np.median(radius[a:b]) for a, b in zip(offsets[:-1], offsets[1:])])
    rows = []; inventory = []; total_windows = 0; accepted = 0
    for file_id, path in enumerate(track_files, start=1):
        cells = _read_tracks(path)
        mids = []; vel = []; tids = []; times = []
        for tid, raw in enumerate(cells):
            if raw.ndim != 2 or raw.shape[1] != 4 or len(raw) < 3 or not np.isfinite(raw).all(): continue
            t = raw[:, 3].astype(float)/1000; x = raw[:, [1, 2, 0]].astype(float)
            dt = np.diff(t); ds = np.linalg.norm(np.diff(x, axis=0), axis=1)
            cuts = np.r_[0, np.flatnonzero((dt <= 0) | (dt > .01) | (ds > .15))+1, len(t)]
            for lo, hi in zip(cuts[:-1], cuts[1:]):
                if hi-lo < 3 or t[hi-1]-t[lo] < settings['window_seconds']: continue
                bounds = np.arange(t[lo], t[hi-1]+1e-10, settings['window_seconds'])
                idx = np.unique(np.searchsorted(t[lo:hi], bounds)+lo)
                idx = idx[idx < hi]
                if len(idx) < 2: continue
                left, right = idx[:-1], idx[1:]; span = t[right]-t[left]
                good = span >= settings['window_seconds']*.8
                left, right, span = left[good], right[good], span[good]
                if not len(left): continue
                mids.append((x[left]+x[right])/2); vel.append((x[right]-x[left])/span[:, None])
                tids.append(np.full(len(left), tid+1)); times.append((t[left]+t[right])/2)
        if not mids:  # adapter: a file with no usable windows
            inventory.append(dict(file=Path(path).name, file_id=file_id, tracks=len(cells), windows=0, accepted_windows=0))
            report(f"Fitted flow {file_id}/{len(track_files)}: {Path(path).name}, no usable windows")
            continue
        mid = np.concatenate(mids); velocity = np.concatenate(vel); trackid = np.concatenate(tids); localtime = np.concatenate(times)
        total_windows += len(mid); file_parts = []
        for begin in range(0, len(mid), 80000):
            stop = min(begin+80000, len(mid)); p = mid[begin:stop]; v = velocity[begin:stop]
            distances, neighbors = tree.query(p, k=8, workers=4); nearest = neighbors[:, 0]; eid = branch[nearest]
            lo = offsets[eid]; hi = offsets[eid+1]-1
            starts = np.stack([np.maximum(nearest-1, lo), np.minimum(nearest, hi-1)], axis=1)
            a = xyz[starts]; delta = xyz[starts+1]-a; length2 = np.sum(delta**2, axis=2)
            alpha = np.clip(np.sum((p[:, None, :]-a)*delta, axis=2)/np.maximum(length2, 1e-24), 0, 1)
            projection = a+alpha[:, :, None]*delta; d = np.linalg.norm(p[:, None, :]-projection, axis=2)
            chosen = np.argmin(d, axis=1); rr = np.arange(len(p)); start = starts[rr, chosen]; fraction = alpha[rr, chosen]
            direction = delta[rr, chosen]/np.sqrt(np.maximum(length2[rr, chosen], 1e-24))[:, None]
            R = radius[start]+fraction*(radius[start+1]-radius[start]); rho = d[rr, chosen]/R
            axial = np.sum(v*direction, axis=1); speed = np.linalg.norm(v, axis=1)
            other = np.min(np.where(branch[neighbors] != eid[:, None], distances, np.inf), axis=1)
            along = (start-lo+fraction)/np.maximum(hi-lo, 1)
            valid = (rho < settings['max_rho']) & (np.abs(axial) > .7*speed) & (speed > 0) & (along > .1) & (along < .9) & (other > d[rr, chosen]+.01)
            y = axial*(R/ref[eid])**2
            ids = np.flatnonzero(valid); accepted += len(ids)
            file_parts.append(np.column_stack([trackid[begin:stop][ids], eid[ids], rho[ids], y[ids], R[ids], axial[ids], localtime[begin:stop][ids]]))
        values = np.concatenate(file_parts)
        if len(values):
            order = np.lexsort((values[:, 1], values[:, 0])); values = values[order]
            split = np.r_[0, np.flatnonzero(np.any(np.diff(values[:, :2], axis=0) != 0, axis=1))+1, len(values)]
            for lo, hi in zip(split[:-1], split[1:]):
                z = values[lo:hi]; med = np.median(z, axis=0)
                rows.append([file_id, int(med[0]), int(med[1]), med[2], med[3], med[4], med[5], len(z)])
        inventory.append(dict(file=Path(path).name, file_id=file_id, tracks=len(cells), windows=len(mid), accepted_windows=len(values)))
        report(f"Fitted flow {file_id}/{len(track_files)}: {Path(path).name}, {len(values):,} accepted windows")
    rows = np.asarray(rows, dtype=float).reshape(-1, 8)
    return rows, ref, dict(inputs=inventory, total_windows=total_windows, accepted_windows=accepted,
                           track_vessel_observations=len(rows))


def fit_peaks(rows: np.ndarray, reference: np.ndarray, training_files: Sequence[int], min_train_tracks: int) -> np.ndarray:
    """His ``fit_model`` fit: median(v_ref / (1 - rho^2)) per segment with enough training rows."""
    branch_ids = rows[:, 2].astype(np.int64)
    train = np.isin(rows[:, 0], training_files)
    peaks = np.full(len(reference), np.nan)
    order = np.argsort(branch_ids[train], kind='stable')
    training_rows = rows[train][order]
    group_ids = training_rows[:, 2].astype(np.int64)
    bounds = np.r_[0, np.flatnonzero(np.diff(group_ids))+1, len(group_ids)]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        group = training_rows[lo:hi]
        if len(group) >= min_train_tracks:
            peaks[int(group[0, 2])] = np.median(group[:, 4]/(1-group[:, 3]**2))
    return peaks


def fit_run(track_files: Sequence[Path], centrelines: Path, output: Path,
            report: Callable[[str], None] = print) -> dict:
    """Write ``geometry.npz`` (the run's centrelines, unchanged), ``fit_input.npz`` and a report."""
    track_files = [Path(p) for p in sorted(track_files, key=lambda p: Path(p).name)]
    settings = jerry_settings()
    training, held_out = split_for([p.name for p in track_files], settings)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    temp = output/"geometry.tmp.npz"
    shutil.copy2(centrelines, temp)  # his fit_model copies the centrelines to data/geometry.npz
    temp.replace(output/"geometry.npz")
    rows, reference, inventory = extract(track_files, output/"geometry.npz", settings, report)
    peaks = fit_peaks(rows, reference, training, settings["min_train_tracks"]) if len(rows) else np.full(len(reference), np.nan)
    np.savez_compressed(output/"observations.npz", rows=rows, reference_radius_mm=reference,
                        columns=np.array(['file_id', 'track_id', 'vessel_id', 'rho', 'reference_axial_speed_mm_s',
                                          'local_radius_mm', 'local_axial_speed_mm_s', 'window_count']))
    temp = output/"fit_input.tmp.npz"
    np.savez_compressed(temp, fitted_peak=peaks, reference_radius_mm=reference)
    temp.replace(output/"fit_input.npz")
    summary = dict(method="Jerry's R1 fit (fitting/jerry_fit_r1), app adapter ulmvis.fittedflow.fit",
                   settings=settings, training_files=[track_files[i-1].name for i in training],
                   held_out_files=[track_files[i-1].name for i in held_out],
                   total_segments=int(len(peaks)), fitted_segments=int(np.isfinite(peaks).sum()), **inventory)
    (output/"fit_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report(f"Fitted flow: {summary['fitted_segments']:,} of {summary['total_segments']:,} vessel segments have a fitted speed")
    return summary
