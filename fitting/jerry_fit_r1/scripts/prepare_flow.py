"""Fit supported segments on the 1.0-radius geometry, then generate frozen frames."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
DEPS = Path(r'E:\4Dvisualization\feifei3D\ULMvis_Portable_Windows_x64\dependencies')
sys.dont_write_bytecode = True
sys.path.insert(0, str(DEPS))
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import numpy as np


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'source' / 'flow' / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def fit_model():
    source = ROOT / 'work/outputs/no_scale_no_cap/assets/regularized_centerlines.npz'
    shutil.copy2(source, ROOT / 'data/geometry.npz')
    extractor = load_module('fit_pipeline_r1', 'fit_pipeline.py')
    extractor.DATA = ROOT / 'data'
    settings = json.loads((ROOT / 'source/flow/settings.json').read_text(encoding='utf-8'))
    extractor.extract(ROOT / 'work/tracks', settings)
    with np.load(ROOT / 'data/observations.npz', allow_pickle=False) as data:
        observations = data['rows']
        reference = data['reference_radius_mm']
    branch_ids = observations[:, 2].astype(np.int64)
    train = np.isin(observations[:, 0], settings['training_files'])
    test = np.isin(observations[:, 0], settings['test_files'])
    assert not np.any(train & test)
    counts = np.bincount(branch_ids[train], minlength=len(reference))
    peaks = np.full(len(reference), np.nan)
    order = np.argsort(branch_ids[train], kind='stable')
    training_rows = observations[train][order]
    group_ids = training_rows[:, 2].astype(np.int64)
    bounds = np.r_[0, np.flatnonzero(np.diff(group_ids)) + 1, len(group_ids)]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        group = training_rows[lo:hi]
        if len(group) >= settings['min_train_tracks']:
            peaks[int(group[0, 2])] = np.median(group[:, 4] / (1 - group[:, 3] ** 2))
    np.savez_compressed(ROOT / 'data/fit_input.npz', fitted_peak=peaks, reference_radius_mm=reference)
    predicted = peaks[branch_ids] * (1 - observations[:, 3] ** 2)
    test_counts = np.bincount(branch_ids[test & np.isfinite(predicted)], minlength=len(reference))
    evaluate = test & np.isfinite(predicted) & (test_counts[branch_ids] >= settings['min_test_tracks'])
    key = observations[evaluate, 0].astype(np.int64) * 10000000 + observations[evaluate, 1].astype(np.int64)
    _, inverse, repetitions = np.unique(key, return_inverse=True, return_counts=True)
    scores = extractor.metrics(observations[evaluate, 4], predicted[evaluate], 1 / repetitions[inverse])
    summary = dict(radius_scale=1.0, minimum_radius_mm=.022, maximum_radius_mm=None,
                   total_segments=len(peaks), fitted_segments=int(np.isfinite(peaks).sum()),
                   train_observations=int(train.sum()), test_observations=int(test.sum()),
                   evaluated_observations=int(evaluate.sum()), scores=scores,
                   training_files=settings['training_files'], heldout_files=settings['test_files'],
                   fit_formula='median(reference_axial_speed_mm_s / (1-rho^2))',
                   scope='Fixed reconstructed geometry, held-out file velocity estimates, no independent anatomical validation',
                   baseline_comparison='Not reused because the 0.75 geometry has different segments',
                   temporal_flow_enabled=False, junction_routing=False)
    write_json(ROOT / 'reports/fit_r1.json', summary)
    print(json.dumps(summary), flush=True)


def simulate():
    module = load_module('fitted_model_r1', 'fitted_model.py')
    module.DATA = ROOT / 'data'
    module.OUTPUT = ROOT / 'reports'
    model = module.FittedModel(expected_bubbles=30000, seed=20261105)
    frames = ROOT / 'data/frames'
    frames.mkdir()
    counts = []
    max_radial_excess = 0.0
    previous_ids = np.empty(0, dtype=np.int64)
    previous_branches = np.empty(0, dtype=np.int64)
    for step in range(161):
        if step:
            model.advance(.001)
        xyz, speed, center, radius = model.frame()
        assert np.isfinite(xyz).all() and np.isfinite(speed).all()
        assert len(np.unique(model.ids)) == len(model.ids)
        assert model.valid[model.edge].all()
        assert len(model.ids) == model.initial + model.injected - model.exited
        excess = np.linalg.norm(xyz - center, axis=1) - radius
        assert np.all(excess <= 1e-10)
        max_radial_excess = max(max_radial_excess, float(excess.max()))
        _, old_index, new_index = np.intersect1d(previous_ids, model.ids, return_indices=True)
        assert np.array_equal(previous_branches[old_index], model.edge[new_index])
        previous_ids = model.ids.copy()
        previous_branches = model.edge.copy()
        np.savez_compressed(frames / f'bubbles.{step + 1:04d}.npz',
                            xyz_mm=xyz, speed_mm_s=speed,
                            signed_axial_speed_mm_s=np.sign(model.q[model.edge])*speed,
                            bubble_id=model.ids, vessel_id=model.edge, rho=model.rho,
                            theta_rad=model.theta, time_s=np.array(model.t))
        counts.append(len(model.ids))
        if step % 20 == 0:
            print(f'SIMULATION {step}/160, {len(model.ids)} particles', flush=True)
    summary = dict(frames=161, frame_start=1, frame_end=161, data_dt_s=.001,
                   data_time_start_s=0., data_time_end_s=model.t, display_fps=20.,
                   simulation_seconds_per_display_second=.02, display_span_s=8.,
                   counts=counts, initial=model.initial, final=len(model.ids),
                   injected=model.injected, exited=model.exited,
                   count_balance_verified=True, local_cross_section_verified=True,
                   max_radial_excess_mm=max_radial_excess,
                   ids_unique_per_frame=True, no_cross_branch_identity_verified=True,
                   radius_scale=1.0, maximum_radius_mm=None,
                   interpretation='New synthetic tracer simulation on refitted 1.0-radius geometry',
                   model=model.meta)
    write_json(ROOT / 'reports/simulation_r1.json', summary)


if __name__ == '__main__':
    if not (ROOT / 'data/fit_input.npz').exists():
        fit_model()
    simulate()
