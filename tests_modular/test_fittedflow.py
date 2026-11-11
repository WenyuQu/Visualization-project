"""Fitted-flow animation: count selection, section colours, model invariants, cache safety.

The first two groups are the teammates' own tests (test_particle_count.py and
test_section_colors.py), ported unchanged in substance.
"""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ulmvis.fittedflow.coloring import (CONFIG, appearance_arrays, center_speed_from_radius,
                                        radius_at_transport_position, section_speed_colors,
                                        section_speed_for_state)
from ulmvis.fittedflow.inputs import FittedInputs, install_inputs, inputs_directory, recipe
from ulmvis.fittedflow.model import FittedModel
from ulmvis.fittedflow.sampling import DisplaySampler
from ulmvis.fittedflow.selection import particle_mask, select_state, validate_count


# --- display count (from test_particle_count.py) -------------------------------------
def test_full_count_returns_the_unchanged_state():
    state = SimpleNamespace(ids=np.arange(10))
    assert select_state(state, 500_000) is state


def test_selection_is_stable_across_reordering_births_and_deaths():
    first = np.arange(15_000, dtype=np.int64)
    second = np.r_[np.arange(5_000, 20_000, dtype=np.int64)[::-1], 1 << 48]
    _, a, b = np.intersect1d(first, second, return_indices=True)
    np.testing.assert_array_equal(particle_mask(first, 100_000)[a], particle_mask(second, 100_000)[b])


def test_reducing_count_gives_a_nested_subset():
    ids = np.r_[np.arange(50_000), (1 << 48)+np.arange(50_000)]
    low, medium, high = (particle_mask(ids, n) for n in (30_000, 100_000, 250_000))
    assert np.all(~low | medium) and np.all(~medium | high)
    assert np.count_nonzero(low) < np.count_nonzero(medium) < np.count_nonzero(high)


def test_all_particle_attributes_remain_aligned_and_source_stays_unchanged():
    ids = np.arange(20_000, dtype=np.int64)
    xyz = np.column_stack([ids, ids*2, ids*3]).astype(np.float32)
    speed = ids.astype(np.float32)/100
    rgb = np.column_stack([ids % 255, ids % 71, ids % 91]).astype(np.uint8)
    source = SimpleNamespace(ids=ids, xyz=xyz, speed=speed, display_rgb=rgb, edge=ids % 10,
                             offsets=np.array([0, 10]), t=.04, frame=lambda: (xyz, speed, None, None))
    selected = select_state(source, 100_000)
    np.testing.assert_array_equal(selected.frame()[0], xyz[selected.ids])
    np.testing.assert_array_equal(selected.frame()[1], speed[selected.ids])
    np.testing.assert_array_equal(selected.display_rgb, rgb[selected.ids])
    np.testing.assert_array_equal(selected.edge, source.edge[selected.ids])
    assert selected.offsets is source.offsets and selected.t == source.t
    np.testing.assert_array_equal(source.ids, np.arange(20_000))


def test_empty_selected_frame_retains_valid_shapes():
    xyz, speed = np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.float32)
    source = SimpleNamespace(ids=np.empty(0, dtype=np.int64), frame=lambda: (xyz, speed, None, None))
    selected = select_state(source, 1)
    assert selected.frame()[0].shape == (0, 3) and selected.frame()[1].shape == (0,)


@pytest.mark.parametrize("value", (0, -1, 500_001, True, 100_000.0, "100000"))
def test_invalid_counts_fail_clearly(value):
    with pytest.raises(ValueError):
        validate_count(value)


# --- section colours (from test_section_colors.py) -----------------------------------
def test_center_and_wall_share_color_while_actual_speeds_stay_different():
    rho = np.array([0., .2, .8, .99, 1.])
    radius = np.full(5, .1)
    q = np.pi*.1**2*50/2
    speed = 50*(1-rho**2)
    original = speed.copy()
    state = SimpleNamespace(edge=np.zeros(5, dtype=int), absq=np.array([q]),
                            frame=lambda: (np.zeros((5, 3)), speed, None, radius))
    center = section_speed_for_state(state)
    np.testing.assert_allclose(center, 50., atol=1e-12)
    rgb, _ = appearance_arrays(np.arange(5), np.full(5, 50.), speed, "section_speed", section_speed=center)
    np.testing.assert_array_equal(rgb, np.tile(rgb[0], (5, 1)))
    np.testing.assert_array_equal(speed, original)
    assert speed[-1] == 0. and np.ptp(speed) > 40.


def test_same_vessel_different_sections_use_local_radius():
    center = center_speed_from_radius(np.full(2, np.pi*.1**2*12/2), np.array([.1, .05]))
    np.testing.assert_allclose(center, [12., 48.])
    assert not np.array_equal(section_speed_colors(center)[0], section_speed_colors(center)[1])


def test_reverse_flow_at_same_physical_section_keeps_speed_color():
    model = SimpleNamespace(vol=np.array([1.]), q=np.array([1.]), radius=np.linspace(.1, .05, 96)[None, :])
    a = radius_at_transport_position(model, np.array([0]), np.array([.2]))
    model.q[0] = -1.
    b = radius_at_transport_position(model, np.array([0]), np.array([.8]))
    np.testing.assert_allclose(a, b, atol=1e-15)


def test_blue_low_red_high_display_clip_only():
    values = np.array([0., 60., 1000.])
    before = values.copy()
    rgb = section_speed_colors(values)
    np.testing.assert_array_equal(rgb[0], CONFIG["blue_srgb"])
    np.testing.assert_array_equal(rgb[1], CONFIG["red_srgb"])
    np.testing.assert_array_equal(rgb[1], rgb[2])
    np.testing.assert_array_equal(values, before)


# --- model invariants on tiny synthetic geometry -------------------------------------
def tiny_inputs():
    s = np.linspace(0, 1, 20)
    straight = np.column_stack([s, np.zeros_like(s), np.zeros_like(s)])
    curved = np.column_stack([np.cos(s), np.sin(s), s])
    xyz = np.r_[straight, curved, straight[:5]]
    radius = np.r_[np.full(20, .05), np.linspace(.04, .02, 20), np.full(5, .03)]
    return FittedInputs(peak=np.array([10., -25., np.nan]), reference=np.array([.05, .03, .03]),
                        source_xyz=xyz, source_radius=radius, offsets=np.array([0, 20, 40, 45]))


def test_model_keeps_particles_in_supported_tubes_with_the_fitted_profile():
    model = FittedModel(tiny_inputs(), expected_bubbles=2000, seed=1)
    rho = np.linspace(0, .99, 50)
    np.testing.assert_allclose(2*model.q[0]/(np.pi*model.reference[0]**2)*(1-rho**2), 10*(1-rho**2), rtol=1e-12)
    first_edges = dict(zip(model.ids, model.edge))
    for _ in range(50):
        model.advance(.001)
    points, speed, centre, radius = model.frame()
    assert np.isfinite(points).all() and np.isfinite(speed).all()
    assert model.valid[model.edge].all()
    assert np.all(np.linalg.norm(points-centre, axis=1) <= radius+1e-10)
    assert len(np.unique(model.ids)) == len(model.ids)
    assert all(first_edges[i] == e for i, e in zip(model.ids, model.edge) if i in first_edges)


def test_display_sampler_is_deterministic_and_rejects_going_backwards():
    a = DisplaySampler(FittedModel(tiny_inputs(), expected_bubbles=500, seed=3))
    b = DisplaySampler(FittedModel(tiny_inputs(), expected_bubbles=500, seed=3))
    for t in (.0005, .004, .0123):
        sa, sb = a.sample(t), b.sample(t)
        np.testing.assert_array_equal(sa.ids, sb.ids)
        np.testing.assert_array_equal(FittedModel.frame(sa)[0], FittedModel.frame(sb)[0])
    with pytest.raises(ValueError):
        a.sample(.001)


# --- inputs and cache safety ---------------------------------------------------------
def test_install_inputs_rejects_files_that_differ_from_the_recipe(tmp_path):
    source = tmp_path/"pkg"/"app"/"data"
    source.mkdir(parents=True)
    for name in ("geometry.npz", "fit_input.npz"):
        np.savez(source/name, x=np.zeros(1))
    with pytest.raises(ValueError, match="differs from the fixed generation recipe"):
        install_inputs(tmp_path/"pkg", inputs_directory(tmp_path))
    assert not (inputs_directory(tmp_path)/"geometry.npz").exists()


def test_recipe_is_the_fixed_500k_120_frame_reference():
    r = recipe()
    assert len(r["frames"]) == 120 and r["density"]["target_count"] == 500000
    assert r["frames"][0]["count"] == 500524


def test_generation_lock_excludes_a_second_process(tmp_path):
    from ulmvis.fittedflow.cache import generation_lock
    code = ("import sys;from pathlib import Path;from ulmvis.fittedflow.cache import generation_lock\n"
            "try:\n with generation_lock(Path(sys.argv[1]),timeout_s=0,report=lambda m:None):sys.exit(0)\n"
            "except TimeoutError:sys.exit(7)\n")
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]/"src"))
    with generation_lock(tmp_path, report=lambda m: None):
        assert subprocess.run([sys.executable, "-c", code, str(tmp_path)], env=env).returncode == 7
    assert subprocess.run([sys.executable, "-c", code, str(tmp_path)], env=env).returncode == 0


def test_cli_parses_count_and_views():
    from ulmvis.app.fittedflow import parser
    args = parser().parse_args(["view", "--count", "100000", "--view", "global"])
    assert (args.count, args.view, args.dof, args.live_model) == (100000, "global", True, False)


# --- opt-in checks with the real inputs / a real OpenGL context ----------------------
def _real_inputs():
    from ulmvis.app.config import workspace
    folder = inputs_directory(workspace())
    if not (folder/"geometry.npz").exists():
        pytest.skip("run `ulm-fittedflow install-inputs` first")
    return folder


@pytest.mark.real_data
@pytest.mark.skipif(os.environ.get("ULM_REAL_DATA") != "1", reason="opt-in local data test")
def test_real_inputs_reproduce_reference_particle_counts(tmp_path):
    from ulmvis.fittedflow.cache import build_cache, source_signature
    folder = _real_inputs()
    rows = build_cache(tmp_path, folder, source_signature(folder), frame_limit=3, report=lambda m: None)
    assert [r["count"] for r in rows] == [r["count"] for r in recipe()["frames"][:3]]


@pytest.mark.render
@pytest.mark.skipif(os.environ.get("ULM_RENDER_TEST") != "1", reason="requires actual VTK/OpenGL; opt in explicitly")
def test_fittedflow_view_renders_off_screen(tmp_path):
    import pyvista as pv
    from ulmvis.fittedflow.dense import DenseState
    from ulmvis.fittedflow.selection import CountSampler
    from ulmvis.rendering.fittedflow_view import FittedFlowView
    model = FittedModel(tiny_inputs(), expected_bubbles=3000, seed=2)
    sampler = SimpleNamespace(model=model, meta={}, sample=lambda t: DenseState([DisplaySampler(
        FittedModel(tiny_inputs(), expected_bubbles=3000, seed=2)).sample(t)], t))
    plotter = pv.Plotter(off_screen=True, window_size=(1280, 720))
    view = FittedFlowView(plotter, CountSampler(sampler, 1000), view="global", cached=False)
    view.toggle_color()
    view.show_time(.05)
    image = plotter.screenshot(return_img=True)
    plotter.close()
    assert image.shape == (720, 1280, 3) and image.std() > 0
