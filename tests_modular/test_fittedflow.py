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


# --- Rongxi's Reference V1 style (feature/reference-v1-upload, 3877c12) ---------------
def test_reference_palette_is_fixed_blue_cyan_gold_orange_and_display_only():
    from ulmvis.fittedflow.reference_style import SETTINGS, speed_rgb, speed_rgb8
    values = np.array([0., 60., 1000., np.nan])
    before = values.copy()
    rgb = speed_rgb(values)
    np.testing.assert_allclose(rgb[0], SETTINGS["palette_srgb"][0])
    np.testing.assert_allclose(rgb[1], SETTINGS["palette_srgb"][-1])
    np.testing.assert_array_equal(rgb[1], rgb[2])          # >60 saturates the colour only
    np.testing.assert_allclose(rgb[3], CONFIG["neutral_srgb"])
    np.testing.assert_array_equal(values[:3], before[:3])
    assert speed_rgb8(np.array([30.])).dtype == np.uint8
    blue_to_gold = speed_rgb(np.linspace(0, 60, 7))
    assert blue_to_gold[0, 2] > blue_to_gold[0, 0] and blue_to_gold[-1, 0] > blue_to_gold[-1, 2]


def test_reference_camera_shot_goes_overview_push_in_close_up_with_late_blur():
    from ulmvis.fittedflow.reference_style import SETTINGS, camera_pose, release_close_camera
    xyz = np.random.default_rng(0).random((50, 3))*10
    poses = [camera_pose(q, xyz) for q in np.linspace(0, 1, 101)]
    assert [p["stage"] for p in poses[:12]] == ["Overview"]*12 and poses[50]["stage"] == "Push-in"
    assert poses[-1]["stage"] == "Close-up"
    assert poses[0]["focal_disk"] == 0 and poses[-1]["focal_disk"] == pytest.approx(SETTINGS["close_focal_disk"])
    near = release_close_camera()[0]
    distances = [np.linalg.norm(p["position"]-near) for p in poses[:71]]
    assert distances[0] > 10 and distances[70] < 1e-9 and all(np.diff(distances) <= 1e-9)


def test_cli_offers_reference_style_film_and_compare():
    from ulmvis.app.fittedflow import parser
    args = parser().parse_args(["film"])
    assert (args.style, args.frames, args.fps) == ("reference", 240, 30)
    assert parser().parse_args(["view", "--style", "release"]).style == "release"
    assert parser().parse_args(["compare"]).command == "compare"


def test_reference_style_runs_rongxis_own_file_unchanged():
    import hashlib
    from ulmvis.fittedflow import reference_style as rs
    assert Path(rs.rongxi.__file__).resolve() == rs.SOURCE_FILE.resolve()
    assert rs.speed_rgb is rs.rongxi.speed_rgb and rs.camera_path is rs.rongxi.camera_path
    # Git blob of rendering/refrence_v1/app/reference_style.py at 3877c12 (feature/reference-v1-upload).
    data = rs.SOURCE_FILE.read_bytes().replace(b"\r\n", b"\n")
    blob = hashlib.sha1(b"blob %d\0" % len(data)+data).hexdigest()
    assert blob == "fa02308fae87cc5e0823756c6ab6e6c41735402e"
    assert "houdini_look" not in sys.modules and "section_coloring" not in sys.modules


def test_his_camera_path_can_end_on_another_close_up():
    from ulmvis.fittedflow import reference_style as rs
    near = (np.array([5., 6., 9.]), np.array([5., 6., 4.]), np.array([0., 1., 0.]), 30.)
    camera = rs.PoseCamera()
    xyz = np.array([[0., 0., 0.], [10., 10., 8.]])
    first = rs.camera_path_to(camera, 0., xyz, near)
    arrived = rs.camera_path_to(camera, .70, xyz, near)             # push-in ends on the close-up
    np.testing.assert_allclose(arrived["position"], near[0], atol=1e-9)
    assert camera.GetFocalDistance() == pytest.approx(5.)          # his explicit focus
    last = rs.camera_path_to(camera, 1., xyz, near)
    assert first["focal_disk"] == 0 and last["focal_disk"] == pytest.approx(rs.SETTINGS["close_focal_disk"])
    assert rs.rongxi.release_close_camera is not None and rs.camera_pose(1., xyz)["stage"] == "Close-up"


def _synthetic_inputs(folder: Path):
    """A tiny two-segment fitted geometry (not the release data)."""
    x = np.linspace(0, 2, 41)
    seg = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    xyz = np.vstack([seg, seg+[0, 1, 0]]).astype(np.float32)
    np.savez(folder/"geometry.npz", xyz_mm=xyz, radius_mm=np.full(len(xyz), .05, np.float32), offsets=np.array([0, 41, 82]))
    np.savez(folder/"fit_input.npz", fitted_peak=np.array([20., 30.]), reference_radius_mm=np.array([.05, .05]))
    return folder/"geometry.npz"


def test_live_fitted_flow_only_matches_identical_centrelines(tmp_path):
    from ulmvis.fittedflow.live import matches
    geometry = _synthetic_inputs(tmp_path)
    other = tmp_path/"other.npz"
    with np.load(geometry) as g:
        np.savez(other, xyz_mm=g["xyz_mm"]+np.float32(.001), radius_mm=g["radius_mm"], offsets=g["offsets"])
    assert matches(tmp_path, geometry)
    assert not matches(tmp_path, other)
    assert not matches(tmp_path/"missing", geometry)
