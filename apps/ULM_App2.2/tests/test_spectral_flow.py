"""Regression checks for the portable viewer's Spectral flow material."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from ulmvis.measured.styles import LOOKS, viewer_app

pytest.importorskip("numba")
pytest.importorskip("cv2")
sys.path.insert(0, str(viewer_app()))
try:
    from picking import pick_displayed
    from renderer import Camera
    from spectral_flow import (BACKGROUND, COLOURS, HISTORY, STOPS, SpectralRenderer,
                               channel, layers, sparse_floor, HALF_TAN, fit_height,
                               view_constants, project_sample)
    from speed_colour import NO_SPEEDS, UNKNOWN
finally:
    sys.path.pop(0)


def scene(offset=0.):
    rows = np.zeros(3, dtype=[("p", "f4", 3), ("uid", "u4"), ("span", "u2"),
                              ("support", "u1"), ("hue", "u1")])
    rows["p"] = [(-.4+offset, .25, 0.), (.4+offset, 0., 0.), (0., -.4, .6)]
    rows["uid"] = [1, 2, 3]
    rows["hue"] = [0, 1, 2]
    return SimpleNamespace(rows=rows, frames=np.array([0, 1, 3]), single_acquisition=True,
                           meta={"blocks": 1}, corners=np.array([[-1., -1., -1.], [1., 1., 1.]]))


def camera():
    return Camera(np.zeros(3), np.eye(3), 2., .4)


TABLE = np.zeros((4, 3), np.uint8)
SPEED = np.array([np.nan, 5., 42., np.nan], np.float32)


def draw(engine, data, speeds=SPEED, heads=None, frame=2, cam=None):
    return engine.draw(data, TABLE, speeds, cam or camera(), frame, heads, 400, 400, False)


def test_palette_and_existing_default():
    assert LOOKS[0][1] == "studio"
    assert [look for _, look in LOOKS] == ["studio", "clear", "clean", "macro", "spectral"]
    for speed, colour in [*zip(STOPS, COLOURS), (100., COLOURS[-1]), (np.nan, UNKNOWN)]:
        np.testing.assert_allclose([channel(speed, c) for c in range(3)], colour)


def test_history_has_a_fixed_limit_and_never_wraps():
    data = scene()
    data.frames = np.arange(100)
    assert [f for f, _, _ in layers(data, 1, None)] == [1]
    batch = list(layers(data, 60, None))
    assert len(batch) == HISTORY and batch[0][0] == 61-HISTORY
    assert all(a[2] < b[2] for a, b in zip(batch, batch[1:]))
    data.single_acquisition = False
    data.meta["blocks"] = 2
    assert 0 < sparse_floor(data) < 1


def test_slice_colour_source_and_subframe_cache():
    engine, data = SpectralRenderer("cpu"), scene()
    rgb, count = draw(engine, data)
    assert count == 1
    assert tuple(rgb[280, 200]) == BACKGROUND
    assert rgb[200, 280, 0] > rgb[200, 280, 2]
    blue, _ = draw(engine, data, NO_SPEEDS)
    assert blue[200, 280, 2] > blue[200, 280, 0]
    moved = SimpleNamespace(rows=data.rows[1:].copy())
    moved.rows["p"][0, 0] = 0.
    sub, _ = draw(engine, data, heads=moved)
    assert tuple(sub[200, 280]) == BACKGROUND and sub[200, 200].max() > 100
    changed, _ = draw(engine, scene(.15))
    assert tuple(changed[200, 280]) == BACKGROUND
    np.testing.assert_array_equal(draw(engine, data)[0], rgb)
    first, _ = draw(engine, data, frame=1)
    assert tuple(first[200, 280]) == BACKGROUND
    cam = camera()
    cam.slab = 0.
    full, count = draw(engine, data, cam=cam)
    y = round(200. + 80. / (1. - .6 * HALF_TAN))
    assert count == 2 and full[y, 200].max() > 40


def test_focus_can_use_history_but_selection_requires_a_current_head():
    engine, data = SpectralRenderer("cpu"), scene()
    rgb, _ = draw(engine, data)

    def pick(x, y, current):
        return pick_displayed(data, camera(), 2, rgb, x, y, 10, "spectral", TABLE,
                              colour="speed", current_track=current)

    world, frame = pick(120.5, 150.5, False)
    assert frame == 1
    np.testing.assert_allclose(world, data.rows[0]["p"])
    assert pick(120.5, 150.5, True) is None
    assert pick(284.5, 200.5, True) == 2
    assert pick(12., 10., False) is None


@pytest.mark.skipif(sys.platform != "win32", reason="Direct3D is Windows only")
def test_direct3d_and_cpu_agree_on_orientation_and_clipping():
    data = scene()
    cpu, gpu = SpectralRenderer("cpu"), SpectralRenderer("warp")
    try:
        for speeds in (SPEED, NO_SPEEDS):
            ref, n = draw(cpu, data, speeds)
            image, m = draw(gpu, data, speeds)
            assert m == n
            np.testing.assert_allclose(image.astype(float), ref, atol=2.)
    finally:
        gpu.device.close()


def test_perspective_size_position_and_manual_emphasis():
    data, cam = scene(), camera()
    cam.slab = 0.
    eye = cam.height / (2. * HALF_TAN)
    v = view_constants(data, cam, 800, 600)
    points = [np.array([.15, .1, z], np.float32) for z in (0., -eye)]
    near, far = [project_sample(p, .9, .9, v, True) for p in points]
    assert near[0]-400 == pytest.approx(2.*(far[0]-400), abs=.0001)
    assert 300-near[1] == pytest.approx(2.*(300-far[1]), abs=.0001)
    assert near[2] / far[2] == pytest.approx(2., rel=.003)
    assert near[3:] == pytest.approx(far[3:])
    behind = np.array([0., 0., eye+.01], np.float32)
    assert project_sample(behind, 1., 1., v, True)[2] == 0.
    cam.focus_offset = 0.
    focused = view_constants(data, cam, 800, 600)
    faded = project_sample(points[1], .9, .9, focused, True)
    np.testing.assert_allclose(faded[:3], far[:3])
    assert faded[3] < far[3] and faded[4] < far[4]
    cam.focus_offset = -eye
    cam.slab = .1
    sliced = view_constants(data, cam, 800, 600)
    assert project_sample(points[0], .9, .9, sliced, True)[2] == 0.
    np.testing.assert_allclose(project_sample(points[1], .9, .9, sliced, True)[:3], far[:3])


def test_off_plane_picking_follows_the_visible_dot():
    data, cam = scene(), camera()
    cam.slab = 0.
    image, _ = draw(SpectralRenderer("cpu"), data, cam=cam)
    y = 200. + 80. / (1. - .6 * HALF_TAN)
    def select(py):
        return pick_displayed(data, cam, 2, image, 200., py, 4, "spectral", TABLE,
                              colour="speed", current_track=True)
    assert select(y) == 3
    assert select(280.) is None


@pytest.mark.parametrize("aspect", [.6, 16/9])
def test_full_turn_fits_all_depths(aspect):
    points = np.array([[-1., 2., .75], [.8, -1.2, -2.], [3., 0., .4]])
    height = fit_height(points, np.zeros(3), np.eye(3), aspect, True)
    distance = height / (2. * HALF_TAN)
    for angle in np.linspace(0., 2.*np.pi, 181):
        x = points[:, 0]*np.cos(angle) + points[:, 2]*np.sin(angle)
        z = points[:, 2]*np.cos(angle) - points[:, 0]*np.sin(angle)
        half = HALF_TAN * (distance-z)
        assert (abs(x) < aspect*half).all() and (abs(points[:, 1]) < half).all()


@pytest.mark.skipif(sys.platform != "win32", reason="Direct3D is Windows only")
def test_gpu_preserves_off_axis_geometry_when_focusing():
    data, cam = scene(), camera()
    cam.slab = 0.
    cpu, gpu = SpectralRenderer("cpu"), SpectralRenderer("warp")
    try:
        for offset in (None, .6, -.4):
            cam.focus_offset = offset
            ref, n = draw(cpu, data, cam=cam)
            image, m = draw(gpu, data, cam=cam)
            assert m == n == 2
            np.testing.assert_allclose(image.astype(float), ref, atol=2.)
    finally:
        gpu.device.close()


@pytest.mark.parametrize("backend", ["cpu", pytest.param("warp", marks=pytest.mark.skipif(
    sys.platform != "win32", reason="Direct3D is Windows only"))])
def test_ruler_projects_constant_scale_even_past_the_perspective_eye(backend):
    data, cam = scene(), camera()
    cam.slab = 0.
    cam.flow_orthographic = True
    assert cam.copy().flow_orthographic
    data.corners[:, 2] = [-3., 3.]
    data.rows["p"][1:] = [(-.5, .1, 3.), (.5, .1, -3.)]
    engine = SpectralRenderer(backend)
    try:
        image, n = draw(engine, data, cam=cam)
        assert n == 2
        for uid, x in [(2, 100), (3, 300)]:
            assert image[180, x].max() > 50
            assert pick_displayed(data, cam, 2, image, x, 180., 4, "spectral", TABLE,
                                  colour="speed", current_track=True) == uid
        cam.slab = .3
        assert draw(engine, data, cam=cam)[1] == 0
        cam.slab = 0.
        cam.flow_orthographic = False
        again, n = draw(engine, data, cam=cam)
        assert n == 1 and tuple(again[180, 100]) == BACKGROUND
    finally:
        if engine.device:
            engine.device.close()
