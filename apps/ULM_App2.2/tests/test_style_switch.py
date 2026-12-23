"""Check that faster material changes preserve the recording and the preview budget."""
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
import sys
import threading

import pytest

from ulmvis.app.style_warmup import StyleWarmup
from ulmvis.app.viewer_display import ViewerDisplay
from ulmvis.measured.styles import viewer_app

pytest.importorskip("numba")
pytest.importorskip("cv2")
sys.path.insert(0, str(viewer_app()))
try:
    import style_session
    from renderer import Renderer
finally:
    sys.path.pop(0)


def test_session_restores_the_previous_device_after_failure(monkeypatch):
    current = [8]
    closed = []

    def bind(value):
        prior, current[0] = current[0], value
        return prior

    lib = SimpleNamespace(styles_create=lambda: 19, styles_destroy=closed.append, styles_bind=bind)
    monkeypatch.setattr(style_session, "style_library", lambda: lib)
    owner = style_session.StyleSession()
    with pytest.raises(ValueError):
        with owner.bind():
            assert current == [19]
            with owner.bind():
                assert current == [19]
            raise ValueError("cancelled")
    assert current == [8]
    owner.close()
    owner.close()
    assert closed == [19]


def test_session_does_not_bind_the_display_on_a_worker(monkeypatch):
    ids = []
    lib = SimpleNamespace(styles_create=lambda: 4, styles_destroy=lambda _: None,
                          styles_bind=lambda _: ids.append(threading.get_ident()))
    monkeypatch.setattr(style_session, "style_library", lambda: lib)
    session = style_session.StyleSession()

    def worker():
        with session.bind():
            return threading.get_ident()

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(worker).result() != session.owner
    assert ids == []
    session.close()


def test_older_package_can_load_the_original_device(monkeypatch):
    monkeypatch.setattr(style_session, "style_library", lambda: None)
    monkeypatch.setattr(style_session.C, "CDLL", lambda name: ("original", name))
    owner = style_session.StyleSession()
    with owner.bind():
        assert style_session.load_device("older.dll") == ("original", "older.dll")
        assert owner.usage() is None
        assert owner.stats() == (0, 0, 0)
    owner.trim()
    owner.close()


def test_standard_frees_inactive_buffers_when_headroom_is_limited():
    mib = 1024**2
    check = style_session.under_pressure
    assert check((3600*mib, 4096*mib), "clear", 3840, 2160)
    assert not check((200*mib, 4096*mib), "clear", 3840, 2160)
    assert check((1000*mib, 2048*mib), "clean", 3840, 2160)
    assert not check((1000*mib, 2048*mib), "clean", 800, 600)
    assert not check(None, "studio", 1600, 900)


def test_lite_detaches_the_device_but_keeps_the_last_image():
    calls = []
    display = ViewerDisplay()
    image = object()
    display.texture, display.size = image, (1600, 900)
    display.device = SimpleNamespace(release_display=lambda: calls.append("release"))
    display.detach()
    display.detach()
    assert calls == ["release"] and display.device is None
    assert display.texture is image and display.size == (1600, 900)
    display.release()
    assert display.size is None and display.texture is None


def test_lite_releases_macro_gpu_but_keeps_light_only_for_this_recording():
    closed = []
    renderer = Renderer(object())
    field = renderer.macro_field = object()
    renderer.macro = SimpleNamespace(device=SimpleNamespace(close=lambda: closed.append(1)))
    renderer.release_inactive("spectral")
    assert closed == [1] and renderer.macro is None
    assert renderer.macro_field is field
    assert Renderer(object()).macro_field is None


def test_warmup_never_waits_for_pending_work_and_preserves_existing_results():
    worker = StyleWarmup.__new__(StyleWarmup)
    worker.key = ("side", 1.5, False)
    worker.jobs = dict(field=Future(), height=Future(), kernels=Future())
    renderer = SimpleNamespace(macro_field=None)
    heights = {worker.key: 9.5}
    worker.jobs["height"].set_result(10.)
    worker.jobs["kernels"].set_exception(MemoryError())
    assert not worker.collect(renderer, heights)
    assert list(worker.jobs) == ["field"] and heights[worker.key] == 9.5
    renderer.macro_field = actual = object()
    worker.jobs["field"].set_result(object())
    assert worker.collect(renderer, heights)
    assert renderer.macro_field is actual


def test_warmup_publishes_only_an_exact_view_and_releases_jobs():
    worker = StyleWarmup.__new__(StyleWarmup)
    worker.key = ("front", 2., False)
    worker.jobs = dict(field=Future(), height=Future())
    renderer = SimpleNamespace(macro_field=None)
    heights = {}
    field = object()
    worker.jobs["field"].set_result(field)
    worker.jobs["height"].set_result(4.17)
    assert worker.collect(renderer, heights)
    assert not worker.jobs and renderer.macro_field is field
    assert heights == {("front", 2., False): 4.17}

def test_ruler_switch_does_not_reconstruct_the_same_parallel_camera():
    from ulmvis.app.run_viewer import RunViewer
    from vtkmodules.vtkRenderingCore import vtkCamera
    cam = vtkCamera()
    cam.ParallelProjectionOn()
    cam.SetPosition(2.87, 8.13, 9.15)
    cam.SetFocalPoint(1.97, 8.2, 7.19)
    cam.SetViewUp(0.14, 0.92, -0.2)
    before = cam.GetMTime()
    modes = []
    stub = SimpleNamespace(
        style_box=SimpleNamespace(itemData=lambda index: ["spectral", "clean"][index]),
        look="clear", _focus_point=(1., 1., 1.), _stop_motion=lambda: None,
        focus_notice=SimpleNamespace(hide=lambda: None), plotter=SimpleNamespace(camera=cam),
        measure=SimpleNamespace(active=True, set_flow_mode=modes.append),
        _set_slice_depth=lambda depth: None, slab_depth=.7, _set_speed_palette=lambda: None,
        lamp=SimpleNamespace(setVisible=lambda value: None), _standard_colour="direction",
        _spectral_colour="speed", color_mode="direction", change_colour=lambda: None,
        colour_picker=SimpleNamespace(findData=lambda data: 0, currentIndex=lambda: 0))
    RunViewer.set_style(stub, 0)
    assert stub._focus_point is None
    RunViewer.set_style(stub, 1)
    assert modes == [True, False] and stub._focus_point == (1., 1., 1.)
    assert cam.GetMTime() == before


def test_prepare_uses_no_worker_field_on_low_memory(monkeypatch):
    from ulmvis.app import style_warmup
    monkeypatch.setattr(style_warmup, "_can_prepare_volume", lambda: False)
    monkeypatch.setattr(style_warmup, "_kernels", lambda *args: None)
    renderer = Renderer(object())
    task = StyleWarmup(renderer, "detail", 1.6)
    try:
        assert list(task.jobs) == ["kernels"]
    finally:
        task.close()
    assert not task.jobs and task.stopped.is_set()

def test_detach_releases_all_live_registrations_exactly_once():
    calls = []

    class Device:
        def release_display(self):
            calls.append(self)

    display = ViewerDisplay()
    a, b = Device(), Device()
    display.device = b
    display._registered.update((a, b))
    display.detach()
    display.release()
    assert calls == [a, b]


@pytest.mark.parametrize("with_speeds", [False, True])
def test_flow_packs_in_original_order_across_block_boundaries(with_speeds):
    import numpy as np
    from spectral_flow import pack, _pack_block
    from renderer import BLOCK_ROWS
    n = 3*BLOCK_ROWS+71
    rows = np.zeros(n, dtype=[("p", "f4", 3), ("uid", "u4"), ("span", "u2"),
                              ("support", "u1"), ("hue", "u1")])
    rows["uid"] = np.arange(n)
    rows["p"][:, 0] = np.arange(n)
    rows["hue"] = np.arange(n) % 3
    rows["span"] = np.arange(n) % 18
    rows["support"] = 210
    speeds = np.linspace(0, 50, n, dtype="f4") if with_speeds else np.empty(0, "f4")
    table = np.zeros((n, 3), np.uint8)
    table[::3] = 250
    for sparse in (0., 1.):
        reference = np.empty((n, 8), np.float32)
        length = _pack_block(rows, table, speeds, sparse, reference, 0, n)
        if sparse == 0.:
            assert 0 < length < n
        np.testing.assert_array_equal(pack(rows, table, speeds, sparse), reference[:length])
    assert pack(rows[:0], table, speeds, 1.).shape == (0, 8)
