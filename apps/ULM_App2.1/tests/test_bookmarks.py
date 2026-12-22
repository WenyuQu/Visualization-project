"""Persistence, validation and retained scale-bar behaviour for the run viewer."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QLockFile

from ulmvis.app.bookmark_store import BookmarkStore, camera_view, recording_key
from ulmvis.app.measurement_overlays import scale_label, scale_length


def example():
    return dict(position=[1., 2., 8.], target=[1., 2., 0.], up=[0., 1., 0.],
                height_mm=8., focus=None, viewport=[1280, 720])


def test_reopen_rename_update_delete(tmp_path):
    p = tmp_path/"exports"/"view_bookmarks.json"
    a = BookmarkStore(p, "one")
    key = a.change("add", name="  Branch   α ", view=example())
    b = BookmarkStore(p, "one")
    first, = b.views()
    assert first == dict(id=key, recording="one", name="Branch α", view=example())
    b.change("rename", original=first, name="Branch 2")
    assert a.views()[0]["name"] == "Branch 2"
    a.change("update", original=a.views()[0], view=dict(example(), height_mm=9.))
    assert b.views()[0]["view"]["height_mm"] == 9.
    b.change("delete", original=b.views()[0])
    assert not a.views()


def test_separate_recordings_and_runs(tmp_path):
    p = tmp_path/"one.json"
    a, b = BookmarkStore(p,"one"), BookmarkStore(p,"two")
    a.change("add",name="View",view=example())
    assert not b.views() and not BookmarkStore(tmp_path/"two.json","one").views()
    b.change("add",name="View",view=dict(example(),height_mm=32.))
    assert a.views()[0]["view"]["height_mm"] == 8. and b.views()[0]["view"]["height_mm"] == 32.
    meta = dict(points={"sha256":"same"}, rates=[400], inputs=["old path"])
    assert recording_key(meta) == recording_key(dict(meta,inputs=["moved path"]))
    assert recording_key(meta) != recording_key(dict(meta,rates=[500]))
    assert recording_key(meta) != recording_key(dict(meta,points={"sha256":"other"}))


def test_two_windows_preserve_changes_and_reject_stale_edits(tmp_path):
    p=tmp_path/"views.json"
    a, b = BookmarkStore(p,"one"), BookmarkStore(p,"one")
    a.change("add",name="First",view=example())
    stale = a.views()[0]
    b.change("add",name="Second",view=example())
    b.change("rename",original=stale,name="New name")
    with pytest.raises(ValueError):
        a.change("delete",original=stale)
    assert [i["name"] for i in a.views()] == ["New name","Second"]
    before = p.read_bytes()
    for name in ("  ", "new NAME", "x"*97):
        with pytest.raises(ValueError):
            a.change("add",name=name,view=example())
    assert p.read_bytes()==before


def test_invalid_or_locked_file_stays_intact(tmp_path):
    p = tmp_path/"views.json"
    store = BookmarkStore(p,"one")
    for raw in (b"{",b'{"schema":99,"bookmarks":[]}',b'{"schema":1,"bookmarks":[{}]}'):
        p.write_bytes(raw)
        with pytest.raises(ValueError):
            store.change("add",name="New",view=example())
        assert p.read_bytes()==raw
    p.write_text(json.dumps({"schema":1,"bookmarks":[]}))
    lock=QLockFile(str(p)+".lock")
    assert lock.tryLock(0)
    try:
        with pytest.raises(OSError):
            store.change("add",name="New",view=example())
    finally:
        lock.unlock()
    assert not store.views()


@pytest.mark.parametrize("key,value", [
    ("up", [0, 0, 1]), ("position", [1., 2., 0.]), ("focus", [1, 2]),
    ("focus", [1, None, 4]), ("height_mm", float("nan")), ("height_mm", -1.),
    ("target", [1, 2, float("inf")]), ("viewport", [0, 720]), ("viewport", [1]),
])
def test_reject_invalid_camera(key, value):
    with pytest.raises(ValueError, match="camera"):
        camera_view(dict(example(), **{key: value}))


def test_camera_only_on_disk(tmp_path):
    store = BookmarkStore(tmp_path/"views.json", "one")
    state = dict(example(), focus=[1., 2., .5])
    store.change("add", name="A", view=dict(state, style="studio", rate=.05, track=17,
                                             frame=20, light="left", scale=True, ordered=True))
    assert store.views()[0]["view"] == state


@pytest.mark.parametrize("style", ["spectral", "studio"])
def test_legacy_read_preserves_file_and_ignores_scene_settings(tmp_path, style):
    p = tmp_path/"views.json"
    store = BookmarkStore(p, "one")
    legacy = dict(example(), style=style, angle=50., parallel_scale=3.5,
                  frame=9999999, light="obsolete", track=-1, rate=-10)
    del legacy["height_mm"]
    if style == "studio":
        legacy["focus"] = [1., 2., .2]
    entry = dict(id="abc", recording="one", name="Branch", view=legacy)
    p.write_text(json.dumps(dict(schema=1, bookmarks=[entry])), encoding="utf-8")
    before = p.read_bytes()
    span = 16. * np.tan(np.radians(25.)) if style == "spectral" else 7.
    expected = dict(example(), height_mm=pytest.approx(span), focus=legacy["focus"])
    assert camera_view(store.views()[0]["view"]) == expected
    assert p.read_bytes() == before
    store.change("add", name="Second", view=example())
    assert json.loads(p.read_text(encoding="utf-8"))["schema"] == 2
    assert store.views()[0] == entry
    store.change("update", original=entry, view=legacy)
    assert store.views()[0]["view"] == expected


@pytest.mark.parametrize("look", ["beads", "spectral"])
def test_restore_uses_live_projection_and_keeps_playback(monkeypatch, look):
    import pyvista as pv
    from ulmvis.app.run_viewer import RunViewer
    from ulmvis.app.view_bookmarks import capture, restore
    from ulmvis.measured.styles import camera_axes, viewer_app

    monkeypatch.syspath_prepend(str(viewer_app()))

    def shot(position, target, up, height, slab):
        return SimpleNamespace(center=np.asarray(target), axes=camera_axes(position, target, up), height=height)

    def noop():
        pass

    camera = pv.Camera()
    renderer = SimpleNamespace(ResetCameraClippingRange=noop, GetSize=lambda: (900, 700))
    viewer = SimpleNamespace(
        plotter=SimpleNamespace(camera=camera, renderer=renderer),
        data=SimpleNamespace(data=SimpleNamespace(meta={"world_bounds": [[-20]*3, [20]*3]})),
        styles=SimpleNamespace(camera=shot), views={}, look=look, color_mode="direction",
        playing=True, position=91, phase=.25, selected=42, _at_preset=True,
        focus_notice=SimpleNamespace(hide=noop), _stop_motion=noop, _render=noop, _show_selection=noop,
    )
    viewer.restore_camera = lambda view: RunViewer.restore_camera(viewer, view)
    saved = dict(example(), focus=[1., 2., .4], style="studio", frame=19, phase=0., track=None)
    restore(viewer, saved)
    current = capture(viewer)
    assert (viewer.look, viewer.color_mode, viewer.playing, viewer.position, viewer.phase,
            viewer.selected) == (look, "direction", True, 91, .25, 42)
    assert not viewer._at_preset
    assert bool(camera.GetParallelProjection()) == (look != "spectral")
    assert current["height_mm"] == pytest.approx(saved["height_mm"])
    assert current["target"] == pytest.approx(saved["target"])
    assert camera.GetDirectionOfProjection() == pytest.approx((0., 0., -1.))
    assert current["up"] == pytest.approx(saved["up"])
    assert current["focus"] == (None if look == "spectral" else saved["focus"])
    assert viewer._parallel_focus == tuple(saved["focus"])


@pytest.mark.parametrize("height,w,h",[(13.,1920,1080),(.2,960,900),(.013,3840,2160),(110.,700,250)])
def test_scale_physical_units(height,w,h):
    mm,pixels=scale_length(height,w,h)
    assert pixels*height/h==pytest.approx(mm)
    assert pixels<w*.34
    mantissa=mm/10**np.floor(np.log10(mm))
    assert min(abs(mantissa-v) for v in (1.,2.,5.))<1.e-10
    assert scale_label(.5)=="500 µm" and scale_label(2.)=="2 mm"
