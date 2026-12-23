"""Viewer interaction tests independent of the installed user's preferences."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from ulmvis.app import inspector, quick_guide
from ulmvis.app.distance_tool import DistanceTool
from ulmvis.app.measurements import Measurements
from ulmvis.app.planar_viewer import PlanarViewer
from ulmvis.app.sections import frame_indices, section_rows


@pytest.fixture(scope="module")
def qt():
    return W.QApplication.instance() or W.QApplication([])


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("pending", [0, 1, 2])
def test_clear_is_one_undo_step(qt, dim, pending):
    tool = DistanceTool(dim)
    v = SimpleNamespace(measure=tool, _plane_at_pick=(0, 0, 1, 0))
    records = Measurements(SimpleNamespace(v=v, spatial=dim == 3, location=lambda: {"frame": 15}))
    assert not tool.clear_button.isEnabled()
    tool.button.click()
    for x in range(4):
        tool.add([x] * dim)
    tool.button.click()
    tool.button.click()
    records.saved[0]["visible"] = False
    for x in range(pending):
        tool.add([x + 8] * dim)
    assert tool.clear_button.isEnabled()
    active, history = tool.points, list(records.saved)
    tool.clear_button.click()
    assert not tool.clear_button.isEnabled() and not records.all() and not tool.points
    assert tool.active
    records.undo()
    assert records.saved == history and tool.points == active
    assert not records.saved[0]["visible"] and tool.clear_button.isEnabled()
    if dim == 3:
        assert v._plane_at_pick == (0, 0, 1, 0)


def test_cut_uses_original_indices_and_limits_to_active_file():
    data = SimpleNamespace(frames=np.array([0, 2, 6]), rows={"uid": np.array([1, 9, 2, 3, 4, 9])})
    source = SimpleNamespace(
        data=data, ends=np.array([3, 9]), locate=lambda p, ordered: (p if ordered else None, 2)
    )
    assert frame_indices(source, 0, False).tolist() == [2, 3, 4, 5]
    assert frame_indices(source, 0, True).tolist() == [2, 3]
    assert frame_indices(source, 1, True).tolist() == [4, 5]
    source.ends = np.empty(0, int)
    data.rows["uid"] = np.array([100001, 200001, 100002, 200003, 100004, 200009])
    assert frame_indices(source, 1, True).tolist() == [3, 5]


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_sections_include_lower_but_exclude_upper_face(axis):
    xyz = np.zeros((5, 3))
    xyz[:, axis] = [0.49, 0.5, 1, 1.5, 1.75]
    assert section_rows(xyz, np.ones(3), axis, 1.0).tolist() == [1, 2]
    assert not len(section_rows(xyz, np.full(3, 100.0), axis, 0.01))


def test_inspector_auto_opt_out_and_manual_fallback(tmp_path, monkeypatch, qt):
    path = str(tmp_path / "preference.ini")
    monkeypatch.setattr(
        quick_guide, "guide_settings", lambda: C.QSettings(path, C.QSettings.Format.IniFormat)
    )
    info = dict(
        cache="a.npz",
        first=1,
        last=3,
        name="small",
        axis="Y",
        tracks=2,
        positions=4,
        fps=400.0,
        raw_columns=False,
    )
    (tmp_path / "bubbles.json").write_text(json.dumps(dict(files=[info])))
    np.savez(
        tmp_path / "a.npz",
        xy=np.array([[0, 0], [1, 1], [1, 2], [0, 0]], float),
        frame=np.array([1, 1, 2, 3]),
        group=np.array([0, 1, 0, 1]),
        ids=np.array([10, 22]),
        velocity=np.array([[1, 2], [-1, -1]], float),
    )
    for first in (True, False):
        v = PlanarViewer(tmp_path, "trial", tmp_path)
        v.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
        v.show()
        qt.processEvents()
        v.seek(2)
        v.playing(False)
        c = v.research
        try:
            assert inspector.auto_enabled(c) == first
            mid, scale = v.canvas.transform(v.canvas.width(), v.canvas.height())
            pt = mid + (np.array([1, 2]) - v.canvas.centre) * scale
            v.canvas.inspect(pt)
            # The frame-2 sample at (1, 2) is the second observation of group zero.
            assert v.canvas.selected == 0
            if first:
                dlg = c.track
                assert dlg.isVisible() and not dlg.isModal()
                assert dlg.data["uid"] == "10" and dlg.listing.currentRow() == 1
                v.canvas.inspect(pt)
                assert dlg is c.track
                dlg.opt_out.click()
                assert not c.auto_inspect.isChecked()
                dlg.reject()
                v.canvas.inspect(pt)
            assert c.track is None
            c.inspect()
            assert c.track.isVisible() and c.track.opt_out.isChecked()
            v.measure.button.click()
            assert c.track is None
            v.measure.button.click()
            if not first:
                c.auto_inspect.trigger()
                v.canvas.inspect(pt)
                assert c.track.isVisible() and not c.track.opt_out.isChecked()
                v.canvas.inspect(np.array([-1000, -1000]))
                assert c.track is None
        finally:
            v.close()
            qt.processEvents()


@pytest.mark.parametrize("action", ["close", "accept", "reject", "escape", "replace", "dismiss"])
def test_spatial_inspector_clears_only_its_own_path(qt, monkeypatch, action):
    from ulmvis.app.research import Research

    dialog = W.QDialog()
    dialog.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
    monkeypatch.setattr(inspector, "Inspector", lambda owner, frame: dialog)
    view = SimpleNamespace(selected=17, closed=False)
    owner = SimpleNamespace(v=view, spatial=True, track=None, pause=lambda: None)
    owner.dismiss_track = lambda: Research.dismiss_track(owner)
    cleared = []

    def select(key):
        assert owner.track is None
        cleared.append(key)
        view.selected = key

    view.select = select
    inspector.inspect(owner)
    assert owner.track is dialog
    if action == "escape":
        from ulmvis.app.run_viewer import RunViewer

        view.guide_button = SimpleNamespace(tour=None)
        view.measure = SimpleNamespace(active=False)
        view.research = owner
        view._focus_point = (0.0, 0.0, 1.0)
        RunViewer._escape(view)
        assert view._focus_point == (0.0, 0.0, 1.0)
    elif action == "dismiss":
        owner.dismiss_track()
    elif action == "replace":
        view.selected = 23
        dialog.close()
    else:
        getattr(dialog, action)()
    assert owner.track is None
    if action in ("replace", "dismiss"):
        assert not cleared and view.selected == (23 if action == "replace" else 17)
    else:
        assert cleared == [None] and view.selected is None
