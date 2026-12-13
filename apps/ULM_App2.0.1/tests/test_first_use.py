"""Check the original two-column launcher and its first-use guide."""

from pathlib import Path

import pytest
from PySide6 import QtCore as C, QtWidgets as W
from scipy.io import savemat

from ulmvis.app import launcher, quick_guide, workbench


@pytest.fixture
def app(tmp_path, monkeypatch):
    active = W.QApplication.instance() or W.QApplication([])
    store = C.QSettings(str(tmp_path / "first.ini"), C.QSettings.Format.IniFormat)
    monkeypatch.setattr(quick_guide, "guide_settings", lambda: store)
    monkeypatch.setattr(workbench, "enabled", lambda: [])
    return active


@pytest.fixture
def window(tmp_path, app):
    v = launcher.LauncherWindow(tmp_path)
    v.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
    v.show()
    app.processEvents()
    app.processEvents()
    yield v
    v.close()
    app.processEvents()


def test_first_use_once_and_full_guide_on_demand(window):
    g = window.guide_button
    assert g.tour.isVisible() and len(g.tour.steps) == 9
    assert g.tour.steps[0].target is window.add_files_button
    g.tour.skip.click()
    g._first_use()
    assert not g.tour.isVisible()
    g.click()
    assert g.tour.isVisible() and g.tour.steps == g.steps
    for step in g.tour.steps:
        assert step.target.isVisibleTo(window)
    assert g.tour.steps[-1].target is window.delete_button


def test_launcher_keeps_runs_below_tracks_and_progress_on_the_right(window):
    groups = {box.title(): box for box in window.findChildren(W.QGroupBox)}
    tracks = groups["1 \u00b7 Track data"]
    runs = groups["Previous runs"]
    progress = groups["2 \u00b7 Progress"]
    assert "Output options" not in groups and "New run" not in groups
    assert tracks.isAncestorOf(window.file_list)
    assert runs.isAncestorOf(window.run_list)
    assert progress.isAncestorOf(window.overall)
    here = lambda widget: widget.mapTo(window, C.QPoint())
    assert here(tracks).x() == here(runs).x()
    assert here(tracks).y() + tracks.height() <= here(runs).y()
    assert here(tracks).x() + tracks.width() <= here(progress).x()
    for widget in (window.overall, window.cancel_button, window.viewer_button,
                   window.run_list, window.filter, window.open_button, window.delete_button,
                   window.start_button, window.render_button, window.method_box):
        assert widget.isVisible()
    assert window.method_box.currentData() is None


def test_custom_method_shown_in_progress(window):
    window.method_box.addItem("My method", "example")
    window.method_box.setCurrentIndex(1)
    assert window.method_box.isVisible()
    assert "example" in window.rows["reconstruct"].title.text()


def test_visible_calibration_preserves_processing_inputs(window, tmp_path, monkeypatch, app):
    path = tmp_path / "example.mat"
    savemat(path, {"tracks": [[1, 2, 3, 4], [2, 3, 4, 5]]})
    assert window.frame_spin.isVisible() and window.unit_spin.isVisible()
    window._add_paths([path])
    assert not window.planar and window.start_button.isEnabled()
    assert window.frame_spin.isVisible() and window.unit_spin.isVisible()
    window.unit_spin.setValue(4.125)
    window.frame_spin.setValue(2.75)
    app.processEvents()
    calls = []

    def capture(workspace, name, files, **kwargs):
        calls.append((files, kwargs))
        return Path(workspace) / name

    monkeypatch.setattr(launcher.pipeline, "create_run", capture)
    monkeypatch.setattr(window, "start", lambda run: None)
    window.start_button.click()
    window.render_button.click()
    assert len(calls) == 2
    for i, (files, options) in enumerate(calls):
        assert files == [path] and options["planar"] is None
        assert options["sl_unit_um"] == 4.125 and options["sl_frame_ms"] == 2.75
        assert options["vessels"] == (i == 0) and options["plugin"] is None


def test_guide_tracks_changing_camera_controls(app):
    w = W.QWidget()
    w.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
    w.resize(900, 650)
    g = quick_guide.GuideButton("film", w)
    a, b = [W.QPushButton(x, w) for x in ("Fixed", "Orbit")]

    def switch(target):
        first = quick_guide.Step(target, "Choose a path", "Check this path")
        extra = quick_guide.Step(target, "Preview", "Verify timing")
        g.set_steps([first, extra], intro=[first])

    switch(a)
    w.show()
    app.processEvents()
    switch(b)
    assert g.tour.steps[0].target is b and len(g.tour.steps) == 1
    g.open_guide()
    g.tour.next.click()
    switch(a)
    assert g.tour.index == 1 and len(g.tour.steps) == 2 and g.tour.steps[1].target is a
    w.close()
