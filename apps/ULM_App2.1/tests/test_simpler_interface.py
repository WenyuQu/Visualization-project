"""Fewer styles, a folding panel, a simple direction map and a clear message for 2D data."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtCore as C, QtWidgets as W
from scipy.io import savemat

from ulmvis.app import depth_check, direction_dialog as dd, launcher, pipeline, quick_guide, workbench
from ulmvis.measured.styles import LOOKS, RETIRED_LOOKS, current_look


@pytest.fixture
def app(tmp_path, monkeypatch):
    active = W.QApplication.instance() or W.QApplication([])
    store = C.QSettings(str(tmp_path / "guide.ini"), C.QSettings.Format.IniFormat)
    monkeypatch.setattr(quick_guide, "guide_settings", lambda: store)
    monkeypatch.setattr(workbench, "enabled", lambda: [])
    return active


@pytest.fixture
def window(tmp_path, app):
    v = launcher.LauncherWindow(tmp_path)
    v.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
    v.show()
    app.processEvents()
    yield v
    v.close()
    app.processEvents()


def planar(path):
    savemat(path, dict(x=[1., 2.], z=[1., 2.], frame=[1, 2], track_id=[1, 1]))
    return path


def volume(path):
    savemat(path, {"tracks": [[1, 2, 3, 4], [2, 3, 4, 5]]})
    return path


def answers(monkeypatch, window, reply=True):
    asked = []
    monkeypatch.setattr(window, "_ask_2d", lambda text, action: asked.append((text, action)) or reply)
    monkeypatch.setattr(pipeline, "create_run", lambda *a, **k: pytest.fail("A run was started"))
    return asked


def test_saved_styles_still_open():
    menu = [look for _, look in LOOKS]
    assert all(current_look(look) == "clear" for look in RETIRED_LOOKS)
    assert [current_look(look) for look in menu] == menu
    assert current_look("unknown") == "unknown"


def test_progress_titles_are_short():
    assert [s.title for s in pipeline.STAGES] == ["Prepare selected track files", "Reconstruction", "Measured bubbles"]


@pytest.mark.parametrize("bounds,flat", [
    (None, False), ([[0, 0, 0], [1, 1, 1]], False), ([[0, 2, 0], [1, 2, 1]], True),
    ([[0, 2, 0], [1, 2.001, 1]], False), ([[1, 2, 0], [1, 2, 1]], False), ([[1, 1, 1], [1, 1, 1]], False)])
def test_only_a_constant_coordinate_is_flat(bounds, flat):
    assert depth_check.is_flat(bounds) == flat


def test_flat_file_names_survive_the_worker_log():
    items = [SimpleNamespace(bounds=[[0, 2, 0], [1, 2, 1]], record={"file": n}) for n in ("a, b.mat", "c.mat")]
    with pytest.raises(ValueError) as error:
        depth_check.require_depth(items)
    assert depth_check.flat_names(f"ValueError: {error.value}") == ["a, b.mat", "c.mat"]
    assert depth_check.flat_names("ValueError: something else") == []
    assert depth_check.three_columns("Expected a real N-by-4 trajectory in z, x, y, time order, got (30, 3).")


def test_2d_file_explains_and_points_to_render_only(window, tmp_path, monkeypatch):
    asked = answers(monkeypatch, window)
    window._add_paths([planar(tmp_path / "flat.mat")])
    assert window.start_button.isEnabled() and not window.render_button.isEnabled()
    window.start_button.click()
    assert "flat.mat" in asked[0][0] and asked[0][1] == "Switch to Render only"
    assert "frame rate" in window.activity.text()
    window.plane_rate.setValue(500)
    window.start_button.click()
    assert len(asked) == 2 and window.render_button.isEnabled()
    assert window.render_button.objectName() == "primary"


def test_mixed_files_can_drop_the_2d_ones(window, tmp_path, monkeypatch):
    asked = answers(monkeypatch, window)
    window._add_paths([planar(tmp_path / "flat.mat"), volume(tmp_path / "volume.mat")])
    assert not window.render_button.isEnabled()
    window.start_button.click()
    assert "volume.mat" not in asked[0][0] and asked[0][1] == "Untick 2D files"
    assert [f.name for f in window.selected_files()] == ["volume.mat"]
    assert not window.files_2d and window.start_button.isEnabled() and window.render_button.isEnabled()


def test_3d_files_and_an_explicit_choice_are_not_stopped(window, tmp_path):
    window._add_paths([volume(tmp_path / "volume.mat")])
    assert not window.files_2d and window.start_button.isEnabled()
    window._add_paths([planar(tmp_path / "flat.mat")])
    window.format_box.setCurrentIndex(2)
    assert not window.files_2d


def test_batch_leaves_out_2d_files_and_names_them(window, tmp_path, monkeypatch):
    window._add_paths([planar(tmp_path / "flat.mat"), volume(tmp_path / "a.mat"), volume(tmp_path / "b.mat")])
    started, shown = [], []
    monkeypatch.setattr(W.QInputDialog, "getItem", lambda *a: (a[3][1], True))
    monkeypatch.setattr(W.QMessageBox, "question", lambda *a: shown.append(a[2]) or W.QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(workbench, "start_next", lambda v: started.append(v.batch_jobs.pop(0)))
    workbench.batch(window)
    assert "Skipped because they are 2D:\nflat.mat" in shown[0]
    # The second file turns out to be flat only after reading. The queue continues.
    window.run, window.stage = tmp_path, pipeline.BY_KEY["reconstruct"]
    monkeypatch.setattr(pipeline, "read_run", lambda run: {"tracks": [{"name": "a.mat", "source": str(tmp_path / "a.mat")}]})
    monkeypatch.setattr(pipeline, "record", lambda *a, **k: None)
    monkeypatch.setattr(window, "_update_overall", lambda: None)
    window._flat_files(tmp_path, ["a.mat"], 1.)
    assert [job["files"][0].name for job in started] == ["a.mat", "b.mat"]
    window._finish("Batch · 2 of 2 complete", ok=True)
    assert "flat.mat, a.mat" in window.activity.text() and not window.batch_total


def recording():
    rng = np.random.default_rng(4)
    ids = np.repeat(np.arange(60), 20)
    xyz = rng.uniform(0, [3., 2., 5.], (60, 3))[ids]
    xyz[:, 2] += np.tile(np.linspace(0, .4, 20), 60) * np.where(ids % 2, 1, -1)
    return xyz, ids


def test_simple_map_and_expert_share_settings(app, tmp_path):
    xyz, ids = recording()
    d = dd.DirectionDialog(None, xyz, ids, "XYZ", tmp_path, "run")
    assert not d.expert and d.expert_box.isHidden() and d.npz.isHidden() and not d.simple_box.isHidden()
    assert d.simple_choice() == ("yx", 3) and d.custom.isHidden()
    assert all(len(text.strip().split(".")[1]) <= 3 for text in d.y.text().split(","))
    d.view.setCurrentIndex(d.view.findData("z"))
    d.count.setCurrentIndex(d.count.findData(2))
    d.apply_simple()
    values = d.options()
    assert not values["x"] and not values["y"] and len(values["z"]) == 2
    d.set_expert(True)
    assert not d.expert_box.isHidden() and not d.build.isHidden()
    d.minimum.setValue(7)
    d.set_expert(False)
    assert not d.custom.isHidden() and d.options()["minimum"] == 7
    d.reset_simple()
    assert d.custom.isHidden() and d.simple_choice() == ("yx", 3)
    # Settings remembered by the previous version are the standard ones, not custom.
    from ulmvis.app.direction_maps import defaults
    old = dict(d.initial, **{k: defaults(xyz, "XYZ")[k] for k in ("x", "y", "thickness")})
    d.populate(old)
    assert d.simple_choice() == ("yx", 3)
    d.deleteLater()


def test_planar_simple_map_needs_no_choices(app, tmp_path):
    xyz, ids = recording()
    d = dd.DirectionDialog(None, xyz[:, [0, 2]], ids, "XZ", tmp_path, "run", False)
    assert d.simple_choice() is not None and d.custom.isHidden()
    d.set_expert(True)
    d.set_expert(False)
    d.deleteLater()
