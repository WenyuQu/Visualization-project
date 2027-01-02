"""Input, failure recovery and Qt lifecycle checks. No external data or network."""
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6 import QtCore as C, QtWidgets as W
from scipy.io import savemat

from ulmvis.app import launcher, pipeline, quick_guide, validation, workbench
from ulmvis.measured.rat_playback import verify_playback


@pytest.fixture
def mat(tmp_path):
    path = tmp_path / "sample.mat"
    savemat(path, {"tracks": [[0, 0, 0, 0], [.01, .02, .03, 1]]})
    return path


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = W.QApplication.instance() or W.QApplication([])
    store = C.QSettings(str(tmp_path / "settings.ini"), C.QSettings.Format.IniFormat)
    monkeypatch.setattr(quick_guide, "guide_settings", lambda: store)
    monkeypatch.setattr(workbench, "enabled", lambda: [])
    messages = []
    monkeypatch.setattr(W.QMessageBox, "warning", lambda _, title, body, *args: messages.append(body))
    view = launcher.LauncherWindow(tmp_path)
    view.messages = messages
    yield view
    if view.process is not None:
        proc = view.process
        view.cancelling = True
        proc.kill()
        proc.waitForFinished(5000)
    view.close()
    app.processEvents()


@pytest.mark.parametrize("name,content,match", [
    ("x.csv", b"not MAT", "MATLAB"),
    ("x.mat", b"", "empty"),
    ("x.mat", b"truncated data", "header"),
])
def test_mistake_then_retry_preserves_checked_files(tmp_path, window, mat, name, content, match):
    assert window._add_paths([mat, mat])
    previous = window.selected_files()
    invalid = tmp_path / name
    invalid.write_bytes(content)
    other = tmp_path / "more.mat"
    other.write_bytes(mat.read_bytes())
    assert not window._add_paths([other, invalid])
    assert name in window.messages[-1] and match in window.messages[-1]
    assert window.selected_files() == previous == [mat]
    assert window._add_paths([other]) and window.selected_files() == [mat, other]
    assert not window.file_list.signalsBlocked()
    with pytest.raises(ValueError, match=match):
        pipeline.create_run(tmp_path, "bad", [invalid])
    assert not (tmp_path / "runs/bad").exists()


def test_empty_folder_and_lost_drive(tmp_path, window, mat):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert not window._add_paths([empty])
    assert "no .mat" in window.messages[-1]
    window._add_paths([mat])
    mat.rename(mat.with_suffix(".moved"))
    window._selection_changed()
    assert "unavailable" in window.selection_label.text()
    assert not window.render_button.isEnabled() and not window.start_button.isEnabled()


def test_file_limit_never_silently_truncates(tmp_path, mat, window, monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_FILES", 1)
    other = tmp_path / "more.mat"
    other.write_bytes(mat.read_bytes())
    window._add_paths([mat, other])
    assert window.file_list.count() == 2 and window.selected_files() == [mat]
    assert "unchecked" in window.messages[-1]
    with pytest.raises(ValueError, match="Select"):
        pipeline.check_selection([mat, other])


@pytest.mark.parametrize("name", ["CON", "ends.", "com1.suffix", "../escape", "a\n"])
def test_invalid_windows_names_never_create_folders(tmp_path, mat, name):
    with pytest.raises(ValueError, match="name"):
        pipeline.create_run(tmp_path, name, [mat])
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("value", [0, -1, True, np.nan, np.inf])
def test_bad_calibration(tmp_path, mat, value):
    for key in ("sl_unit_um", "sl_frame_ms"):
        with pytest.raises(ValueError, match="positive"):
            pipeline.create_run(tmp_path, "bad", [mat], **{key: value})


def test_partial_manifest_and_corrupt_history_do_not_hide_good_runs(tmp_path, window, mat):
    run = pipeline.create_run(tmp_path, "good", [mat])
    valid = pipeline.read_run(run)
    bad = [None, [], dict(valid, stages=[]), dict(valid, stages={"prepare": None}),
           dict(valid, stages={"prepare": {"elapsed_s": np.nan}}), dict(valid, tracks=[{"name": "../out.mat"}]),
           dict(valid, sl_unit_um=[]), dict(valid, created=5)]
    for i, value in enumerate(bad):
        invalid = run.parent / f"broken{i}"
        invalid.mkdir()
        (invalid / "run.json").write_text(json.dumps(value), encoding="utf8")
    window.refresh_runs()
    assert window.run_list.count() == 1 and "good" in window.run_list.item(0).text()
    assert f"Skipped {len(bad)}" in window.statusBar().currentMessage()
    assert pipeline.read_run(run) == valid


def test_low_space_keeps_source_and_allows_retry(tmp_path, mat, monkeypatch):
    run = pipeline.create_run(tmp_path, "copy", [mat])
    before = mat.read_bytes()
    with monkeypatch.context() as change:
        change.setattr(pipeline.os, "link", Mock(side_effect=OSError("different drive")))
        change.setattr(pipeline.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
        with pytest.raises(OSError, match="disk space"):
            pipeline.prepare_tracks(run)
    assert not list((run / "tracks").iterdir()) and mat.read_bytes() == before
    pipeline.prepare_tracks(run)
    assert pipeline.pending(run)[0].key == "reconstruct"


def test_save_failure_rolls_back_new_metadata_only(tmp_path, mat, monkeypatch):
    good = pipeline.create_run(tmp_path, "good", [mat])
    monkeypatch.setattr(pipeline, "write_run", Mock(side_effect=PermissionError("locked")))
    with pytest.raises(PermissionError):
        pipeline.create_run(tmp_path, "bad", [mat])
    assert not (tmp_path / "runs/bad").exists()
    assert pipeline.read_run(good)["name"] == "good"


def test_failed_stage_record_releases_ui_and_lock(window, tmp_path, mat, monkeypatch):
    run = pipeline.create_run(tmp_path, "valid", [mat])
    pipeline.prepare_tracks(run)
    window._add_paths([mat])
    monkeypatch.setattr(pipeline, "record", Mock(side_effect=PermissionError("test denied")))
    window.start(run)
    assert window._run_lease is None and window.process is None and not window.ticker.isActive()
    assert window.render_button.isEnabled()
    assert not list(run.glob(".ulmvis-use-*.lock"))
    assert "Access denied" in window.activity.text() and "Render only" in window.activity.text()
    assert pipeline.pending(run)[0].key == "reconstruct"


def test_double_click_and_real_worker_cancel(tmp_path, window, mat, monkeypatch):
    window._add_paths([mat])
    monkeypatch.setattr(pipeline, "command", lambda *args: [sys.executable, "-I", "-c", "import time; time.sleep(30)"])
    monkeypatch.setattr(W.QMessageBox, "question", lambda *args: W.QMessageBox.StandardButton.Yes)
    window.start_new(False)
    process = window.process
    assert process.waitForStarted(5000)
    window.name_edit.setText("duplicate")
    window.start_new(False)
    window.start(window.run)
    assert window.process is process and not (tmp_path / "runs/duplicate").exists()
    window.cancel()
    process.waitForFinished(5000)
    assert not window.cancelling and window._run_lease is None and window.process is None
    assert pipeline.read_run(window.run)["stages"]["prepare"]["status"] == "cancelled"
    assert window.render_button.isEnabled() and mat.is_file()


def test_cancel_prompt_never_kills_the_next_process(window, monkeypatch):
    first, second = Mock(), Mock()
    window.stage, window.process = pipeline.STAGES[0], first

    def finished_while_prompting(*args):
        window.process = second
        return W.QMessageBox.StandardButton.Yes

    monkeypatch.setattr(W.QMessageBox, "question", finished_while_prompting)
    window.cancel()
    window.process = None
    first.kill.assert_not_called()
    second.kill.assert_not_called()
    assert not window.cancelling


def test_missing_worker_reports_failure_and_reenables_start(tmp_path, window, mat, monkeypatch):
    window._add_paths([mat])
    monkeypatch.setattr(pipeline, "command", lambda *args: [str(tmp_path / "missing_program.exe")])
    window.start_new(False)
    if window.process is not None:
        window.process.waitForStarted(3000)
    W.QApplication.processEvents()
    assert window.process is None and window._run_lease is None
    assert "Extract the full" in window.activity.text()
    assert window.render_button.isEnabled()


def test_progress_survives_incomplete_worker_messages():
    parser = pipeline.ProgressParser("reconstruct")
    assert parser.feed('{"event":"decoding"}').fraction is None
    assert parser.feed('{"event":"decoding","completed":1,"total":2,"file":"good.mat"}').fraction == .3


def test_same_length_playback_damage_is_detected(tmp_path):
    meta = {}
    for name in ("index", "points", "speeds"):
        (tmp_path / name).write_bytes(b"abc")
        meta[name] = dict(file=name, bytes=3, sha256=sha256(b"abc").hexdigest())
    (tmp_path / "scene.json").write_text(json.dumps(meta), encoding="utf8")
    verify_playback(tmp_path)
    (tmp_path / "points").write_bytes(b"xyz")
    with pytest.raises(ValueError, match="points.*integrity.*Render only"):
        verify_playback(tmp_path)


def test_optional_surface_can_retry_or_continue(tmp_path, window, monkeypatch):
    import pyvista as pv
    from ulmvis.app.run_viewer import optional_surface
    path = tmp_path / "missing.vtp"
    mesh, source = optional_surface(window, path)
    assert source is None and not mesh.n_cells and "Ignore" in window.messages[-1]

    def restore(*args):
        pv.Sphere().save(path)
        return W.QMessageBox.StandardButton.Retry

    monkeypatch.setattr(W.QMessageBox, "warning", restore)
    mesh, source = optional_surface(window, path)
    assert mesh.n_cells > 0 and source == path


def test_macro_reuploads_after_device_loss(monkeypatch):
    import cinematic
    gpu, warp = Mock(backend="gpu"), Mock(backend="warp")
    monkeypatch.setattr(cinematic, "MacroDevice", lambda software: warp if software else gpu)
    monkeypatch.setattr(cinematic, "normals", lambda _: ())
    engine = cinematic.MacroRenderer(None)
    engine.cache[2] = "old GPU buffer"

    def draw(*args):
        if engine.device is gpu:
            raise RuntimeError("device removed")
        assert not engine.cache
        return args

    monkeypatch.setattr(engine, "_draw", draw)
    args = (None,) * 7 + (1024, 768, False)
    assert engine.draw(*args) == args and engine.device is warp
    gpu.close.assert_called_once()
    monkeypatch.setattr(engine, "_draw", Mock(side_effect=RuntimeError("WARP unavailable")))
    with pytest.raises(RuntimeError, match="WARP unavailable"):
        engine.draw(*args)


@pytest.mark.parametrize("error,tip", [(MemoryError(), "fewer"), (PermissionError(), "folder"),
                                       (OSError(28, "disk full"), "drive")])
def test_recovery_tips(error, tip):
    assert tip in validation.explain(error)


def test_unwritable_export_then_valid_retry(tmp_path, window, monkeypatch):
    from PIL import Image
    from ulmvis.app import image_dialog, publication
    window.canvas = W.QWidget(window)
    owner = SimpleNamespace(v=window, folder=tmp_path, spatial=False, raw=False, location=lambda: dict(frame=4))
    dialog = image_dialog.ImageDialog(owner)
    dialog.name.setText("retry")
    denied = Mock(side_effect=PermissionError("locked"))
    monkeypatch.setattr(publication, "current_view", denied)
    dialog.save_file()
    assert "Access denied" in window.messages[-1]
    assert not (tmp_path / "retry.png").exists()
    assert W.QApplication.overrideCursor() is None
    monkeypatch.setattr(publication, "current_view",
                        lambda v, path: publication.store_image(Image.new("RGB", (13, 17)), path))
    dialog.save_file()
    assert dialog.result() == W.QDialog.DialogCode.Accepted
    with Image.open(tmp_path / "retry.png") as saved:
        assert saved.size == (13, 17)


def test_playback_metadata_integrity_and_incomplete_receipt(tmp_path, mat):
    run = pipeline.create_run(tmp_path, "example", [mat], vessels=False)
    pipeline.prepare_tracks(run)
    folder = run / pipeline.MEASURED
    folder.mkdir(parents=True)
    for receipt in ("", "{", "[]", '{"cache": "../tracks"}', '{"cache": "missing"}'):
        (folder / "bubbles.json").write_text(receipt, encoding="utf8")
        assert [s.key for s in pipeline.pending(run)] == ["bubbles"]
        with pytest.raises(ValueError, match="Render only"):
            pipeline.bubble_cache(run)
    (folder / "scene.sha256").write_text("incorrect", encoding="ascii")
    (folder / "scene.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="scene.json failed"):
        verify_playback(folder)


def test_broken_surface_never_supplies_a_previous_mesh(tmp_path, window, monkeypatch):
    import pyvista as pv
    from ulmvis.app.run_viewer import optional_surface
    path = tmp_path / "broken.vtp"
    path.write_bytes(b"partial")
    for value in (pv.PolyData(), pv.Line()):
        monkeypatch.setattr(pv, "read", lambda _: value)
        mesh, source = optional_surface(window, path)
        assert not mesh.n_cells and source is None and "surface" in window.messages[-1]
    assert path.read_bytes() == b"partial"
