"""Exercise the viewer launcher's timing-independent safety and recovery rules."""
from concurrent.futures import CancelledError, Future
from hashlib import sha256
import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from PySide6 import QtWidgets as W
import pytest

from ulmvis.app import viewer_startup as startup
from ulmvis.measured.rat_playback import verify_playback


def recording(folder):
    meta = {}
    for name in ("points", "index", "speeds"):
        payload = (b"x" * (1024 * 1024 + 7)) if name == "points" else b"index"
        (folder / name).write_bytes(payload)
        meta[name] = dict(file=name, bytes=len(payload), sha256=sha256(payload).hexdigest())
    (folder / "scene.json").write_text(json.dumps(meta), encoding="utf8")


@pytest.mark.parametrize("part", ["points", "index", "speeds"])
def test_worker_checks_the_entire_cache_even_on_reopen(tmp_path, part):
    recording(tmp_path)
    verify_playback(tmp_path, cancelled=Event())
    with (tmp_path / part).open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"!")
    with pytest.raises(ValueError, match=part + ".*integrity"):
        verify_playback(tmp_path, cancelled=Event())


def test_worker_cancellation_is_distinct_from_a_corrupt_recording(tmp_path):
    recording(tmp_path)
    stop = Event()
    stop.set()
    with pytest.raises(CancelledError):
        verify_playback(tmp_path, cancelled=stop)


def resolved(result):
    future = Future()
    future.set_result(result)
    return future


@pytest.fixture
def request_dialog(monkeypatch, tmp_path):
    app = W.QApplication.instance() or W.QApplication([])
    monkeypatch.setattr(startup.Opening, "show", lambda self: None)
    owner = W.QWidget()
    owner._update_delete_button = Mock()
    owner._show_viewer = Mock()
    owner._close_after_open = False
    owner._preload = SimpleNamespace(graphics=resolved(21), kernels=resolved(22), pool=Mock())
    lease = Mock()
    request = startup.Opening(owner, tmp_path, lease, None)
    request.timer.stop()
    owner._opening = request
    yield request, owner, lease
    owner.deleteLater()
    app.processEvents()


def test_cancel_retains_read_lease_until_worker_exits(request_dialog):
    request, owner, lease = request_dialog
    task = Future()
    task.set_running_or_notify_cancel()
    request.task = task
    request.reject()
    request.advance()
    assert request.cancelled.is_set() and owner._opening is request
    lease.unlock.assert_not_called()
    task.set_result(None)
    request.advance()
    lease.unlock.assert_called_once()
    assert owner._opening is None
    owner._show_viewer.assert_not_called()


def test_failed_open_can_be_retried(request_dialog, monkeypatch):
    request, owner, lease = request_dialog
    request.task = Future()
    request.task.set_exception(ValueError("Playback cache is incomplete"))
    alert = Mock()
    monkeypatch.setattr(W.QMessageBox, "critical", alert)
    request.advance()
    alert.assert_called_once()
    assert "Playback cache" in alert.call_args.args[-1]
    assert owner._opening is None
    lease.unlock.assert_called_once()
    owner._show_viewer.assert_not_called()


def test_keep_progress_until_the_first_render_and_transfer_the_lease(request_dialog, monkeypatch, tmp_path):
    request, owner, lease = request_dialog
    request.task = resolved("playback")
    owner._preload.pool.submit.return_value = resolved("support")
    owner._preload.kernels = Future()
    window = SimpleNamespace(closed=False, first_frame_drawn=False, session=tmp_path,
                             styles=SimpleNamespace(pick_frame=object()))
    create = Mock(return_value=window)
    monkeypatch.setattr(startup, "_create", create)
    for step in (2, 3, 3):
        request.advance()
        assert request.phase == step
        create.assert_not_called()
    owner._preload.kernels.set_result(36)
    request.advance()
    assert request.phase == 4 and not request.cancel_button.isEnabled()
    request.advance()
    create.assert_called_once_with(owner, tmp_path, "playback", "support")
    owner._show_viewer.assert_called_once_with(window, tmp_path, lease, None)
    request.advance()
    assert request.phase == 5 and owner._opening is request
    window.first_frame_drawn = True
    request.advance()
    assert owner._opening is None
    lease.unlock.assert_not_called()
    info = json.loads((tmp_path / "startup.json").read_text(encoding="utf8"))
    assert info["rendered"] and "first_frame" in info["milestones_ms"]


def test_preload_failure_does_not_replace_the_normal_error_path():
    job = Mock(side_effect=ImportError("optional graphics library"))
    assert startup._speculate(job) >= 0
    job.assert_called_once()


def test_surface_is_created_only_on_demand_and_reused(monkeypatch, tmp_path):
    from ulmvis.app import run_viewer
    path = tmp_path / "example.vtp"
    mesh = SimpleNamespace(n_cells=42)
    reader = Mock(return_value=(mesh, path))
    monkeypatch.setattr(run_viewer, "optional_surface", reader)
    view = SimpleNamespace(_surface_loaded=False, vessel_mesh_path=path, vessel_box=Mock(),
                           vessel_note="Vessels", _make_vessel_actor=Mock(),
                           vessel_actor=SimpleNamespace(prop=SimpleNamespace(opacity=.42)))
    for _ in range(2):
        assert run_viewer.RunViewer.vessel_mesh.fget(view) is mesh
    reader.assert_called_once_with(view, path)
    view._make_vessel_actor.assert_called_once_with(mesh, .42)
