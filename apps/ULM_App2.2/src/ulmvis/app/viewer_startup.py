"""Prepare a recording in the background and build its Qt view on the GUI thread."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import sys
from threading import Event
from time import perf_counter

from PySide6 import QtCore as C, QtWidgets as W

log = logging.getLogger(__name__)


def _graphics():
    # Imports initialise the plotting library, not an interactor or a render window.
    from pyvista.plotting.themes import Theme  # noqa: F401
    import vtkmodules.vtkRenderingFreeType  # noqa: F401
    from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLRenderer  # noqa: F401


def _kernels(stop):
    """Prime the first image, interpolated heads and trails without reading a dataset."""
    import numpy as np
    from ulmvis.measured.styles import viewer_app
    folder = str(viewer_app())
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from packing import POINT
    from beads import project
    from bead_gpu import pack_trail
    from lighting import closeup_strength, screen_bins
    from motion import sample_heads
    from speed_colour import NO_SPEEDS
    from numba import set_num_threads

    if stop.is_set():
        return
    set_num_threads(1)
    rows = np.empty(0, POINT)
    rows.flags.writeable = False
    table = np.empty((0, 3), 'u1')
    tiles = np.zeros((1, 2), 'i4')
    ranges = np.zeros((0, 2), 'i4')
    project(rows, tiles, ranges, 1, np.eye(3), np.zeros(3), np.ones(3),
            32, 32, table, False, NO_SPEEDS)
    if stop.is_set():
        return
    closeup_strength(1.)
    screen_bins(np.empty((0, 8), 'f4'), 32, 32)
    if stop.is_set():
        return
    sample_heads(rows, np.int64(0), np.int64(0), np.int64(0), np.zeros(3),
                 np.ones(3, dtype='i8'), 1., .5)
    if not stop.is_set():
        pack_trail(rows, table, NO_SPEEDS, False)


def _speculate(fn, *args):
    # Preloading is optional. The real import or render can still use its normal
    # fallback and show an actionable error if the dependency is unavailable.
    start = perf_counter()
    try:
        fn(*args)
    except Exception:
        log.debug("Viewer preload failed for %r", fn, exc_info=True)
    return round((perf_counter() - start) * 1000, 2)


class Preload:
    """One pair of small import/compile jobs per launcher. Never retain a run or GPU."""
    def __init__(self, workspace):
        from ulmvis.rendering.plotter import configure_runtime
        configure_runtime(workspace)
        self.stop = Event()
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="ViewerPrep")
        self.graphics = self.pool.submit(_speculate, _graphics)
        self.kernels = self.pool.submit(_speculate, _kernels, self.stop)

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=False, cancel_futures=True)


class Opening(W.QDialog):
    """A non-blocking, window-modal progress dialog for one request."""
    def __init__(self, owner, run, lease, project):
        super().__init__(owner)
        self.run, self.lease, self.project = run, lease, project
        self.started = perf_counter()
        self.timing = {}
        self.cancelled = Event()
        self.task = None
        self.window = None
        self.phase = 0
        self.setObjectName("viewerStartup")
        self.setWindowTitle("Opening viewer")
        self.setWindowModality(C.Qt.WindowModality.WindowModal)
        self.setWindowFlag(C.Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setMinimumWidth(408)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(22, 19, 22, 17)
        layout.setSpacing(10)
        title = W.QLabel("Opening viewer")
        title.setStyleSheet("font-size:19px; font-weight:600;")
        layout.addWidget(title)
        name = W.QLabel()
        name.setObjectName("muted")
        name.setTextFormat(C.Qt.TextFormat.PlainText)
        name.setText(name.fontMetrics().elidedText(run.name, C.Qt.TextElideMode.ElideMiddle, 355))
        name.setToolTip(run.name)
        layout.addWidget(name)
        self.bar = W.QProgressBar()
        self.bar.setObjectName("thin")
        self.bar.setRange(0, 5)
        self.bar.setTextVisible(False)
        layout.addWidget(self.bar)
        self.label = W.QLabel()
        layout.addWidget(self.label)
        bottom = W.QHBoxLayout()
        self.clock = W.QLabel()
        self.clock.setObjectName("muted")
        bottom.addWidget(self.clock)
        bottom.addStretch()
        self.cancel_button = W.QPushButton("Cancel")
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.reject)
        bottom.addWidget(self.cancel_button)
        layout.addLayout(bottom)
        self.timer = C.QTimer(self)
        self.timer.setTimerType(C.Qt.TimerType.PreciseTimer)
        self.timer.setInterval(12)
        self.timer.timeout.connect(self.advance)
        self.stage(1, "Checking playback files")
        self.mark("requested")
        self.show()
        self.timer.start()

    def mark(self, name):
        self.timing[name] = round((perf_counter() - self.started) * 1000, 2)

    def stage(self, step, name):
        self.phase = step
        self.bar.setValue(step - 1)
        self.label.setText(name)
        self.update_clock()

    def update_clock(self):
        elapsed = int(perf_counter() - self.started)
        self.clock.setText(f"Step {self.phase} of 5    ·    {elapsed} s")

    def reject(self):
        if self.phase < 4:
            self.cancelled.set()
            self.cancel_button.setEnabled(False)
            self.label.setText("Cancelling…")
            if self.task:
                self.task.cancel()

    def _finish(self, error=None):
        owner = self.parent()
        self.timer.stop()
        if self.lease:
            self.lease.unlock()
            self.lease = None
        self.task = None
        self.window = self.playback = self.support = None
        self.hide()
        self.deleteLater()
        owner._opening = None
        owner._update_delete_button()
        if error is not None:
            from .validation import explain
            W.QMessageBox.critical(owner, "Cannot open viewer", explain(error))
        if owner._close_after_open:
            C.QTimer.singleShot(0, owner, owner.close)

    def advance(self):
        try:
            self._advance()
        except Exception as error:
            self._finish(error)

    def _advance(self):
        self.update_clock()
        if self.cancelled.is_set():
            # Keep the lease until the worker has stopped reading the recording.
            if not self.task or self.task.done():
                self._finish()
            return
        owner = self.parent()
        if self.window is not None:
            win = self.window
            if not win.closed and not win.first_frame_drawn:
                return
            self.mark("first_frame")
            self.bar.setValue(5)
            if not win.closed:
                write_timings(win.session, self.timing, owner._preload, win.styles.pick_frame is not None)
            self._finish()
            return
        if self.task is None:
            from . import pipeline
            self.mark("dialog_shown")
            owner._preload_viewer()
            loader = owner._preload
            self.timing["preloaded_at_request"] = loader.graphics.done() and loader.kernels.done()
            self.task = loader.pool.submit(_read, pipeline.bubble_cache(self.run), self.cancelled)
            return
        if not self.task.done():
            return
        if self.phase == 1:
            self.playback = self.task.result()
            self.mark("playback_verified")
            self.stage(2, "Preparing bubble visibility")
            self.task = owner._preload.pool.submit(_support, self.playback)
            return
        if self.phase == 2:
            self.support = self.task.result()
            self.mark("visibility_ready")
            self.stage(3, "Preparing 3D graphics and playback")
            return
        if self.phase == 3:
            if not (owner._preload.graphics.done() and owner._preload.kernels.done()):
                return
            self.mark("libraries_ready")
            self.cancel_button.setEnabled(False)
            self.stage(4, "Setting up the 3D view")
            return
        self.timer.stop()
        self.window = _create(owner, self.run, self.playback, self.support)
        self.mark("window_created")
        self.playback = self.support = None
        self.stage(5, "Drawing the first frame")
        self.repaint()
        owner._show_viewer(self.window, self.run, self.lease, self.project)
        self.lease = None
        self.timer.start()


def _read(folder, cancelled):
    from ulmvis.measured.rat_playback import RatPlayback
    if not cancelled.is_set():
        return RatPlayback(folder, cancelled=cancelled)


def _support(playback):
    from visibility import evidence
    return evidence(playback.data)


def _create(owner, run, playback, support):
    from datetime import datetime, timezone
    import uuid
    from . import pipeline
    from .config import load_config
    from .run_viewer import RunViewer

    config = load_config(pipeline.CONFIG_NAME, root=run)
    token = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    session = config.path("exports") / ("viewer_" + token)
    return RunViewer(measured=pipeline.bubble_cache(run), vessel_mesh=pipeline.vessel_mesh(run),
                     session=session, run_name=run.name, vessel_note=owner._vessel_note(run),
                     bookmark_file=session.parent / "view_bookmarks.json", prepared=(playback, support))


def write_timings(session, timings, loader, rendered):
    """Local diagnostics only. Preload times can overlap each other and the click."""
    data = dict(milestones_ms=timings, graphics_preload_ms=loader.graphics.result(),
                playback_preload_ms=loader.kernels.result(), rendered=rendered)
    try:
        (Path(session) / "startup.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        log.debug("Cannot save optional startup timings", exc_info=True)
