"""Shared research controls for measured 2D and 3D recordings."""

from __future__ import annotations

import math
import time

import numpy as np
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from .directions import axis_name
from .measurement_overlays import view_plane
from .measurements import Measurements
from .quick_guide import MANUAL
from .view_bookmarks import capture, restore
from .view_triad import Compass

Q = C.Qt


class Research(C.QObject):
    def __init__(self, v, spatial):
        super().__init__(v)
        self.v, self.spatial = v, spatial
        self.name = v.run_name
        self.folder = v.session if spatial else v.exports
        self.folder.mkdir(parents=True, exist_ok=True)
        self.records = Measurements(self)
        self.past, self.future = [], []
        self.replaying = False
        self.last_event = -1
        self.peer = None
        self.raw = False
        self.held = False
        self.digest = None
        self.maps = {}
        self.film = None
        self.track = None
        self.sections_window = None
        v.measure.button.toggled.connect(lambda active: self.dismiss_track() if active else None)
        self.state_note = W.QLabel()
        self.state_note.setTextFormat(Q.TextFormat.PlainText)
        self.state_note.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
        self.state_note.setStyleSheet("color:#9ec4df; font-size:12px; padding:0px 4px;")
        v.centralWidget().layout().addWidget(self.state_note)
        self.compass = Compass(self) if spatial else None
        if not spatial:
            v.canvas.research = self
        self.menu = W.QMenu(v.tools)
        self.menu.setStyleSheet(
            "QMenu{background:#191e2d;color:#ecf0f9;border:1px solid #495069;padding:6px;}"
            "QMenu::item{padding:5px 28px 5px 12px;border-radius:3px;}"
            "QMenu::item:disabled{color:#828da4;}"
            "QMenu::item:selected:enabled{background:#345679;}"
            "QMenu::separator{height:1px;background:#394057;margin:4px 7px;}"
        )
        v.tools.setMenu(self.menu)
        if spatial:
            # Same colours as the parent menu: a submenu does not inherit its style.
            self.view_menu = self.menu.addMenu("View")
            self.view_menu.setStyleSheet(self.menu.styleSheet())
            self.view_menu.addActions(list(v.views.values()))
            self.menu.addSeparator()
        self.back = self.action("Previous view", lambda: self.history(-1), "Alt+Left")
        self.next = self.action("Next view", lambda: self.history(1), "Alt+Right")
        self.action("Centre on selection", self.centre, "F")
        if spatial:
            self.axes = self.action(
                "Coordinate axes",
                lambda: self.compass.setVisible(self.axes.isChecked()),
                check=True,
            )
            self.axes.setChecked(True)
        self.raw_action = self.action(
            "Measured points only\tHold V",
            lambda: self.raw_mode(self.raw_action.isChecked()),
            check=True,
        )
        self.menu.addSeparator()
        from .inspector import auto_enabled, set_auto

        self.action("Track Inspector…", self.inspect, "I")
        self.auto_inspect = self.action(
            "Open inspector on right-click",
            lambda: set_auto(self, self.auto_inspect.isChecked()),
            check=True,
        )
        self.auto_inspect.setChecked(auto_enabled(self))
        self.menu.aboutToShow.connect(lambda: self.auto_inspect.setChecked(auto_enabled(self)))
        self.action("Measurements and CSV…", self.records.dialog, "Ctrl+M")
        self.action("Undo measurement edit", self.records.undo, "Ctrl+Z")
        self.menu.addSeparator()
        if spatial:
            self.action("Linked 2D sections…", self.sections, "Ctrl+2")
        self.compare_action = self.action(
            "Compare windows…" if not spatial else "Compare views or reconstructions…",
            self.compare,
            "Ctrl+Shift+C",
        )
        self.compare_title = self.compare_action.text()
        if spatial:
            from .comparison import report

            self.report = self.action("Compare surface geometry…", lambda: report(self))
            self.report.setVisible(False)
        self.menu.addSeparator()
        self.action("Save project…", lambda: self.project("save"), "Ctrl+S")
        self.action("Open project…", lambda: self.project("open"), "Ctrl+O")
        v.image_button.setToolTip("Save the current view or prepare a figure with a scale and legend (Ctrl+E).")
        v.image_button.clicked.connect(self.save_image)
        G.QShortcut(G.QKeySequence("Ctrl+E"), v, activated=self.save_image)
        self.action("PDF guide", self.help, "Shift+F1")
        self.refresh_history()
        W.QApplication.instance().installEventFilter(self)
        self.pulse = C.QTimer(self)
        self.pulse.timeout.connect(self.status)
        self.pulse.start(175)

    def action(self, name, fn, key=None, check=False):
        a = self.menu.addAction(name)
        if key:
            a.setShortcut(G.QKeySequence(key))
            self.v.addAction(a)
        a.setCheckable(check)

        def run():
            try:
                if self.raw and a != self.raw_action:
                    self.raw_mode(False)
                fn()
            except Exception as ex:
                W.QMessageBox.warning(self.v, name, str(ex))

        a.triggered.connect(run)
        return a

    def help(self):
        G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(MANUAL)))

    def project(self, action):
        from . import projects

        projects.choose(self, action)

    def save_image(self):
        from .image_dialog import save_image

        try:
            save_image(self)
        except Exception as exc:
            W.QMessageBox.warning(self.v, "Cannot save image", str(exc))

    def inspect(self):
        from .inspector import inspect

        inspect(self)

    def dismiss_track(self):
        # A viewer action (e.g. locating a sample) owns the selection change.
        # Detach first because reject() emits finished synchronously.
        if self.track is not None:
            dialog, self.track = self.track, None
            dialog.reject()

    def inspect_pick(self, canvas, point, frame):
        from .inspector import inspect

        try:
            inspect(self, canvas.mapToGlobal(point), int(frame))
        except Exception as error:
            W.QMessageBox.warning(self.v, "Cannot inspect track", str(error))

    def compare(self):
        from .comparison import compare

        compare(self)

    def status(self):
        v = self.v
        if self.spatial and v.closed:
            return
        tag = ["3D" if self.spatial else "2D"]
        if self.raw:
            tag += [
                "Measured only",
                "No trails, interpolation or surface",
                "Release V or use Tools to return",
            ]
        else:
            if self.spatial:
                tag += [
                    v.style_box.currentText(),
                    "Orthographic" if v.plotter.camera.GetParallelProjection() else "Perspective",
                ]
                tag += ["Focus locked" if v._focus_point is not None else "No manual focus"]
                tag += [f"Slice ±{v.slab_depth:.3g} mm" if v.depth_slice else "Full depth"]
                if v.vessel_box.isChecked():
                    tag += [f"Surface {v.vessel_opacity.value()}%"]
                if v.phase:
                    tag += ["Interpolated"]
                if v.color_mode == "branch":
                    tag += ["Branch consensus"]
            else:
                tag += [v.layer.currentText()]
            if v.axis_box.isVisible():
                tag += ["Gold + / Blue − " + axis_name(v.axis_box.vector, v.axis_box.axes)]
            else:
                tag += [(v.colour_picker if self.spatial else v.mode).currentText()]
        if v.measure.active:
            tag += ["Click A / B · 2D projected" if self.spatial and v.measure.projected else "Right-click A / B"]
        if self.spatial and v.heads.text() == "–":
            tag.insert(0, v.device.text())
        if self.peer:
            tag.insert(0, "Linked " + ("A" if self.peer.a is self else "B"))
        msg = "   ·   ".join(tag)
        if msg != self.state_note.toolTip():
            self.state_note.setToolTip(msg)
        self.state_note.setText(
            self.state_note.fontMetrics().elidedText(
                msg, Q.TextElideMode.ElideRight, max(10, self.state_note.width() - 8)
            )
        )

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == C.QEvent.Type.WindowDeactivate and obj is self.v and self.held:
            self.raw_mode(False)
        if kind not in (C.QEvent.Type.KeyPress, C.QEvent.Type.KeyRelease):
            return False
        if event.key() != Q.Key.Key_V or event.isAutoRepeat():
            return False
        # Releasing V must end the temporary view even if another key is held.
        if kind == C.QEvent.Type.KeyRelease and self.held:
            self.raw_mode(False)
            return True
        if event.modifiers() or kind == C.QEvent.Type.KeyRelease:
            return False
        if W.QApplication.activeWindow() != self.v or isinstance(
            W.QApplication.focusWidget(), (W.QLineEdit, W.QAbstractSpinBox)
        ):
            return False
        if not self.raw:
            self.raw_mode(True)
            self.held = self.raw
        return True

    def pause(self):
        if self.spatial:
            self.v._stop_motion()
            self.v.set_playing(False)
        else:
            self.v.playing(False)

    def raw_mode(self, on):
        v = self.v
        self.held = False
        if self.raw == on:
            return
        if on and self.spatial and self.v._film_open:
            return
        self.raw = on
        self.raw_action.setChecked(on)
        if on:
            self.was_playing = v.playing if self.spatial else v.timer.isActive()
            self.pause()
        if self.spatial:
            v.vessel_actor.SetVisibility(not on and v.vessel_box.isChecked())
            v._style_key = None
            v._show_selection()
            if on:
                v.marker.SetVisibility(False)
            v._render()
        else:
            v.canvas.raw = on
            v.canvas.update()
        if not on and self.was_playing and not v.measure.active:
            (v.set_playing if self.spatial else v.playing)(True)
        self.status()

    def raw_image(self, cam, w, h):
        import cv2

        from ulmvis.measured.styles import camera_axes

        from .camera_motion import half_height

        v = self.v
        rows, _, _ = v.data.heads(v.position, 0.0, v.ordered)
        xyz = (rows["p"].astype(float) - cam.focal_point) @ camera_axes(
            cam.position, cam.focal_point, cam.up
        ).T
        scale = h / (2 * half_height(cam))
        ok = np.ones(len(xyz), bool)
        if not cam.parallel_projection:
            z = cam.GetDistance() - xyz[:, 2]
            ok = z > 1.0e-8
            scale = scale * cam.GetDistance() / np.maximum(z, 1.0e-8)
        x = w / 2 + xyz[:, 0] * scale
        y = h / 2 - xyz[:, 1] * scale
        ok &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
        image = np.zeros((h, w, 3), np.uint8)
        image[y[ok].astype(int), x[ok].astype(int)] = (215, 235, 255)
        if h > 650:
            image = cv2.dilate(image, np.ones((2, 2), np.uint8))
        return image, ok.sum()

    def location(self):
        v = self.v
        if self.spatial:
            file, frame = v.data.locate(v.position, v.ordered)
            return dict(
                camera=capture(v),
                plane=view_plane(v.plotter.camera),
                frame=int(frame),
                file=0 if file is None else int(file) + 1,
                phase=float(v.phase),
                depth=v.depth_slice,
                slab=float(v.slab_depth),
            )
        return dict(
            frame=int(v.canvas.frame),
            file=v.loaded_file + 1,
            centre=v.canvas.centre.tolist(),
            zoom=float(v.canvas.zoom),
            flip=v.flip.isChecked(),
        )

    def mark(self, continuous=False):
        if self.replaying or not self.v.isVisible():
            return
        now = time.monotonic()
        prev, self.last_event = self.last_event, now if continuous else -1
        if continuous and now - prev < 0.35:
            return
        item = self.location()
        if not self.past or self.past[-1] != item:
            self.past = (self.past + [item])[-60:]
        self.future = []
        self.refresh_history()

    def refresh_history(self):
        self.back.setEnabled(bool(self.past))
        self.next.setEnabled(bool(self.future))

    def history(self, sign):
        src, dst = (self.past, self.future) if sign < 0 else (self.future, self.past)
        if src:
            dst.append(self.location())
            self.goto(src.pop(), camera_only=True)
        self.refresh_history()

    def goto(self, where, camera_only=False, mark=False):
        if mark:
            self.mark()
        v = self.v
        self.replaying = True
        try:
            if not camera_only:
                self.pause()
            if self.spatial:
                if not camera_only:
                    i = where["file"]
                    with C.QSignalBlocker(v.timeline):
                        v.timeline.setCurrentIndex(v.timeline.findData(bool(i)))
                    v.ordered = bool(i)
                    v.position = v.data.position(i - 1, where["frame"]) if i else where["frame"]
                    v.phase = where.get("phase", 0.0)
                    v._update_slider()
                    v.anchor()
                with C.QSignalBlocker(v.slab):
                    v.slab.setChecked(where["depth"])
                v.depth_slice = where["depth"]
                v._set_slice_depth(where["slab"])
                restore(v, where["camera"])
                v.show_now()
            else:
                v.file.setCurrentIndex(where["file"] - 1)
                if not camera_only:
                    v.seek(where["frame"])
                v.canvas.centre = np.array(where["centre"], float)
                v.canvas.zoom = where["zoom"]
                v.flip.setChecked(where["flip"])
                v.canvas.update()
        finally:
            self.replaying = False

    def align(self, index, sign):
        loc = self.location()
        cam = loc["camera"]
        radius = math.dist(cam["position"], cam["target"])
        cam["position"] = (np.asarray(cam["target"]) + sign * radius * np.eye(3)[index]).tolist()
        cam["up"] = [0.0, 1.0, 0.0] if index == 2 else [0.0, 0.0, 1.0]
        self.goto(loc, True, True)

    def centre(self, point=None):
        v = self.v
        loc = self.location()
        if self.spatial:
            if point is None:
                point = v.marker.position if v.marker.GetVisibility() else v._focus_point
            if point is None:
                v.home("side")
                return
            cam = loc["camera"]
            cam["position"] = (point + np.subtract(cam["position"], cam["target"])).tolist()
            cam["target"] = list(map(float, point))
            cam["focus"] = cam["target"] if v.look != "spectral" else None
        else:
            c = v.canvas
            if point is None and c.selected is not None:
                idx = np.flatnonzero(c.data["group"] == c.selected)
                if len(idx):
                    point = c.data["xy"][
                        idx[np.argmin(np.abs(c.data["frame"][idx].astype(float) - c.frame))]
                    ]
            if point is None:
                c.frame_tracks()
                return
            loc["centre"] = list(map(float, point))
        self.goto(loc, True, True)

    def locate(self, row):
        self.dismiss_track()
        v = self.v
        self.pause()
        if self.spatial:
            d = v.data.data
            item = d.rows[row]
            uid = int(item["uid"])
            block, _ = v.data.track_file(uid)
            frame = int(np.searchsorted(d.frames, row, side="right"))
            v.seek(v.data.position(block, frame) if v.ordered else frame)
            self.centre(item["p"])
            v.fold.setChecked(True)
            v.select(uid)
        else:
            d = v.canvas.data
            v.seek(int(d["frame"][row]))
            v.canvas.selected = int(d["group"][row])
            v.selection.setText(f"Track {d['ids'][v.canvas.selected]}   ·   Frame {v.canvas.frame}")
            self.centre(d["xy"][row])

    def sections(self):
        from .sections import open_sections

        open_sections(self)

    def closing(self):
        if self.peer:
            self.peer.stop(self)
        self.dismiss_track()
        if self.sections_window is not None:
            self.sections_window.close()
        self.pulse.stop()
        W.QApplication.instance().removeEventFilter(self)
        return True
