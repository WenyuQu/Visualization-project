"""Linked orthogonal views of one recorded frame, with source-row picking."""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from .measurement_overlays import scale_label, scale_length

Q = C.Qt
PLANES = ((0, 2, 1), (1, 2, 0), (0, 1, 2))
COLOURS = ("#ffcf62", "#57d3ff", "#bdabda")
INK = "#dcecff"
MINT = "#7ee8d1"


def frame_indices(playback, position, ordered):
    """Original dataset row numbers, including in File order and after a gap."""
    block, frame = playback.locate(position, ordered)
    first, stop = playback.data.frames[frame - 1 : frame + 1]
    indices = np.arange(first, stop, dtype=np.int64)
    if block is not None:
        uid = playback.data.rows["uid"][first:stop]
        if len(playback.ends):
            lo = playback.ends[block - 1] if block else -1
            active = (uid > lo) & (uid <= playback.ends[block])
        else:
            active = uid // 100000 == block + 1
        indices = indices[active]
    return indices


def section_rows(xyz, anchor, normal, thickness):
    """Half-open physical slab. No density threshold, track vote or interpolation."""
    z = xyz[:, normal]
    return np.flatnonzero(
        (z >= anchor[normal] - thickness / 2) & (z < anchor[normal] + thickness / 2)
    )


class Panel(W.QWidget):
    def __init__(self, link, plane):
        super().__init__(link)
        self.link = link
        self.axes = plane
        self.setMinimumSize(208, 199)
        self.setMouseTracking(True)
        self.setCursor(Q.CursorShape.CrossCursor)
        self.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Expanding)
        self.setToolTip(
            "Click a dot to locate it in 3D. Click a gap to move the crosshair. Scroll to zoom all three views."
        )

    def sync(self):
        link = self.link
        u, v, n = self.axes
        self.indices = section_rows(link.xyz, link.anchor, n, link.thick.value())
        self.update()

    def projection(self):
        link = self.link
        u, v, _ = self.axes
        area = C.QRectF(8, 35, self.width() - 16, self.height() - 72)
        unit = min(area.width(), area.height()) / link.field * link.zoom
        sign = 1 if v == 2 else -1
        scale = np.array([unit, sign * unit])
        mid = np.array([area.center().x(), area.center().y()])
        centre = link.anchor if link.zoom > 1 else link.centre
        offset = mid - centre[[u, v]] * scale
        return area, offset, scale

    def paintEvent(self, event):
        link = self.link
        u, v, n = self.axes
        area, offset, scale = self.projection()
        mark = offset + link.anchor[[u, v]] * scale
        xy = offset + link.xyz[self.indices][:, [u, v]] * scale
        names = "XYZ"
        with G.QPainter(self) as p:
            p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
            p.fillRect(self.rect(), G.QColor("#090e1a"))
            p.setPen(G.QColor(INK))
            p.drawText(
                12, 22, f"{names[u]}–{names[v]}    ·    {names[n]} = {link.anchor[n]:.4g} mm"
            )
            p.save()
            p.setClipRect(area)
            p.setPen(G.QPen(G.QColor("#3f716e"), 1, Q.PenStyle.DashLine))
            p.drawLine(C.QPointF(mark[0], area.top()), C.QPointF(mark[0], area.bottom()))
            p.drawLine(C.QPointF(area.left(), mark[1]), C.QPointF(area.right(), mark[1]))
            visible = (
                (xy[:, 0] >= area.left())
                & (xy[:, 0] <= area.right())
                & (xy[:, 1] >= area.top())
                & (xy[:, 1] <= area.bottom())
            )
            hue = link.hue[self.indices]
            dot = max(2.0, min(5.0, link.zoom**0.5 * 2.5))
            for k, colour in enumerate(COLOURS):
                points = xy[visible & (hue == k)]
                if not len(points):
                    continue
                pen = G.QPen(G.QColor(colour), dot)
                pen.setCapStyle(Q.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawPoints(G.QPolygonF([C.QPointF(x, y) for x, y in points]))
            p.setPen(G.QPen(G.QColor("#ffffff"), 1.6))
            if link.viewer.selected is not None:
                for x, y in xy[link.ids[self.indices] == link.viewer.selected]:
                    p.drawEllipse(C.QPointF(x, y), 6, 6)
            p.setPen(G.QPen(G.QColor(MINT), 1.5))
            p.drawEllipse(C.QPointF(*mark), 4, 4)
            p.restore()
            p.setPen(G.QColor("#94a9c4"))
            nvisible = int(visible.sum())
            arrow = "↓" if v == 2 else "↑"
            p.drawText(
                12, self.height() - 14, f"{names[u]}→ {names[v]}{arrow}    {nvisible:,} points"
            )
            mm, pixels = scale_length(self.height() / scale[0], self.width(), self.height())
            x = self.width() - 14
            p.setPen(G.QPen(G.QColor(INK), 2))
            p.drawLine(x - round(pixels), self.height() - 10, x, self.height() - 10)
            p.drawText(
                C.QRect(x - 93, self.height() - 31, 93, 17),
                Q.AlignmentFlag.AlignRight | Q.AlignmentFlag.AlignVCenter,
                scale_label(mm),
            )

    def wheelEvent(self, event):
        sign = event.angleDelta().y() or event.pixelDelta().y()
        if sign:
            self.link.set_zoom(self.link.zoom * (1.25 if sign > 0 else 0.8))
        event.accept()

    def mousePressEvent(self, event):
        if event.button() != Q.MouseButton.LeftButton:
            return
        area, offset, scale = self.projection()
        if not area.contains(event.position()):
            return
        u, v, n = self.axes
        link = self.link
        pointer = np.array(event.position().toTuple())
        delta = offset + link.xyz[self.indices][:, [u, v]] * scale - pointer
        dist2 = np.sum(delta * delta, axis=1)
        if len(dist2) and dist2.min() <= 8**2:
            # Prefer an observation near the cut plane for coincident dots.
            depth = np.abs(link.xyz[self.indices, n] - link.anchor[n])
            index = self.indices[np.lexsort((depth, dist2))[0]]
            link.pick(int(index))
        else:
            target = link.anchor.copy()
            target[[u, v]] = (pointer - offset) / scale
            link.pin(target)


class Sections(W.QDialog):
    """A non-blocking companion to the viewer. Only visible frames incur work."""

    def __init__(self, owner):
        super().__init__(owner.v)
        self.owner, self.viewer = owner, owner.v
        self.setWindowTitle("2D sections   |   Current recorded frame")
        self.setAttribute(
            Q.WidgetAttribute.WA_DontShowOnScreen,
            owner.v.testAttribute(Q.WidgetAttribute.WA_DontShowOnScreen),
        )
        self.setStyleSheet("""
            QDialog { background:#121622; }
            QLabel { background:transparent; color:#c1cee2; font-size:13px; }
            QLabel#name { color:#8be8d6; font-size:16px; font-weight:600; }
            QDoubleSpinBox { background:#202a3b; border:1px solid #435471; border-radius:4px; padding:5px; color:#e3edff; }
            QPushButton:checked { color:#baf9e7; background:#154740; border-color:#549b88; }
        """)
        bounds = np.asarray(self.viewer.data.data.meta["world_bounds"], float)
        self.centre = bounds.mean(0)
        self.field = max(float(np.ptp(bounds, axis=0).max()) * 1.06, 1.0e-4)
        self.zoom = 1.0
        self.anchor = self.centre.copy()
        self.last = None
        area = self.viewer.screen().availableGeometry()
        self.resize(min(1170, area.width() - 50), min(592, area.height() - 85))
        body = W.QVBoxLayout(self)
        body.setContentsMargins(15, 13, 15, 12)
        body.setSpacing(10)
        top = W.QHBoxLayout()
        body.addLayout(top)
        title = W.QLabel("Linked sections")
        title.setObjectName("name")
        top.addWidget(title)
        top.addStretch()
        top.addWidget(W.QLabel("Thickness"))
        self.thick = W.QDoubleSpinBox()
        self.thick.setDecimals(4)
        self.thick.setSuffix(" mm")
        self.thick.setRange(0.0001, max(0.0001, self.field * 2))
        self.thick.setSingleStep(max(0.0001, round(self.field / 100, 4)))
        self.thick.setValue(self.field * 0.075)
        self.thick.setKeyboardTracking(False)
        top.addWidget(self.thick)
        self.follow = W.QPushButton("Follow 3D focus")
        self.follow.setCheckable(True)
        self.follow.setChecked(True)
        self.follow.setToolTip(
            "Follow the picked focus, or the camera target when no focus is set."
        )
        top.addWidget(self.follow)
        self.bubble = W.QPushButton("Selected bubble")
        self.bubble.setToolTip(
            "Place all three cuts at the selected track's recorded position in this frame."
        )
        top.addWidget(self.bubble)
        self.fit = W.QPushButton("Fit")
        top.addWidget(self.fit)
        views = W.QHBoxLayout()
        views.setSpacing(6)
        body.addLayout(views, 1)
        self.panels = [Panel(self, p) for p in PLANES]
        for panel in self.panels:
            views.addWidget(panel, 1)
        self.readout = W.QLabel()
        self.readout.setWordWrap(True)
        body.addWidget(self.readout)
        bar = W.QHBoxLayout()
        body.addLayout(bar)
        self.play = W.QPushButton("Play")
        bar.addWidget(self.play)
        self.play.clicked.connect(self.toggle)
        self.slider = W.QSlider(Q.Orientation.Horizontal)
        bar.addWidget(self.slider, 1)
        self.slider.valueChanged.connect(self.seek)
        self.frame_label = W.QLabel()
        bar.addWidget(self.frame_label)
        close = W.QPushButton("Close")
        close.clicked.connect(self.reject)
        bar.addWidget(close)
        for button in self.findChildren(W.QPushButton):
            button.setAutoDefault(False)
        self.hint = W.QLabel(
            "Click a dot to locate it in 3D. Click a gap to move the cuts. Scroll to zoom. Only recorded positions in this frame are shown."
        )
        self.hint.setWordWrap(True)
        body.addWidget(self.hint)
        self.follow.toggled.connect(self.refresh)
        self.thick.setFocusPolicy(Q.FocusPolicy.ClickFocus)
        self.play.setFocusPolicy(Q.FocusPolicy.StrongFocus)
        self.thick.valueChanged.connect(self.refresh)
        self.bubble.clicked.connect(self.pin_bubble)
        self.fit.clicked.connect(lambda: self.set_zoom(1.0))
        self.play.setFocus()
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(40)
        self.refresh()

    def toggle(self):
        self.viewer.toggle_play()
        self.refresh()

    def seek(self, position):
        self.viewer.seek(position)
        self.refresh()

    def set_zoom(self, z):
        self.zoom = min(80.0, max(1.0, float(z)))
        self.fit.setText("Fit" if self.zoom == 1 else f"Fit · {self.zoom:.1f}×")
        for p in self.panels:
            p.update()

    def pin(self, point):
        with C.QSignalBlocker(self.follow):
            self.follow.setChecked(False)
        self.anchor = np.asarray(point, float).copy()
        self.refresh()

    def pin_bubble(self):
        if len(self.active):
            self.pin(self.xyz[self.active[0]])

    def pick(self, index):
        point = self.xyz[index].copy()
        row = int(self.indices[index])
        self.owner.locate(row)
        self.pin(point)

    def refresh(self, *_):
        from .directions import axis_name

        v = self.viewer
        if v.closed:
            return
        if self.follow.isChecked():
            point = v._focus_point if v._focus_point is not None else v.plotter.camera.focal_point
            self.anchor = np.asarray(point, float).copy()
        key = (
            v.position,
            v.ordered,
            tuple(self.anchor),
            self.thick.value(),
            v.selected,
            v.playing,
            id(v.styles.axis_labels),
        )
        if self.last == key:
            return
        self.last = key
        self.indices = frame_indices(v.data, v.position, v.ordered)
        items = v.data.data.rows[self.indices]
        self.xyz = items["p"].astype(float)
        self.ids = items["uid"]
        labels = v.styles.axis_labels
        self.hue = np.minimum(items["hue"] if labels is None else labels[self.ids], 2)
        self.active = np.flatnonzero(self.ids == v.selected) if v.selected is not None else []
        self.bubble.setEnabled(bool(len(self.active)))
        block, frame = v.data.locate(v.position, v.ordered)
        source = "Frame overlay" if block is None else f"File {block + 1}"
        with C.QSignalBlocker(self.slider):
            self.slider.setRange(1, v.frames())
            self.slider.setValue(v.position)
        self.frame_label.setText(
            f"{source}    ·    Frame {frame} / {v.data.frames(False) if block is None else v.data.file_frames(block)}"
        )
        self.play.setText("Pause" if v.playing else "Play")
        axis = axis_name(v.axis_box.vector, "XYZ")
        self.readout.setText(
            f'<span style="color:#ffcf62">● Along</span> &nbsp; <span style="color:#57d3ff">● Against</span> &nbsp; <span style="color:#bdabda">● Uncertain</span>  ·  Individual tracks  ·  Axis {axis}'
        )
        for p in self.panels:
            p.sync()

    def done(self, result):
        self.timer.stop()
        super().done(result)


def open_sections(owner):
    if owner.sections_window is None:
        owner.pause()
        dlg = Sections(owner)
        owner.sections_window = dlg

        def closed(_):
            owner.sections_window = None
            dlg.deleteLater()

        dlg.finished.connect(closed)
    dlg = owner.sections_window
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
