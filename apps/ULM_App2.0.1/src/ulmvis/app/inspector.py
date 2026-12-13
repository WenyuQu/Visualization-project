"""One row per observed sample. Gaps never become implicit measured steps."""

from __future__ import annotations

import csv

import numpy as np
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from .measurements import csv_text

AUTO_KEY = "viewer/trackInspectorOnRightClick"


def auto_enabled(owner):
    return owner.v.guide_button.settings.value(AUTO_KEY, True, type=bool)


def set_auto(owner, enabled):
    # One local user preference for every viewer, independent of the open dataset.
    settings = owner.v.guide_button.settings
    settings.setValue(AUTO_KEY, bool(enabled))
    settings.sync()
    for window in W.QApplication.topLevelWidgets():
        research = getattr(window, "research", None)
        if research and hasattr(research, "auto_inspect"):
            research.auto_inspect.setChecked(bool(enabled))
            if research.track is not None:
                with C.QSignalBlocker(research.track.opt_out):
                    research.track.opt_out.setChecked(not enabled)


def analyse(frames, positions, hz, first=1):
    frames = np.asarray(frames, dtype=np.int64)
    xyz = np.asarray(positions, float)
    if not len(frames) or len(xyz) != len(frames) or not np.isfinite(hz) or hz <= 0:
        raise ValueError("Check the sampling rate and positions.")
    gap = np.r_[0, np.diff(frames)]
    distance = np.r_[np.nan, np.linalg.norm(np.diff(xyz, axis=0), axis=1)]
    distance[gap != 1] = np.nan
    return dict(
        time=(frames - first) / hz,
        step=distance,
        speed=distance * hz,
        gaps=np.maximum(0, gap - 1),
        path=float(np.nansum(distance)),
        net=float(np.linalg.norm(xyz[-1] - xyz[0])),
    )


def rows_for(owner):
    v = owner.v
    key = v.selected if owner.spatial else v.canvas.selected
    if key is None:
        raise ValueError(
            "Exit Measure distance and right-click a bubble, or locate a track from Direction map."
        )
    if owner.spatial:
        d = v.data.data
        idx = np.flatnonzero(d.rows["uid"] == key)
        xyz = d.rows["p"][idx].astype(float)
        frames = np.searchsorted(d.frames, idx, side="right")
        block, uid = v.data.track_file(key)
        hz = float(v.data.sequence.rates[block])
        first = 1
        name = v.data.names[block]
        axes = "XYZ"
    else:
        d = v.canvas.data
        idx = np.flatnonzero(d["group"] == key)
        frames = d["frame"][idx].astype(np.int64)
        xyz = d["xy"][idx].astype(float)
        hz, first = v.info["fps"], v.info["first"]
        uid, block = d["ids"][key], v.file.currentIndex()
        name = v.info["name"]
        axes = v.axis_box.axes
    return dict(
        **analyse(frames, xyz, hz, first),
        xyz=xyz,
        frames=frames,
        indices=idx,
        axes=axes,
        file=block + 1,
        name=name,
        uid=str(uid),
        hz=hz,
        run=owner.name,
    )


def table(data):
    yield [
        "run",
        "file_number",
        "file",
        "track",
        "frame",
        "relative_s",
        *[x + "_mm" for x in data["axes"]],
        "step_mm",
        "speed_mm_s",
        "missing_before",
    ]
    for i, frame in enumerate(data["frames"]):
        row = [
            csv_text(data["run"]),
            data["file"],
            csv_text(data["name"]),
            csv_text(data["uid"]),
            int(frame),
            data["time"][i],
        ]
        yield row + [
            *data["xyz"][i],
            *[v if np.isfinite(v) else "" for v in (data["step"][i], data["speed"][i])],
            int(data["gaps"][i]),
        ]


def save(data, path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(table(data))


class Trace(W.QWidget):
    def __init__(self, data):
        super().__init__()
        self.d = data
        self.active = 0
        self.axis = 0
        self.setMinimumHeight(146)

    def paintEvent(self, event):
        d = self.d
        axis = [(0, 1), (0, 2), (1, 2)][self.axis]
        xy = d["xyz"][:, axis]
        frame = d["frames"]
        w, h = self.width(), self.height()
        with G.QPainter(self) as p:
            p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
            p.fillRect(self.rect(), G.QColor("#0b101d"))
            p.setPen(G.QColor("#bdcce4"))
            p.drawText(16, 24, "Recorded path   ·   " + " / ".join(d["axes"][k] for k in axis))
            p.drawText(w // 2, 24, "Speed   ·   mm/s")
            factor = min(
                (w * 0.42) / (np.ptp(xy[:, 0]) or 1.0e-12), (h - 85) / (np.ptp(xy[:, 1]) or 1.0e-12)
            )
            path = (xy - (xy.max(0) + xy.min(0)) / 2) * [factor, -factor] + [w * 0.23, h * 0.53]
            speed = d["speed"]
            top = np.nanmax(speed, initial=0.0) or 1.0
            x = w * 0.54 + (frame - frame[0]) / max(1, frame[-1] - frame[0]) * (0.42 * w)
            curve = np.column_stack((x, h - 34 - (h - 87) * speed / top))
            p.setPen(G.QColor("#808fa8"))
            if np.isfinite(speed).any():
                p.drawText(w // 2, 48, f"{top:.3g}")
                p.drawText(w // 2, h - 31, "0")
                p.drawLine(int(w * 0.54), h - 32, int(w * 0.96), h - 32)
                p.drawText(int(w * 0.54), h - 10, f"Frame {frame[0]}  →  {frame[-1]}")
            else:
                p.drawText(
                    C.QRect(w // 2, 34, w // 2 - 15, h - 46),
                    C.Qt.AlignmentFlag.AlignCenter | C.Qt.TextFlag.TextWordWrap,
                    "Speed needs observations in two consecutive frames.",
                )
            for points in [path, curve]:
                prev = None
                p.setPen(G.QPen(G.QColor("#62dcd5"), 1.5))
                for i, (u, v) in enumerate(points):
                    if not np.isfinite(v):
                        prev = None
                        continue
                    pt = C.QPointF(u, v)
                    if prev is not None and frame[i] - frame[i - 1] == 1:
                        p.drawLine(prev, pt)
                    p.drawEllipse(pt, 1.7, 1.7)
                    prev = pt
                if self.active >= 0 and np.isfinite(points[self.active]).all():
                    p.setPen(G.QPen(G.QColor("#ffd17a"), 2))
                    p.drawEllipse(C.QPointF(*points[self.active]), 6, 6)


class Inspector(W.QDialog):
    def __init__(self, owner, frame=None):
        super().__init__(owner.v)
        self.setWindowFlag(C.Qt.WindowType.Tool)
        self.setAttribute(
            C.Qt.WidgetAttribute.WA_DontShowOnScreen,
            owner.v.testAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen),
        )
        self.owner = owner
        self.data = d = rows_for(owner)
        self.resize(850, 655)
        self.setWindowTitle("Track Inspector")
        self.setStyleSheet("""
            QDialog { background:#141826; }
            QLabel, QCheckBox { background:transparent; color:#c4d2e7; }
            QTableWidget { background:#0d1320; alternate-background-color:#111c2d;
                color:#deebfc; border:1px solid #2e4056; selection-background-color:#205470;
                selection-color:#ffffff; gridline-color:#263245; }
            QHeaderView::section { background:#202d44; border:0; padding:4px; color:#badafa; }
            QCheckBox::indicator { width:14px; height:14px; border:1px solid #708298;
                border-radius:3px; background:#101a2b; }
            QCheckBox::indicator:checked { background:#73e5d0; border:2px solid #236a68; }
            QPushButton#locate { background:#215951; color:#cefff4; border-color:#47857b; }
        """)
        layout = W.QVBoxLayout(self)
        title = W.QLabel(
            f"Track {d['uid']}   ·   File {d['file']}   ·   {d['hz']:g} Hz   ·   {len(d['frames'])} observation{'s' if len(d['frames']) != 1 else ''}"
        )
        title.setStyleSheet("font-size:18px;color:#9ed2ff;font-weight:bold;")
        title.setWordWrap(True)
        layout.addWidget(title)
        valid = np.isfinite(d["speed"])
        avg = f"{np.nanmedian(d['speed']):.4g} mm/s" if valid.any() else "unknown"
        summary = W.QLabel(
            f"Median speed {avg}   ·   Observed path {d['path']:.5g} mm   ·   Net {d['net']:.5g} mm   ·   Missing frames {d['gaps'].sum()}"
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)
        self.trace = Trace(d)
        layout.addWidget(self.trace, 5)
        listing = self.listing = W.QTableWidget()
        listing.setAlternatingRowColors(True)
        listing.setShowGrid(False)
        listing.setMinimumHeight(96)
        listing.verticalHeader().hide()
        rows = table(d)
        labels = next(rows)[4:]
        listing.setColumnCount(len(labels))
        listing.setHorizontalHeaderLabels(labels)
        listing.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        listing.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        listing.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        listing.setRowCount(len(d["frames"]))
        for i, row in enumerate(rows):
            for j, item in enumerate(row[4:]):
                text = f"{item:.6g}" if isinstance(item, float) else str(item)
                listing.setItem(i, j, W.QTableWidgetItem(text))
        listing.horizontalHeader().setMinimumSectionSize(63)
        listing.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        listing.setHorizontalHeaderLabels(
            ["Frame", "Time (s)", *[a + " (mm)" for a in d["axes"]], "Step (mm)", "mm/s", "Gap"]
        )
        listing.currentCellChanged.connect(self.update_row)
        listing.cellDoubleClicked.connect(self.jump)
        if frame is None:
            v = owner.v
            frame = v.data.locate(v.position, v.ordered)[1] if owner.spatial else v.canvas.frame
        self.focus_row(frame)
        layout.addWidget(listing, 4)
        note = W.QLabel(
            "Time from file start. The first sample and samples after gaps have no step speed."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.opt_out = W.QCheckBox("Don't show again on right-click")
        self.opt_out.setToolTip(
            "You can still press I. Change this later in Tools → Open inspector on right-click."
        )
        self.opt_out.setChecked(not auto_enabled(owner))
        self.opt_out.toggled.connect(lambda checked: set_auto(owner, not checked))
        layout.addWidget(self.opt_out)
        bar = W.QHBoxLayout()
        layout.addLayout(bar)
        if owner.spatial:
            picker = W.QComboBox()
            picker.addItems(["X / Y", "X / Z", "Y / Z"])
            picker.currentIndexChanged.connect(self.change_axis)
            bar.addWidget(picker)
        bar.addStretch()
        for name, action in (
            ("Locate sample", self.jump),
            ("Export CSV", self.write),
            ("Done", self.accept),
        ):
            b = W.QPushButton(name)
            if name == "Locate sample":
                b.setObjectName("locate")
            b.clicked.connect(action)
            bar.addWidget(b)
        self.setSizeGripEnabled(True)
        size = owner.v.screen().availableGeometry().size()
        self.resize(min(850, size.width() - 40), min(655, size.height() - 76))

    def focus_row(self, frame):
        idx = int(np.argmin(np.abs(self.data["frames"] - int(frame))))
        self.listing.setCurrentCell(idx, 0)
        self.listing.selectRow(idx)
        self.listing.scrollToItem(
            self.listing.item(idx, 0), W.QAbstractItemView.ScrollHint.PositionAtCenter
        )

    def show_beside(self, click):
        # All sizes here use Qt logical pixels, including on mixed-DPI desktops.
        screen = G.QGuiApplication.screenAt(click) or self.owner.v.screen()
        safe = screen.availableGeometry().adjusted(14, 40, -14, -16)
        canvas = self.owner.v.plotter if self.owner.spatial else self.owner.v.canvas
        area = C.QRect(canvas.mapToGlobal(C.QPoint()), canvas.size()).intersected(safe)
        if not area.isValid():
            area = safe
        self.resize(
            min(safe.width(), max(610, min(800, round(area.width() * 0.46)))),
            min(safe.height(), max(465, min(645, round(area.height() * 0.75)))),
        )
        self.ensurePolished()
        self.layout().activate()
        width, height = self.width(), self.height()
        x = area.left() + 12 if click.x() >= area.center().x() else area.right() - width - 12
        y = area.top() + 12 if click.y() >= area.center().y() else area.bottom() - height - 12
        if x - 16 <= click.x() <= x + width + 16 and y - 22 <= click.y() <= y + height + 22:
            x = safe.left() if click.x() > safe.center().x() else safe.right() - width
            y = safe.top() if click.y() > safe.center().y() else safe.bottom() - height
        self.move(
            max(safe.left(), min(x, safe.right() - width)),
            max(safe.top(), min(y, safe.bottom() - height)),
        )
        self.setAttribute(C.Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.show()
        self.listing.scrollToItem(
            self.listing.currentItem(), W.QAbstractItemView.ScrollHint.PositionAtCenter
        )

    def change_axis(self, index):
        self.trace.axis = index
        self.trace.update()

    def update_row(self, i, *_):
        self.trace.active = i
        self.trace.update()

    def jump(self, *_):
        if self.listing.currentRow() >= 0:
            self.owner.locate(int(self.data["indices"][self.listing.currentRow()]))
            if self.isVisible():
                self.accept()

    def write(self):
        name, _ = W.QFileDialog.getSaveFileName(
            self, "Save track", str(self.owner.folder / "track.csv"), "CSV (*.csv)"
        )
        if name:
            try:
                save(self.data, name)
            except OSError as e:
                W.QMessageBox.warning(self, "Cannot export", str(e))


def dismiss(owner):
    if owner.track is not None:
        owner.track.reject()


def inspect(owner, click=None, frame=None):
    """An automatic, modeless inspection never interrupts playback or the next pick."""
    v = owner.v
    key = v.selected if owner.spatial else v.canvas.selected
    if key is None or (click is not None and (v.measure.active or not auto_enabled(owner))):
        dismiss(owner)
        if click is None and key is None:
            W.QMessageBox.information(
                v,
                "Track Inspector",
                "Exit Measure distance and right-click a bubble to select it first.",
            )
        return
    if click is None:
        owner.pause()
    if owner.track is not None and owner.track.track_key == key:
        dlg = owner.track
        if frame is not None:
            dlg.focus_row(frame)
    else:
        dismiss(owner)
        dlg = Inspector(owner, frame)
        dlg.track_key = key
        owner.track = dlg

        def finished(*_):
            if owner.track is dlg:
                owner.track = None
            dlg.deleteLater()

        dlg.finished.connect(finished)
    if click is None:
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
    else:
        dlg.show_beside(click)
