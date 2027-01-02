"""Editable measurement records in calibrated world coordinates."""

from __future__ import annotations

import csv
import json
import math
from copy import deepcopy

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W


def csv_text(name):
    return "'" + name if str(name).lstrip().startswith(("=", "+", "-", "@")) else name


class Measurements:
    def __init__(self, owner):
        self.owner = owner
        self.tool = owner.v.measure
        self.saved = []
        self.history = []
        self.overlays = []
        self.active_name = None
        self.current_context = None
        self.active_method = None
        self.tool.records = self
        self.drag = None
        self.tool.changed.connect(self.changed)
        self.manage = W.QPushButton("Measurements…")
        self.manage.clicked.connect(self.dialog)
        self.tool.layout().addWidget(self.manage)
        self.tool.note.setToolTip(
            "Right-drag a completed endpoint to correct it. Ctrl+Z undoes an edit."
        )

    def changed(self):
        if len(self.tool.points) == 2 and not self.current_context:
            self.current_context = self.owner.location()
            self.active_method = self.tool.target.currentData() if self.owner.spatial else "planar"
        if not self.tool.points:
            self.current_context = None
            self.active_name = None
        self.manage.setText(f"Measurements ({len(self.saved) + int(len(self.tool.points) == 2)})…")

    def active(self):
        t = self.tool
        if len(t.points) != 2:
            return None
        return dict(
            name=self.active_name or f"Line {len(self.saved) + 1}",
            points=t.points,
            sources=t.sources,
            visible=True,
            method=self.active_method
            or (
                "plane"
                if t.projected
                else "planar"
                if not self.owner.spatial
                else t.target.currentData()
            ),
            context=self.current_context or self.owner.location(),
        )

    def all(self):
        row = self.active()
        return self.saved + ([row] if row else [])

    def remember(self):
        self.history = (
            self.history
            + [
                (
                    deepcopy(self.saved),
                    self.tool.points,
                    self.tool.sources,
                    self.tool.target.currentIndex(),
                    self.active_name,
                    deepcopy(self.current_context),
                    self.owner.v._plane_at_pick if self.owner.spatial else None,
                )
            ]
        )[-32:]

    def archive(self):
        if row := self.active():
            self.saved.append(row)
        self.current_context = self.active_name = None

    def undo(self):
        if self.history:
            rows, p, s, idx, name, context, plane = self.history.pop()
            with C.QSignalBlocker(self.tool.target):
                self.tool.target.setCurrentIndex(idx)
            self.tool.projected = self.tool.target.currentData() == "plane"
            self.active_method = self.tool.target.currentData() if self.owner.spatial else "planar"
            self.saved = rows
            self.tool.points, self.tool.sources = p, s
            self.active_name, self.current_context = name, context
            if self.owner.spatial:
                self.owner.v._plane_at_pick = plane
            self.tool._refresh()

    def update(self, camera, width, height):
        from .distance_tool import distance_label
        from .measurement_overlays import DistanceOverlay, on_same_plane, view_plane

        while len(self.overlays) < len(self.saved):
            self.overlays.append(DistanceOverlay(self.owner.v.plotter.renderer))
        active = self.owner.v.distance_overlay
        occupied = [active.box] if getattr(active, "box", None) else []
        for i, overlay in enumerate(self.overlays):
            if i >= len(self.saved) or not self.saved[i]["visible"] or self.owner.raw:
                overlay.update(camera, width, height, (), "")
                continue
            row = self.saved[i]
            p = tuple(map(tuple, row["points"]))
            kind = "3D"
            if row["method"] == "plane":
                kind = (
                    "2D"
                    if on_same_plane(row["context"].get("plane"), view_plane(camera))
                    else "2D original"
                )
            overlay.update(
                camera,
                width,
                height,
                p,
                f"{row['name']} · {kind}   {distance_label(math.dist(*p))}",
                occupied,
            )

    def start_drag(self, xy, pixels):
        self.drag = None
        if self.tool.active and len(self.tool.points) == 2 and len(pixels) == 2:
            d = [math.dist(xy, p) for p in pixels]
            if min(d) <= 11:
                self.drag = d.index(min(d))
                return True
        return False

    def finish_drag(self, position, source=""):
        if self.drag is None or len(self.tool.points) != 2:
            return
        self.remember()
        i, self.drag = self.drag, None
        p, s = list(self.tool.points), list(self.tool.sources)
        p[i] = self.tool._position(position)
        s[i] = source
        self.tool.points, self.tool.sources = tuple(p), tuple(s)
        self.current_context = self.owner.location()
        self.tool._refresh()

    def load(self, rows):
        self.history = []
        self.saved = deepcopy(rows)
        self.drag = None
        self.tool.clear()

    def export(self, path):
        with open(path, "w", encoding="utf-8-sig", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(
                [
                    "name",
                    "method",
                    "distance_mm",
                    "frame",
                    "file",
                    "a_mm",
                    "b_mm",
                    "source_a",
                    "source_b",
                    "view_json",
                    "run",
                ]
            )
            for r in self.all():
                c = r["context"]
                out.writerow(
                    [
                        csv_text(r["name"]),
                        r["method"],
                        math.dist(*r["points"]),
                        c["frame"],
                        c["file"],
                        *map(json.dumps, r["points"]),
                        *r["sources"],
                        json.dumps(c, ensure_ascii=False),
                        csv_text(self.owner.name),
                    ]
                )

    def dialog(self):
        t = self.tool
        self.owner.pause()
        self.archive()
        t.clear()
        d = W.QDialog(self.owner.v)
        d.setWindowTitle("Measurements")
        box = W.QVBoxLayout(d)
        box.addWidget(W.QLabel("Check to show a line. Edit restores the recorded camera and time."))
        listing = W.QListWidget()
        listing.setMinimumSize(420, 195)
        box.addWidget(listing)

        def refresh():
            with C.QSignalBlocker(listing):
                listing.clear()
                for row in self.saved:
                    item = W.QListWidgetItem(
                        f"{row['name']}  ·  {row['method']}  ·  {math.dist(*row['points']):.5g} mm  ·  Frame {row['context']['frame']}"
                    )
                    item.setCheckState(
                        C.Qt.CheckState.Checked if row["visible"] else C.Qt.CheckState.Unchecked
                    )
                    listing.addItem(item)
                listing.setCurrentRow(0)
            t._refresh()

        def visible(item):
            self.remember()
            self.saved[listing.row(item)]["visible"] = item.checkState() == C.Qt.CheckState.Checked
            t.changed.emit()

        listing.itemChanged.connect(visible)

        def act(key):
            i = listing.currentRow()
            if key == "Export CSV":
                path, _ = W.QFileDialog.getSaveFileName(
                    d,
                    "Save measurements",
                    str(self.owner.folder / "measurements.csv"),
                    "CSV (*.csv)",
                )
                if path:
                    try:
                        self.export(path)
                    except OSError as e:
                        W.QMessageBox.warning(d, "Export failed", str(e))
                return
            if i < 0:
                return
            r = self.saved[i]
            self.remember()
            if key == "Rename":
                name, ok = W.QInputDialog.getText(d, "Rename line", "Name", text=r["name"])
                if ok and name.strip():
                    r["name"] = name.strip()[:64]
            elif key == "Delete":
                self.saved.pop(i)
            elif key == "Edit":
                self.owner.goto(r["context"])
                t.button.setChecked(True)
                t.target.setCurrentIndex(max(0, t.target.findData(r["method"])))
                self.saved.pop(i)
                self.active_name = r["name"]
                self.current_context = r["context"]
                self.active_method = r["method"]
                if self.owner.spatial:
                    self.owner.v._plane_at_pick = self.current_context["plane"]
                t.points, t.sources = tuple(map(tuple, r["points"])), tuple(r["sources"])
                t._refresh()
                d.accept()
                return
            refresh()

        bar = W.QHBoxLayout()
        box.addLayout(bar)
        for name in ("Edit", "Rename", "Delete", "Export CSV", "Done"):
            b = W.QPushButton(name)
            b.clicked.connect(d.accept if name == "Done" else lambda _, k=name: act(k))
            bar.addWidget(b)
        refresh()
        d.exec()
