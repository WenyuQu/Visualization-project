"""Build and export cumulative maps without changing the playback camera or calibration."""
from __future__ import annotations

import json
import numpy as np
from pathlib import Path

from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from . import direction_maps as maps
from .directions import DirectionBox, map_bin, contributors


class MapJob(C.QThread):
    progress = C.Signal(str)

    def __init__(self, inputs, parent):
        super().__init__(parent)
        self.inputs = inputs
        self.hues=parent.hues
        self.result = self.error = None

    def run(self):
        try:
            meta, grids = maps.compute(*self.inputs, progress=self.progress.emit,hues=self.hues)
            self.progress.emit("Drawing the map…")
            self.result = meta, grids, maps.render(meta, grids)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


def numbers(text):
    if not text.strip():
        return []
    try:
        return [float(item.strip()) for item in text.split(",")]
    except ValueError as exc:
        raise ValueError("Enter numbers separated by commas. Use a decimal point for fractions.") from exc


def listed(values):
    return ", ".join(f"{x:.10g}" for x in values)


class MapImage(W.QWidget):
    """Paint just the visible area at high zoom, without a second large bitmap."""
    pix = None
    selected = C.Signal(float,float)
    cross = None
    anchors = ()

    def mousePressEvent(self, e):
        if self.pix is not None:
            self.selected.emit(e.position().x()/self.width(),e.position().y()/self.height())

    def paintEvent(self, event):
        painter = G.QPainter(self)
        if self.pix is None:
            painter.setPen(G.QColor("#bbb9c6"))
            painter.drawText(self.rect(), C.Qt.AlignmentFlag.AlignCenter, "Click Generate map to preview.")
        else:
            painter.setRenderHint(G.QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(self.rect(), self.pix)
            if self.anchors:
                painter.setPen(G.QPen(G.QColor("#a5ffce"),1.5))
                for u,v in self.anchors:
                    x,y=self.width()*u,self.height()*v
                    painter.drawLine(C.QPointF(x-12,y),C.QPointF(x+12,y))
                    painter.drawLine(C.QPointF(x,y-12),C.QPointF(x,y+12))
            if self.cross:
                u,v=self.cross
                for colour,width in [("#090b15",3),("#ffffff",1)]:
                    painter.setPen(G.QPen(G.QColor(colour),width))
                    painter.drawEllipse(C.QPointF(self.width()*u,self.height()*v),8,8)
        painter.end()


class DirectionDialog(W.QDialog):
    def __init__(self, parent, xyz, ids, axes, folder, source, depth_down=True):
        super().__init__(parent)
        self.xyz, self.ids, self.axes = xyz, ids, tuple(axes)
        self.hues=None
        self.anchor=None
        self.folder, self.source = Path(folder), str(source)
        self.path = self.folder / "settings.json"
        self.initial = maps.defaults(xyz, axes)
        self.initial.update(depth_down=depth_down,metric="Net",legacy=False)
        session_settings = getattr(getattr(parent, "research", None), "maps", {}).get(self.source)
        self.job = self.result = self.pix = None
        self.setWindowTitle("ULMvis   /   Direction map")
        available = self.screen().availableGeometry().size()
        self.resize(min(1130, available.width() - 48), min(900, available.height() - 80))
        self.setStyleSheet("""
            QDialog, QWidget#controls { background:#171621; color:#efeef6; }
            QLabel, QCheckBox { color:#eae9ef; background:transparent; }
            QLabel#muted { color:#b5b3c4; }
            QLabel#heading { color:#ffda94; font-weight:600; }
            QLineEdit, QSpinBox { background:#262432; color:#f4f2fa; padding:5px;
                                  border:1px solid #494556; border-radius:4px; }
            QPushButton:disabled { color:#878294; }
            QPushButton#generate { background:#f6ce80; color:#211c15; font-weight:bold; }
            QScrollArea { border:0; }
        """)
        layout = W.QHBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(18)
        left = W.QVBoxLayout()
        layout.addLayout(left)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(300)
        scroll.setMaximumWidth(355)
        self.controls = W.QWidget()
        self.controls.setObjectName("controls")
        scroll.setWidget(self.controls)
        left.addWidget(scroll, 1)
        form = W.QVBoxLayout(self.controls)
        form.setContentsMargins(0, 0, 12, 0)
        form.setSpacing(7)

        def label(text, style=""):
            obj = W.QLabel(text)
            obj.setObjectName(style)
            obj.setWordWrap(True)
            obj.setTextFormat(C.Qt.TextFormat.PlainText)
            form.addWidget(obj)
            return obj

        def field(title, minimum=None):
            label(title)
            widget = W.QSpinBox() if minimum is not None else W.QLineEdit()
            if minimum is not None:
                widget.setRange(minimum, 100000000)
            widget.textChanged.connect(self.invalidate)
            form.addWidget(widget)
            return widget

        def button(row, title, action):
            b = W.QPushButton(title)
            b.setAutoDefault(False)
            b.clicked.connect(action)
            row.addWidget(b)
            return b

        label("Direction map", "heading").setStyleSheet("font-size:21px")
        label(self.source, "muted")
        v = axes[-1]
        label(f"All frames  ·  {len(xyz):,} positions")
        label("One vote per track per bin. Click a bin to inspect the two counts.", "muted")
        self.metric_box=W.QComboBox()
        self.metric_box.addItems(["Net","Total","Positive","Negative","Balanced"])
        self.metric_box.setToolTip("Total counts directional tracks. Balanced shows the total only where the counts are equal.")
        self.metric_box.currentIndexChanged.connect(self.invalidate)
        form.addWidget(self.metric_box)
        label("Positive direction")
        viewer_axis=getattr(parent,"axis_box",None)
        self.axis=DirectionBox(axes,viewer_axis.reference if viewer_axis is not None else None)
        self.axis.changed.connect(self.invalidate)
        form.addWidget(self.axis)
        if viewer_axis is not None:
            self.initial["direction_axis"]=viewer_axis.vector.tolist()
            self.initial["dataset_reference"]=viewer_axis.index==0
            if len(axes)==3:
                label("Dataset reference excludes uncertain tracks. Counts always use individual tracks, even with Branch colours enabled.","muted")
        self.initial["legacy"]=False
        self.legacy=W.QCheckBox("Legacy colours (blue positive)")
        self.legacy.toggled.connect(self.invalidate)
        form.addWidget(self.legacy)
        self.key=label("")
        if len(axes) == 3:
            form.addSpacing(8)
            label("Slabs", "heading")
            label("Enter centres in the shifted coordinates below. Separate values with commas. Leave unwanted lists empty.", "muted")
            self.y = field("X–Z views   /   Y centres (mm)")
            self.x = field("Y–Z views   /   X centres (mm)")
            self.z = field("X–Y views   /   Z centres (mm)")
            self.thickness = field("Slab thickness (mm)")
        else:
            label("This file contains one plane. Open a 3D run to select slabs.", "muted")
        form.addSpacing(8)
        label("Counting and display", "heading")
        self.step = field("Pixel size (µm)")
        self.minimum = field("Minimum positions per track", 2)
        self.limit = field("Colour saturation (tracks)", 1)
        self.down = W.QCheckBox(f"Show increasing {v} downwards")
        self.down.toggled.connect(self.invalidate)
        form.addWidget(self.down)
        self.offset = field("Add offsets (mm)   /   " + ", ".join(axes))
        label("Offsets apply only to this map. They leave the recording unchanged.", "muted")
        self.crop = W.QCheckBox("Use saved plot bounds")
        self.crop.toggled.connect(self.invalidate)
        form.addWidget(self.crop)
        self.note = label("", "muted")
        button(form, "Load settings…", self.load_settings)
        self.reset = button(form, "Reset to data coordinates", lambda: self.populate(self.initial))
        form.addStretch(1)
        self.build = button(left, "Generate map", self.generate)
        self.build.setObjectName("generate")

        right = W.QVBoxLayout()
        layout.addLayout(right, 1)
        tools = W.QHBoxLayout()
        right.addLayout(tools)
        self.fit = button(tools, "Fit", self.fit_image)
        self.actual = button(tools, "100%", lambda: self.set_zoom(1.))
        self.smaller = button(tools, "−", lambda: self.set_zoom(self.zoom * .75))
        self.larger = button(tools, "+", lambda: self.set_zoom(self.zoom / .75))
        tools.addStretch()
        self.png = button(tools, "Save PNG…", lambda: self.save(False))
        self.npz = button(tools, "Save counts…", lambda: self.save(True))
        self.npz.setToolTip("Export separate positive and negative track counts and map settings as NPZ.")
        self.preview = W.QScrollArea()
        self.preview.setAlignment(C.Qt.AlignmentFlag.AlignCenter)
        self.preview.setStyleSheet("QScrollArea, QScrollArea > QWidget { background:black; }")
        right.addWidget(self.preview, 1)
        self.image = MapImage()
        self.image.selected.connect(self.inspect_bin)
        self.image.setCursor(C.Qt.CursorShape.CrossCursor)
        self.image.resize(260, 48)
        self.preview.setWidget(self.image)
        self.fit_mode, self.zoom = True, 1.
        self.preview.viewport().installEventFilter(self)
        bottom = W.QHBoxLayout()
        right.addLayout(bottom)
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        bottom.addWidget(self.status, 1)
        self.jump = button(bottom, "Locate in viewer", self.locate)
        self.jump.setEnabled(False)
        self.close_button = button(bottom, "Close", self.reject)
        self.populate(self.initial)
        if session_settings is not None or self.path.is_file():
            try:
                saved = (dict(session_settings) if session_settings is not None
                         else json.loads(self.path.read_text(encoding="utf-8")))
                # Keep an explicit map axis through project restoration. A later
                # change in the viewer should become the new starting direction.
                if viewer_axis is not None and saved.get("viewer_direction", "missing") != viewer_axis.state():
                    saved.update(direction_axis=viewer_axis.vector.tolist(),
                                 dataset_reference=viewer_axis.index == 0, legacy=False)
                self.populate(saved)
            except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError):
                self.populate(self.initial)
                self.status.setText("Could not read the previous settings. Using data coordinates.")
            else:
                C.QTimer.singleShot(0, self, self.generate)

    def populate(self, settings):
        self.preset = settings
        self.metric_box.setCurrentText(settings.get("metric","Net"))
        self.legacy.setChecked(settings.get("legacy","metric" not in settings and settings is not self.initial))
        self.axis.set_axis(None if settings.get("dataset_reference") else settings.get("direction_axis",None if settings is self.initial else np.eye(len(self.axes))[-1]))
        if len(self.axes) == 3:
            self.y.setText(listed(settings["y"]))
            self.x.setText(listed(settings["x"]))
            self.z.setText(listed(settings.get("z",[])))
            self.thickness.setText(str(settings["thickness"]))
        self.step.setText(str(settings["bin_um"]))
        self.minimum.setValue(settings["minimum"])
        self.limit.setValue(settings["limit"])
        self.down.setChecked(settings["depth_down"])
        self.offset.setText(listed(settings["offset"]))
        self.crop.setVisible(bool(settings.get("limits")))
        self.crop.setChecked(bool(settings.get("limits")))
        self.note.setText(settings.get("note", ""))
        self.invalidate()

    def load_settings(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "Load direction map settings",
                                              str(self.folder), "Map settings (*.json)")
        if not path:
            return
        try:
            settings = json.loads(Path(path).read_text(encoding="utf-8"))
            if len(settings["offset"]) != len(self.axes):
                raise ValueError("These settings belong to a different number of dimensions.")
            self.populate(settings)
        except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError) as exc:
            self.populate(self.initial)
            self.status.setText(f"Could not load these settings. {exc}")

    def options(self):
        out = dict(dataset_reference=self.axis.index==0,metric=self.metric_box.currentText(),legacy=self.legacy.isChecked(),direction_axis=self.axis.vector.tolist(),
                   bin_um=float(self.step.text()), minimum=self.minimum.value(),
                   limit=self.limit.value(), depth_down=self.down.isChecked(),
                   offset=numbers(self.offset.text()))
        if len(self.axes) == 3:
            out.update(z=numbers(self.z.text()), y=numbers(self.y.text()), x=numbers(self.x.text()),
                       thickness=float(self.thickness.text()))
        if hasattr(self.parent(),"axis_box"):
            out["viewer_direction"] = self.parent().axis_box.state()
        if self.crop.isChecked():
            out["limits"] = self.preset["limits"]
        if self.preset.get("note") and out["offset"] == numbers(listed(self.preset["offset"])):
            out["note"] = self.preset["note"]
        return out

    def inspect_bin(self,u,v):
        if not self.result:
            return
        self.hit=map_bin(*self.result[:2],u,v)
        self.jump.setEnabled(False)
        self.image.cross=None
        if self.hit:
            p,i,j,positive,negative=self.hit
            self.image.cross=(u,v)
            net=positive-negative
            self.status.setText(f"+ {positive:,}    − {negative:,}    ·    Net {net:+,}    ·    Total {positive+negative:,}    ·    {p['horizontal']}{p['vertical']} [{i}, {j}]")
            self.jump.setEnabled(positive+negative>0 and hasattr(self.parent(),"research"))
        else:
            self.status.setText("Click inside a map panel.")
        self.image.update()

    def locate(self):
        if not self.result or not self.hit:
            return
        try:
            W.QApplication.setOverrideCursor(C.Qt.CursorShape.WaitCursor)
            try:
                hits=contributors(self.xyz,self.ids,self.result[0],*self.hit[:3],hues=self.hues)
            finally:
                W.QApplication.restoreOverrideCursor()
            if not hits:
                raise ValueError("No eligible samples at this position.")
            axes=self.axes
            rows=[row for row,_ in hits]
            labels=[f"{n+1}   ·   {'+' if sign>0 else '−'}   ·   ID {int(self.ids[row])}   ·   "+
                    "   ".join(f"{ax} {float(c):.4g}" for ax,c in zip(axes,self.xyz[row]))+" mm"
                    for n,(row,sign) in enumerate(hits)]
            choice,ok=W.QInputDialog.getItem(self,"Locate a recorded track",
                f"{len(rows)} candidates · first recorded sample in this bin per track",labels,0,False)
            if ok:
                row=rows[labels.index(choice)]
                self.parent().research.locate(row)
                self.accept()
        except Exception as e:
            self.status.setText(str(e))

    def invalidate(self):
        self.jump.setEnabled(False)
        self.hit=self.image.cross=None
        self.image.update()
        self.legacy.setEnabled(self.metric_box.currentText()=="Net")
        self.key.setText(("Blue +   ·   Gold −" if self.legacy.isChecked() else "Gold +   ·   Blue −") if self.metric_box.currentText()=="Net" else "Brightness shows directional track count.")

        self.result = None
        self.note.setVisible(bool(self.preset.get("note")) and self.offset.text() == listed(self.preset["offset"]))
        self.png.setEnabled(False)
        self.npz.setEnabled(False)
        self.status.setText("Settings changed. Generate the map again to update this preview." if self.pix else "Ready to count tracks across all frames.")

    def busy(self, on):
        for widget in (self.controls, self.build, self.close_button):
            widget.setEnabled(not on)

    def generate(self):
        if self.job is not None or not self.isVisible():
            return
        self.invalidate()
        try:
            settings = self.options()
        except ValueError as exc:
            self.status.setText(f"Check the numerical fields. {exc}")
            return
        self.hues=None
        if len(self.axes)==3 and settings["dataset_reference"] and hasattr(self.parent(),"research"):
            self.hues=self.parent().data.data.rows["hue"]
        self.busy(True)
        self.job = MapJob((self.xyz, self.ids, self.axes, settings, self.source), self)
        self.job.progress.connect(self.status.setText)
        self.job.finished.connect(self.finished_map)
        self.job.start()

    def finished_map(self):
        job, self.job = self.job, None
        job.wait()
        job.deleteLater()
        self.busy(False)
        if job.error:
            self.status.setText(job.error + (" The previous preview is still shown." if self.pix else ""))
            return
        meta, grids, png = job.result
        pix = G.QPixmap()
        if not pix.loadFromData(png, "PNG"):
            self.status.setText("Could not display the PNG.")
            return
        self.result = meta, grids, png
        if hasattr(self.parent(),"research"):
            self.parent().research.maps[self.source]=meta["settings"]
        self.pix = pix
        self.image.anchors=[]
        if self.anchor is not None:
            coords=dict(zip(self.axes,np.asarray(self.anchor)+meta["settings"]["offset"]))
            for panel in meta["panels"]:
                lo,hi=panel["interval_mm"]
                if not lo<=coords[panel["normal"]]<hi:continue
                x0,y0,x1,y1=panel["preview_box"]
                a,b,c,d=panel["preview_limits"]
                u=(coords[panel["horizontal"]]-a)/(b-a)
                v=(coords[panel["vertical"]]-d)/(c-d)
                if 0<=u<=1 and 0<=v<=1:self.image.anchors.append((x0+(x1-x0)*u,y0+(y1-y0)*v))
        self.fit_image()
        self.png.setEnabled(True)
        self.npz.setEnabled(True)
        n = meta["counts"]["directional_tracks"]
        count = len(meta["panels"])
        msg = f"{n:,} directional tracks   ·   {count} {'view' if count == 1 else 'views'}"
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(meta["settings"], indent=2), encoding="utf-8")
        except OSError:
            msg += "   ·   Could not remember these settings."
        self.status.setText(msg)

    def eventFilter(self, obj, event):
        if event.type() == C.QEvent.Type.Resize and self.fit_mode and self.pix:
            self.fit_image()
        return super().eventFilter(obj, event)

    def fit_image(self):
        if self.pix:
            bounds = self.preview.viewport().size()
            self.set_zoom(min(bounds.width()/self.pix.width(), bounds.height()/self.pix.height()), True)

    def set_zoom(self, zoom, fit=False):
        if self.pix:
            self.fit_mode = fit
            self.zoom = min(4., max(.01, zoom))
            size = self.pix.size() * self.zoom
            self.image.pix = self.pix
            self.image.resize(size)
            self.image.update()

    def save(self, counts):
        if not self.result:
            return
        ext, kind = ("npz", "NumPy archive") if counts else ("png", "PNG image")
        name, _ = W.QFileDialog.getSaveFileName(self, "Save direction map",
                    str(self.folder / ("direction_map." + ext)), f"{kind} (*.{ext})")
        if not name:
            return
        path = Path(name)
        if path.suffix.lower() != "." + ext:
            path = Path(str(path) + "." + ext)
        try:
            if counts:
                maps.save_counts(path, *self.result[:2])
            else:
                path.write_bytes(self.result[2])
            self.status.setText("Saved " + path.name)
        except OSError as exc:
            W.QMessageBox.warning(self, "Could not save map", str(exc))

    def reject(self):
        if self.job is None:
            super().reject()

    def closeEvent(self, event):
        if self.job is not None:
            event.ignore()
        else:
            super().closeEvent(event)


def show_map(parent, *args):
    dialog = DirectionDialog(parent, *args)
    try:
        return dialog.exec()==W.QDialog.DialogCode.Accepted
    finally:
        dialog.deleteLater()
