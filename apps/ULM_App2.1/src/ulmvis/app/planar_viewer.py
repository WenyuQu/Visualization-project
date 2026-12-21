"""Planar playback uses acquisition frames, including frames without detections."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from .planar_canvas import Plane
from .distance_tool import DistanceTool

STYLE = """
QWidget { background: #111521; color: #e7edf6; font: 10pt 'Segoe UI'; }
QLabel#title { color: #f4f7ff; font: 600 14pt 'Segoe UI'; }
QLabel#muted { color: #a2b5cd; }
QFrame#side { background: #181f2f; border: 1px solid #303b4e; border-radius: 10px; }
QFrame#side QLabel, QCheckBox { background: transparent; }
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox { background: #222c40; border: 1px solid #3b4a63;
    border-radius: 5px; padding: 6px 10px; min-height: 18px; }
QPushButton:hover { border-color: #76c6ff; }
QPushButton#play { background: #ffd184; color: #121b26; font-weight: 600; min-width: 60px; }
QSlider::groove:horizontal { height: 5px; background: #344255; }
QSlider::sub-page:horizontal { background: #c8994b; }
QSlider::handle:horizontal { background: #ffd184; width: 14px; margin: -5px 0; border-radius: 7px; }
"""


class PlanarViewer(W.QMainWindow):
    def __init__(self, folder, name, exports):
        super().__init__()
        self.folder, self.exports = Path(folder), Path(exports)
        self.files = json.loads((self.folder / "bubbles.json").read_text(encoding="utf-8"))["files"]
        self.run_name=name
        from .quick_guide import APP_VERSION
        self.setWindowTitle(f"ULMvis {APP_VERSION}  |  {name}  |  2D tracks")
        self.setStyleSheet(STYLE)
        self.resize(1440, 890)
        self.timer = C.QTimer(self)
        self.timer.setInterval(12)
        self.timer.timeout.connect(self.tick)
        body = W.QWidget()
        self.setCentralWidget(body)
        layout = W.QVBoxLayout(body)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(12)
        top = W.QHBoxLayout()
        layout.addLayout(top)
        title = W.QLabel("ULMvis   /   2D")
        title.setObjectName("title")
        top.addWidget(title)
        self.file = W.QComboBox()
        self.file.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.file.setMinimumContentsLength(12)
        self.file.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Fixed)
        self.file.setMaximumWidth(420)
        self.file.addItems([f["name"] for f in self.files])
        top.addWidget(self.file, 1)
        top.addStretch()

        def button(row, text, action):
            b = W.QPushButton(text)
            b.clicked.connect(action)
            row.addWidget(b)
            return b

        self.tools=W.QPushButton("Tools")
        from .quick_guide import GuideButton,Step
        self.guide_button=GuideButton("planar",self)
        top.insertWidget(1,self.guide_button)
        top.insertWidget(2,self.tools)
        self.canvas = Plane()
        self.measure = DistanceTool(2)
        self.canvas.measure = self.measure
        self.measure.changed.connect(self.canvas.measure_cursor)
        self.measure.button.toggled.connect(lambda on: self.playing(False) if on else None)
        top.addWidget(self.measure.button)
        self.map_button = button(top, "Direction map…", self.direction_map)
        self.map_button.setToolTip("Count tracks in both directions along the selected axis over all frames of this file.")
        G.QShortcut(G.QKeySequence("Escape"), self, activated=self.escape)
        self.image_button = W.QPushButton("Save image…")
        top.addWidget(self.image_button)
        button(top, "Export clip…", self.export)
        middle = W.QHBoxLayout()
        layout.addLayout(middle, 1)
        middle.addWidget(self.canvas, 1)
        side = W.QFrame()
        side.setObjectName("side")
        side.setFixedWidth(277)
        panel = W.QVBoxLayout(side)
        panel.setContentsMargins(17, 18, 17, 18)
        panel.setSpacing(11)

        def label(text, name=""):
            l = W.QLabel(text)
            l.setObjectName(name)
            l.setWordWrap(True)
            panel.addWidget(l)
            return l

        panel.addWidget(self.measure)
        views = W.QHBoxLayout()
        views.setSpacing(7)
        button(views, "Centre tracks", self.canvas.frame_tracks).setToolTip("Fit the recorded track positions.")
        button(views, "Fit all", self.canvas.fit).setToolTip("Fit the whole field. You can also double-click the image.")
        panel.addLayout(views)
        self.stats = label("")
        label("Reference map", "muted")
        self.layer = W.QComboBox()
        panel.addWidget(self.layer)
        label("Colour", "muted")
        self.mode = W.QComboBox()
        for title, key in [("Flow direction", "direction"), ("Net speed", "speed"), ("Density", "density")]:
            self.mode.addItem(title, key)
        panel.addWidget(self.mode)
        from .directions import DirectionBox
        self.axis_box=DirectionBox("XY")
        self.axis_box.changed.connect(self.rebuild)
        panel.addWidget(self.axis_box)
        self.legend = label("")
        self.flip = W.QCheckBox("Flip vertical axis")
        self.flip.toggled.connect(self.update_display)
        panel.addWidget(self.flip)
        self.live = W.QCheckBox("Show moving bubbles")
        self.live.setChecked(True)
        self.live.toggled.connect(self.update_display)
        panel.addWidget(self.live)
        self.tail = W.QSpinBox()
        self.tail.setRange(0, 100)
        self.tail.setValue(10)
        self.tail.setPrefix("Trail    ")
        self.tail.setSuffix(" prior frames")
        self.tail.valueChanged.connect(self.update_display)
        panel.addWidget(self.tail)
        self.count = label("")
        self.selection = label("")
        self.canvas.picked.connect(self.selection.setText)
        panel.addStretch()
        label("Wheel to zoom   ·   Drag to pan\nRight-click to inspect, or to mark A and B while measuring.\nDouble-click to fit the full field.", "muted")
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        scroll.setWidget(side)
        scroll.setFixedWidth(299)
        middle.addWidget(scroll)
        bar = W.QHBoxLayout()
        layout.addLayout(bar)
        self.play = button(bar, "Play", self.toggle)
        self.play.setObjectName("play")
        button(bar, "‹", lambda: self.step(-1))
        button(bar, "›", lambda: self.step(1))
        self.slider = W.QSlider(C.Qt.Orientation.Horizontal)
        bar.addWidget(self.slider, 1)
        self.clock = W.QLabel()
        bar.addWidget(self.clock)
        self.rate = W.QComboBox()
        for n in (.005, .01, .025, .05, .1, .25, .5, 1., 2.):
            self.rate.addItem(f"{n:g}×", n)
        self.rate.setCurrentIndex(2)
        bar.addWidget(self.rate)
        self.file.currentIndexChanged.connect(self.open_file)
        self.slider.valueChanged.connect(self.seek)
        self.slider.sliderPressed.connect(lambda: self.playing(False))
        self.rate.currentIndexChanged.connect(self.reset_clock)
        self.layer.currentIndexChanged.connect(self.rebuild)
        self.mode.currentIndexChanged.connect(self.rebuild)
        G.QShortcut(G.QKeySequence("Space"), self, activated=self.toggle)
        from .research import Research
        self.research=Research(self,False)
        self.guide_button.intro = (
            Step(self.canvas, "Explore the plane",
                 "Scroll to zoom, drag to pan and double-click to fit the whole field. "
                 "<b>Right-click</b> a bubble to inspect its track.", canvas=True),
            Step(self.play, "Find a frame",
                 "Press <b>Space</b> to pause or play. Drag the timeline to choose a frame.", placement="above"),
            Step(self.image_button, "Save what you see",
                 "Press <b>Ctrl+E</b> and Enter for a PNG. Choose <b>Export clip</b> for a movie. "
                 "Press <b>F1</b> for the full guide.", placement="below"),
        )
        self.guide_button.steps=(
            Step(self.file,"Choose a recording","Each planar file keeps its own coordinates, sample times and calibration."),
            Step(self.canvas,"Explore a plane","Scroll to zoom and drag to pan. Right-click a bubble to open Track Inspector. Switch automatic opening off under Tools and press I to open it manually. Hold V to see only the current samples.",canvas=True),
            Step(self.axis_box,"Set the positive direction","Gold follows the chosen axis. Blue runs against it. Flipping the display preserves that definition."),
            Step(self.measure.button,"Measure in millimetres","Right-click A and B. Clear all measurements removes all lines and pending points. Ctrl+Z restores them. Ctrl+M opens the list and CSV export.",placement="below"),
            Step(self.map_button,"Count directional tracks","Generate a map across frames. Click a bin and choose Locate in viewer to inspect one of its tracks.",placement="below"),
            Step(self.image_button, "Save your work",
                 "Press <b>Ctrl+E</b> for <b>Save image</b>. Keep <b>Current view</b> for a quick PNG or choose a figure preset. "
                 "Use <b>Export clip</b> for a video. Press <b>Ctrl+S</b> to save a project.", placement="below"))
        self.open_file(0)
        C.QTimer.singleShot(0, lambda: self.canvas.frame_tracks(remember=False))
        self.playing(True)

    def open_file(self, index):
        info = self.files[index]
        with np.load(self.folder / info["cache"], allow_pickle=False) as npz:
            arrays = dict(npz)
        # The combo already shows the new file. Snapshot the previous file
        # before changing the frame range or the measurement coordinate system.
        if hasattr(self,"loaded_file") and self.loaded_file!=index:
            self.research.mark()
            self.research.records.history.clear()
        self.research.dismiss_track()
        self.selection.clear()
        self.file.setToolTip(info["name"])
        self.measure.button.setChecked(False)
        self.loaded_file=index
        self.info = info
        self.axis_box.reset_axes((info.get("horizontal","X"),info["axis"]))
        self.canvas.axis=None
        with C.QSignalBlocker(self.layer):
            self.layer.clear()
            if info["raw_columns"]:
                self.layer.addItem("Supplied paths · all frames", "path")
            self.layer.addItem("Localisations · all frames", "points")
            self.layer.addItem("Off · playback only", "off")
        self.canvas.layer = self.layer.currentData()
        self.canvas.load(arrays, info)
        # Dense frame overlays already contain many simultaneous detections.
        # Shorten the initial dotted history without thinning the current frame.
        self.tail.setValue(2 if self.canvas.dense else 10)
        self.stats.setText(f"<b>{info['tracks']:,} tracks</b><br>{info['positions']:,} localisations"
                           f"<br>Frames {info['first']:,} – {info['last']:,}  ·  {info['fps']:g} Hz")
        count = info.get("overlay_files", 1)
        details = []
        if count > 1:
            details.append(f"Frame overlay · {count} acquisitions")
            details.append("Time is relative to each acquisition.")
        elif "projection_axes" in info:
            details.append("Single acquisition")
        if "slab_y_mm" in info:
            lo, hi = info["slab_y_mm"]
            details.append(f"Thin slab · {lo:g} ≤ Y &lt; {hi:g} mm")
        if info.get("horizontal") == "U":
            details.append("U and V are projected screen axes.")
        if details:
            self.stats.setText(self.stats.text() + "<br><br>" + "<br>".join(details))
        with C.QSignalBlocker(self.slider):
            self.slider.setRange(info["first"], info["last"])
            self.slider.setValue(info["first"])
        self.seek(info["first"])
        self.update_display()

    def rebuild(self):
        self.canvas.layer = self.layer.currentData()
        self.canvas.mode = self.mode.currentData()
        self.axis_box.setVisible(self.canvas.mode=="direction")
        self.canvas.axis=self.axis_box.state()
        self.canvas.rebuild()
        self.update_display()

    def update_display(self):
        c = self.canvas
        self.tail.setVisible(self.live.isChecked())
        c.flip, c.show_live, c.trail = self.flip.isChecked(), self.live.isChecked(), self.tail.value()
        axis = self.info["axis"]
        orient = f"{self.info.get('horizontal', 'X')} →   {axis} {'↓' if c.flip else '↑'}"
        if c.mode == "direction":
            from .directions import axis_name
            axis=axis_name(self.axis_box.vector,self.axis_box.axes)
            c.axis_text=axis
            text = (f"<span style='color:#ffb641'>●  +{axis}</span> &nbsp; "
                    f"<span style='color:#26b7fe'>●  −{axis}</span> &nbsp; "
                    "<span style='color:#a69ec1'>●  Zero / unknown</span><br>Net direction per track")
        elif c.mode == "speed":
            text = (f"<span style='color:#7295ff'>0</span> &nbsp; → &nbsp; "
                    f"<span style='color:#ffda88'>≥ {c.limit:.2f} mm/s</span><br>Net displacement / elapsed time")
        else:
            text = "Brighter areas contain more samples."
        self.legend.setText(orient + "<br>" + text)
        c.update()

    def reset_clock(self):
        self.base, self.start = self.slider.value(), time.monotonic()

    def playing(self, on):
        self.reset_clock()
        self.timer.start() if on else self.timer.stop()
        self.play.setText("Pause" if on else "Play")

    def toggle(self):
        self.playing(not self.timer.isActive())

    def step(self, n):
        self.playing(False)
        self.slider.setValue(self.slider.value() + n)

    def tick(self):
        lo = self.info["first"]
        n = int((time.monotonic()-self.start) * self.rate.currentData() * self.info["fps"])
        frame = lo + (self.base-lo+n) % (self.info["last"]-lo+1)
        if frame != self.canvas.frame:
            with C.QSignalBlocker(self.slider):
                self.slider.setValue(frame)
            self.seek(frame, reset=False)

    def seek(self, frame, reset=True):
        if reset:
            self.reset_clock()
        with C.QSignalBlocker(self.slider):
            self.slider.setValue(frame)
        self.canvas.frame = frame
        f = self.canvas.data["frame"]
        count = f.searchsorted(frame, side="right") - f.searchsorted(frame)
        self.count.setText(f"{count:,} positions this frame")
        dt = (frame-self.info["first"]) / self.info["fps"]
        self.clock.setText(f"Frame {frame:,}    ·    {dt:.4f} s")
        self.canvas.update()

    def direction_map(self):
        from .direction_dialog import show_map
        axes = (self.info.get("horizontal", "X"), self.info["axis"])
        folder = self.exports / "direction_maps" / Path(self.info["cache"]).stem
        playing = self.timer.isActive()
        self.playing(False)
        try:
            if show_map(self, self.canvas.data["xy"], self.canvas.data["group"],
                     axes, folder, self.info["name"], self.canvas.flip):playing=False
        finally:
            self.playing(playing)

    def escape(self):
        tour=self.guide_button.tour
        if tour is not None and tour.isVisible():tour.finish()
        else:self.measure.button.setChecked(False)

    def closeEvent(self,event):
        if not self.research.closing():
            event.ignore()
            return
        self.timer.stop()
        super().closeEvent(event)

    def export(self):
        self.playing(False)
        seconds, ok = W.QInputDialog.getDouble(
            self, "Export a 2D clip",
            "Seconds of video from the current frame\n"
            f"Current view at {self.rate.currentData():g}×   ·   60 fps\n"
            "The clip ends at the last acquisition frame.", 10., .1, 300., 2)
        if not ok:
            return
        self.exports.mkdir(parents=True, exist_ok=True)
        path, _ = W.QFileDialog.getSaveFileName(self, "Save clip", str(self.exports/"plane.mp4"), "MP4 (*.mp4)")
        if not path:
            return
        progress = W.QProgressDialog("Rendering 2D frames…", "Cancel", 0, round(seconds*60), self)
        progress.setWindowModality(C.Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        try:
            def update(i):
                progress.setValue(i)
                W.QApplication.processEvents()
                return not progress.wasCanceled()

            width = 1920
            height = max(2, round(width * self.canvas.height() / self.canvas.width() / 2)*2)
            self.write_clip(Path(path), seconds, width, height, update)
        except Exception as error:
            W.QMessageBox.warning(self, "Export failed", str(error))
        finally:
            progress.close()

    def write_clip(self, path, seconds, width, height, update=lambda i: True):
        import imageio_ffmpeg
        import math
        import uuid
        first = self.canvas.frame
        step = self.info["fps"] * self.rate.currentData() / 60.
        count = min(round(seconds*60), math.ceil((self.info["last"]+1-first)/step))
        tmp = path.with_name(f".{uuid.uuid4().hex}.mp4")
        writer = imageio_ffmpeg.write_frames(str(tmp), (width, height), fps=60, codec="libx264",
                                             quality=8, macro_block_size=1, output_params=["-movflags", "+faststart"])
        try:
            writer.send(None)
            try:
                for i in range(count):
                    if not update(i):
                        return 0
                    image = self.canvas.image(width, height, first + int(i*step), measurement=False)
                    rows = np.frombuffer(image.constBits(), np.uint8).reshape(height, image.bytesPerLine())
                    writer.send(rows[:, :width*3].tobytes())
            finally:
                writer.close()
            if not tmp.is_file() or not tmp.stat().st_size:
                raise IOError("The video encoder did not produce a movie.")
            tmp.replace(path)
            return count
        finally:
            tmp.unlink(missing_ok=True)
