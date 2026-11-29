"""Viewer for a launcher run: controls on the left, 3D view in the middle, timeline below.

Everything shown is the group's methods:
- vessels: Wenyu's Jerman reconstruction (``outputs/jerman/vessel_surface.vtp``);
- bubbles: the rat-brain viewer's method (``rendering/rat_brain_viewer``): measured bubbles in file
  order or frame overlay, straight-line steps between consecutive frames of the same track, track-speed
  and flow-direction colours (``ulmvis.measured``).
Kept as before because the rat-brain viewer's Direct3D renderer cannot draw inside this window:
the PyVista view with the release's sphere bubbles, lights and display radii (``reference_bubbles``).
The viewer has its own clock (the rat-brain viewer's rates and sub-steps).
"""
from __future__ import annotations
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                               QMainWindow, QPushButton, QRadioButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

from ulmvis.fittedflow.coloring import CONFIG as RELEASE
from ulmvis.measured.playback import (DEFAULT_RATE, DIRECTION, DIRECTION_NAMES, NO_HUE, RATES, MeasuredBubbles,
                                      speed_rgb, substeps)

STYLE = """
QWidget { background:#0E141B; color:#E6EDF3; font-size:13px; }
QWidget#Header, QWidget#Timeline { background:#141C26; }
QWidget#Header { border-bottom:1px solid #263241; } QWidget#Timeline { border-top:1px solid #263241; }
QScrollArea#LeftScroll, QWidget#LeftPanel, QWidget#RightPanel { background:#141C26; border:none; }
QWidget#RightPanel { border-left:1px solid #263241; }
QLabel[role="value"] { font-size:15px; background:transparent; }
QLabel[role="key"] { color:#A3B1C2; font-size:12px; background:transparent; }
QScrollArea#LeftScroll { border-right:1px solid #263241; }
QLabel#AppName { font-size:16px; font-weight:600; background:transparent; }
QLabel[role="muted"] { color:#A3B1C2; background:transparent; }
QLabel[role="section"] { color:#A3B1C2; font-size:11px; font-weight:600; letter-spacing:1px; padding-top:10px; background:transparent; }
QLabel[role="hint"] { color:#A3B1C2; font-size:12px; background:transparent; }
QRadioButton[role="mode"] { padding:9px 12px; border-radius:8px; border:1px solid transparent; background:transparent; }
QRadioButton[role="mode"]:hover { background:#1B2531; }
QRadioButton[role="mode"]:checked { background:rgba(90,169,255,0.16); border-color:#5AA9FF; }
QRadioButton[role="mode"]::indicator { width:0; height:0; image:none; border:none; }
QPushButton { background:#1B2531; border:1px solid #3A4A5C; border-radius:8px; padding:6px 12px; }
QPushButton:hover, QPushButton:focus { border-color:#5AA9FF; }
QPushButton#PlayButton { background:#5AA9FF; color:#0E141B; border:none; border-radius:18px; min-width:36px; min-height:36px; font-weight:600; padding:0; }
QCheckBox { spacing:10px; padding:3px 0; background:transparent; }
QCheckBox::indicator { width:16px; height:16px; border-radius:4px; border:1px solid #3A4A5C; background:#0E141B; }
QCheckBox::indicator:checked { background:#5AA9FF; border-color:#5AA9FF; }
QDoubleSpinBox, QComboBox { background:#0E141B; border:1px solid #3A4A5C; border-radius:6px; padding:4px 6px; }
QDoubleSpinBox:disabled, QSlider:disabled, QRadioButton:disabled { color:#5d6b7c; }
QSlider::groove:horizontal { height:4px; background:#3A4A5C; border-radius:2px; }
QSlider::sub-page:horizontal { background:#5AA9FF; border-radius:2px; }
QSlider::handle:horizontal { background:#E6EDF3; width:14px; height:14px; margin:-5px 0; border-radius:7px; }
"""


def _section(text: str) -> QLabel:
    label = QLabel(text.upper())
    label.setProperty("role", "section")
    return label


def _hint(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "hint")
    label.setWordWrap(True)
    return label


def _rate_text(rate: float) -> str:
    return f"{rate:.3f}×" if rate == .025 else f"{rate:.2f}×"  # as the rat-brain viewer


class RunViewer(QMainWindow):
    def __init__(self, *, measured: Path, vessel_mesh: Path, session: Path, run_name: str = "", vessel_note: str = ""):
        super().__init__()
        import pyvista as pv
        from pyvista.plotting.themes import Theme
        from pyvistaqt import QtInteractor
        from ulmvis.rendering.reference_bubbles import ReferenceBubbles, apply_release_lights
        self.closed = False
        self.session = Path(session)
        self.session.mkdir(parents=True, exist_ok=True)
        self.vessel_note = vessel_note
        self.data = MeasuredBubbles(measured)
        self.ordered = True  # File order (the rat-brain viewer's default) or Frame overlay
        self.position, self.phase = 1, 0.
        self.last_block = 0
        self.rate = DEFAULT_RATE
        self.playing = False
        self.color_mode = "speed"  # its startup colour: Track speed
        self.selected: int | None = None
        self._rows = np.zeros(0, np.int64)
        self._xyz = np.zeros((0, 3))
        self._moving = np.zeros(0, bool)
        self.setWindowTitle(f"ULMvis | {run_name or 'run'} | Vessels + measured bubbles")
        self.resize(1800, 1120)

        central = QWidget(self)
        self.setCentralWidget(central)
        theme = Theme()
        theme.background, theme.font.color = "black", "white"
        self.plotter = QtInteractor(central, auto_update=False, off_screen=False, theme=theme, lighting="none")
        self.plotter.setAcceptDrops(False)
        self.plotter.enable_trackball_style()
        self.plotter.iren.clear_key_event_callbacks()
        self.plotter.iren.interactor.RemoveObservers("CharEvent")
        pv.global_theme.allow_empty_mesh = True
        self.vessel_mesh = pv.read(vessel_mesh)
        self.vessel_actor = self.plotter.add_mesh(
            self.vessel_mesh, color="#9fb3c8", opacity=.25, smooth_shading=True, name="reconstructed_vessels",
            ambient=.35, diffuse=.75, specular=.1, reset_camera=False)
        self.marker = self.plotter.add_mesh(pv.Sphere(radius=1., theta_resolution=24, phi_resolution=12),
                                            color="white", style="wireframe", line_width=1.5, lighting=False,
                                            name="selected_bubble", reset_camera=False)
        self.marker.SetVisibility(False)
        # As before: the release's sphere bubbles and its three camera lights (Rongxi's Reference V1 layer).
        self.ref = ReferenceBubbles(self.plotter)
        apply_release_lights(self.plotter)
        prop = self.vessel_actor.prop  # tuned for one headlight; the three camera lights give ~3.9x
        prop.diffuse, prop.specular = .75/3.9, .1/3.9
        self.plotter.set_background(RELEASE["background"])
        xyz = self.data.xyz
        bounds = np.c_[np.asarray(self.vessel_mesh.bounds[::2]), np.asarray(self.vessel_mesh.bounds[1::2])]
        if len(xyz):
            bounds[:, 0] = np.minimum(bounds[:, 0], xyz.min(axis=0))
            bounds[:, 1] = np.maximum(bounds[:, 1], xyz.max(axis=0))
        self.bounds = bounds
        self._press_at = None
        self.plotter.installEventFilter(self)

        self._build(run_name)
        self.setStyleSheet(STYLE)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(6)  # as the rat-brain viewer; frames are due by time, not by tick
        self.timer.timeout.connect(self.tick)
        self.fit_view()
        self.show_now()
        self.set_playing(True)  # the rat-brain viewer starts playing
        self.timer.start()

    # --- layout ------------------------------------------------------------------------
    def _build(self, run_name: str):
        layout = QVBoxLayout(self.centralWidget())
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QWidget()
        header.setObjectName("Header")
        header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        h = QHBoxLayout(header)
        h.setContentsMargins(18, 10, 18, 10)
        name = QLabel("ULMvis")
        name.setObjectName("AppName")
        run_label = QLabel(run_name)
        run_label.setProperty("role", "muted")
        h.addWidget(name)
        h.addWidget(run_label)
        h.addStretch()
        shot = QPushButton("Save screenshot")
        shot.clicked.connect(self.save_screenshot)
        self.fullscreen_button = QPushButton("Full screen")
        self.fullscreen_button.clicked.connect(self.toggle_fullscreen)
        h.addWidget(shot)
        h.addWidget(self.fullscreen_button)
        layout.addWidget(header)

        middle = QHBoxLayout()
        middle.setSpacing(0)
        layout.addLayout(middle, stretch=1)
        scroll = QScrollArea()
        scroll.setObjectName("LeftScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left = self._left_panel()
        scroll.setWidget(left)
        # Wide enough for the panel's widest control at this screen's text size (Windows scaling).
        needed = left.minimumSizeHint().width()+scroll.verticalScrollBar().sizeHint().width()+8
        scroll.setFixedWidth(max(310, min(needed, 600)))
        middle.addWidget(scroll)
        viewport = QVBoxLayout()
        viewport.setContentsMargins(10, 10, 10, 10)
        middle.addLayout(viewport, stretch=1)
        viewport.addWidget(self.plotter)
        middle.addWidget(self._inspector())

        timeline = QWidget()
        timeline.setObjectName("Timeline")
        timeline.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        t = QVBoxLayout(timeline)
        t.setContentsMargins(18, 8, 18, 8)
        controls = QHBoxLayout()
        self.play_button = QPushButton("▶")
        self.play_button.setObjectName("PlayButton")
        self.play_button.setToolTip("Play / pause (Space)")
        self.play_button.clicked.connect(self.toggle_play)
        controls.addWidget(self.play_button)
        for text, delta in (("‹", -1), ("›", 1)):
            button = QPushButton(text)
            button.setFixedWidth(35)
            button.setToolTip("Previous frame (Left)" if delta < 0 else "Next frame (Right)")
            button.clicked.connect(lambda _=False, d=delta: self.step(d))
            controls.addWidget(button)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.sliderPressed.connect(lambda: self.set_playing(False))
        self.slider.valueChanged.connect(self._slider_changed)
        controls.addWidget(self.slider, stretch=1)
        self.clock = QLabel()
        self.clock.setMinimumWidth(330)
        controls.addWidget(self.clock)
        self.speed_box = QComboBox()
        for rate in RATES:
            self.speed_box.addItem(_rate_text(rate), rate)
        self.speed_box.setCurrentIndex(self.speed_box.findData(self.rate))
        self.speed_box.setToolTip("Fraction of real time. At 0.025× each measured interval has six display steps. "
                                  "Pause or use the arrow keys for measured frames.")
        self.speed_box.currentIndexChanged.connect(self.change_rate)
        controls.addWidget(self.speed_box)
        t.addLayout(controls)
        footer = QHBoxLayout()
        self.info = QLabel()
        footer.addWidget(self.info)
        footer.addStretch()
        self.legend_low, self.legend, self.legend_high = QLabel(), QLabel(), QLabel()
        for w in (self.legend_low, self.legend, self.legend_high):
            footer.addWidget(w)
        t.addLayout(footer)
        self.meaning = _hint()
        t.addWidget(self.meaning)
        layout.addWidget(timeline)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.toggle_play)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self.step(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self.step(1))
        self._update_slider()
        self._set_legend()

    def _left_panel(self) -> QWidget:
        d = self.data
        panel = QWidget()
        panel.setObjectName("LeftPanel")
        panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        v = QVBoxLayout(panel)
        v.setContentsMargins(14, 8, 14, 14)
        v.setSpacing(4)

        v.addWidget(_section("Bubbles"))
        split = d.report.get("split_at_missing_frames", 0)
        v.addWidget(_hint(
            f"Measured bubbles, the rat-brain viewer's method: {d.detections:,} detections in {d.tracks:,} tracks "
            f"from {len(d.names)} file(s). Each dot is a measured position. While playing, the step between two "
            "consecutive frames of the same track is shown as straight-line positions; no step at missing frames, "
            "track ends or file ends." + (f" {split:,} tracks with missing frames are counted in pieces." if split else "")))
        v.addWidget(_section("Timeline"))
        self.timeline_group = QButtonGroup(self)
        for ordered, title in ((True, "File order"), (False, "Frame overlay")):
            button = QRadioButton(title)
            button.setProperty("role", "mode")
            button.setProperty("ordered", ordered)
            button.setChecked(ordered == self.ordered)
            self.timeline_group.addButton(button)
            v.addWidget(button)
        self.timeline_group.buttonToggled.connect(self._timeline_clicked)
        self.timeline_hint = _hint()
        v.addWidget(self.timeline_hint)
        row = QHBoxLayout()
        row.addWidget(QLabel("File"))
        self.file_picker = QComboBox()
        for block, name in enumerate(d.names, 1):
            self.file_picker.addItem(f"{block:03d} / {len(d.names)}  {name}")
        self.file_picker.activated.connect(self.jump_file)
        row.addWidget(self.file_picker, stretch=1)
        v.addLayout(row)
        self.file_note = _hint()
        v.addWidget(self.file_note)

        v.addWidget(_section("Colour"))
        self.color_group = QButtonGroup(self)
        self.color_buttons = {}
        for key, title in (("speed", "Track speed"), ("direction", "Flow direction")):
            button = QRadioButton(title)
            button.setProperty("role", "mode")
            button.setProperty("color", key)
            button.setChecked(key == self.color_mode)
            button.setEnabled(key == "speed" or d.direction)
            self.color_group.addButton(button)
            self.color_buttons[key] = button
            v.addWidget(button)
        self.color_group.buttonToggled.connect(self._color_clicked)
        self.color_hint = _hint()
        v.addWidget(self.color_hint)

        v.addWidget(_section("Camera"))
        grid = QGridLayout()
        fit = QPushButton("Fit to data")
        fit.clicked.connect(self.fit_view)
        grid.addWidget(fit, 0, 0, 1, 3)
        for col, name in enumerate(("Front", "Side", "Top")):
            button = QPushButton(name)
            button.clicked.connect(lambda _=False, n=name: self.camera_preset(n))
            grid.addWidget(button, 1, col)
        v.addLayout(grid)
        self.perspective_box = QCheckBox("Perspective")
        self.perspective_box.toggled.connect(self.set_perspective)
        v.addWidget(self.perspective_box)

        v.addWidget(_section("Layers"))
        self.vessel_box = QCheckBox("Reconstructed vessels")
        self.vessel_box.setChecked(True)
        self.vessel_box.toggled.connect(self.set_vessels_visible)
        v.addWidget(self.vessel_box)
        row = QHBoxLayout()
        self.vessel_opacity = QSlider(Qt.Orientation.Horizontal)
        self.vessel_opacity.setRange(2, 100)
        self.vessel_opacity.setValue(25)
        self.vessel_opacity.valueChanged.connect(self.set_vessel_opacity)
        self.vessel_label = _hint("25%")
        self.vessel_label.setMinimumWidth(36)
        row.addWidget(QLabel("Opacity"))
        row.addWidget(self.vessel_opacity, stretch=1)
        row.addWidget(self.vessel_label)
        v.addLayout(row)
        v.addWidget(_hint((self.vessel_note+" · " if self.vessel_note else "")
                          + f"{self.vessel_mesh.n_cells:,} triangles · boundary of the segmented lumen"))
        v.addStretch(1)
        self._color_hint()
        return panel

    def _inspector(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("RightPanel")
        panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        panel.setFixedWidth(280)
        v = QVBoxLayout(panel)
        v.setContentsMargins(16, 12, 16, 16)
        v.addWidget(_section("Bubble"))
        self.inspect_hint = _hint()
        v.addWidget(self.inspect_hint)
        self.inspect_rows = {}
        for key in ("Track", "File", "Frame", "Position (mm)", "Shown", "Track speed", "Direction", "Track length"):
            name = QLabel(key)
            name.setProperty("role", "key")
            value = QLabel("–")
            value.setProperty("role", "value")
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            v.addWidget(name)
            v.addWidget(value)
            self.inspect_rows[key] = value
        self.clear_button = QPushButton("Clear selection")
        self.clear_button.clicked.connect(lambda: self.select(None))
        v.addWidget(self.clear_button)
        readers = sorted(set(self.data.report.get("readers", [])))
        v.addWidget(_hint("Read with: "+", ".join(readers) if readers else ""))
        v.addStretch(1)
        return panel

    # --- clock (the rat-brain viewer's viewer.anchor / tick) ---------------------------------
    def frames(self) -> int:
        return self.data.frames(self.ordered)

    def _hz(self) -> float:
        return self.data.hz(self.position, self.ordered)

    def anchor(self):
        self.frame_anchor = self.position+self.phase
        self.time_anchor = perf_counter()
        self.anchor_block = self.data.locate(self.position, self.ordered)[0]
        self.steps = substeps(self._hz(), self.rate)
        self.next_due = self.time_anchor+self.sample_interval()

    def sample_interval(self) -> float:
        if self.rate > .10:
            return 1/60.
        steps = 1 if self.data.last_in_file(self.position, self.ordered) else self.steps
        return 1./(self._hz()*self.rate*steps)

    def set_playing(self, on: bool):
        if self.playing == on:
            return
        self.playing = on
        if not on:
            # Pausing shows a measured frame: the nearer one.
            self.position = min(self.frames(), self.position+int(self.phase >= .5)) if self.frames() else 1
            self.phase = 0.
        elif self.ordered and self.position >= self.frames():
            self.position = 1
        self.anchor()
        self.play_button.setText("❚❚" if on else "▶")
        self.show_now()

    def toggle_play(self):
        self.set_playing(not self.playing)

    def tick(self):
        limit = self.frames()
        if not self.playing or self.closed or limit == 0:
            return
        if self.ordered and self.position >= limit:
            self.set_playing(False)
            return
        now = perf_counter()
        if now < self.next_due:
            return
        if self.rate <= .10:
            step = math.floor(self.phase*self.steps+1.e-8)+1
            if step >= self.steps or self.data.last_in_file(self.position, self.ordered):
                self.position = self.position % limit+1
                self.phase = 0.
            else:
                self.phase = step/self.steps
        else:
            target = self.frame_anchor+(now-self.time_anchor)*self._hz()*self.rate
            where = min(target, limit) if self.ordered else 1+(target-1) % limit
            self.position = int(where)
            self.phase = 0. if self.data.last_in_file(self.position, self.ordered) else where-self.position
        if self.data.locate(self.position, self.ordered)[0] != self.anchor_block:
            self.anchor()  # a new file can have another frame interval
        else:
            self.next_due = max(now, self.next_due+self.sample_interval())
        self.show_now()

    def seek(self, position: int):
        self.set_playing(False)
        self.position = max(1, min(self.frames(), int(position)))
        self.phase = 0.
        self.anchor()
        self.show_now()

    def step(self, delta: int):
        self.seek(self.position+delta)

    def _slider_changed(self, value: int):
        if value != self.position:
            self.seek(value)

    def change_rate(self, index: int):
        self.rate = self.speed_box.itemData(index)
        self.anchor()

    def _timeline_clicked(self, button, checked):
        if not checked:
            return
        ordered = bool(button.property("ordered"))
        if ordered == self.ordered:
            return
        block, local = self.data.locate(self.position, self.ordered)
        if block is not None:
            self.last_block = block
        self.ordered = ordered
        if ordered:
            self.position = int(self.data.file_start[self.last_block])+min(local, int(self.data.per_file[self.last_block]))
        else:
            self.position = local
        self.position = max(1, min(self.frames(), self.position))
        self.selected = None if not ordered else self.selected
        self._update_slider()
        self.anchor()
        self.show_now()

    def jump_file(self, index: int):
        if not self.ordered:
            self.timeline_group.buttons()[0].setChecked(True)
        self.seek(int(self.data.file_start[index])+1)

    def _update_slider(self):
        self.slider.blockSignals(True)
        self.slider.setRange(1, max(1, self.frames()))
        self.slider.setValue(self.position)
        self.slider.blockSignals(False)
        self.file_picker.setEnabled(self.ordered)
        self.timeline_hint.setText(
            "Files play one after another; the unknown gaps between recordings are excluded."
            if self.ordered else "Every file at the same within-file frame number.")

    # --- drawing -------------------------------------------------------------------------
    def show_now(self):
        if self.closed:
            return
        from ulmvis.rendering.reference_bubbles import display_radii
        d = self.data
        if self.frames():
            self._rows, self._xyz, self._moving = d.heads(self.position, self.phase, self.ordered)
        tracks = d.track[self._rows]
        self.ref.update(self._xyz, d.colours(tracks, self.color_mode), display_radii(tracks))
        self.ref.actor.SetVisibility(len(self._rows) > 0)
        self.slider.blockSignals(True)
        self.slider.setValue(self.position)
        self.slider.blockSignals(False)
        block, local = d.locate(self.position, self.ordered)
        seconds = d.time_s(self.position, self.phase, self.ordered)
        if block is not None:
            self.last_block = block
            if self.file_picker.currentIndex() != block:
                self.file_picker.setCurrentIndex(block)
            self.file_note.setText(f"Frame {local:03d} / {d.per_file[block]} in file {d.names[block]}")
            self.clock.setText(f"Frame {self.position:,} / {d.total:,}   ·   Acquired time {seconds:.4f} s")
        else:
            self.file_note.setText(f"{len(d.names)} files overlaid by frame number")
            self.clock.setText(f"Frame {local:03d} / {d.overlay_frames}   ·   {seconds*1000:.1f} ms")
        moving = int(self._moving.sum())
        self.info.setText(f"Bubbles in view {len(self._rows):,}"
                          + (f" · {moving:,} between frames" if self.phase > 0 else " · measured frame"))
        self._show_selection()
        self._render()

    def _render(self):
        if self.marker.GetVisibility():
            camera = self.plotter.camera
            if camera.parallel_projection:
                scale = camera.parallel_scale
            else:
                scale = np.linalg.norm(np.subtract(camera.position, camera.focal_point))*np.tan(np.radians(camera.view_angle/2))
            self.marker.scale = [.025*scale]*3
        self.plotter.render()

    # --- colour --------------------------------------------------------------------------
    def _color_clicked(self, button, checked):
        if checked:
            self.color_mode = button.property("color")
            self._color_hint()
            self._set_legend()
            self.show_now()

    def _color_hint(self):
        d = self.data
        if self.color_mode == "direction":
            text = ("Each track's displacement along the rat_brain_250225 reference axis (dataset_spec.json): gold "
                    "along, blue against, lilac when it moved less than 0.025 mm or less than a quarter of its path "
                    "along the axis.")
        else:
            text = "Each track's median 3D step speed between consecutive frames, 0–40 mm/s; grey: seen once."
        if not d.direction:
            text += (" Flow direction needs the reference axis, which exists only for the rat_brain_250225 files "
                     "at 9 µm per unit.")
        self.color_hint.setText(text)

    def _set_legend(self):
        if self.color_mode == "speed":
            rgb = speed_rgb(np.linspace(0, 40, 300))
            image = np.ascontiguousarray(np.tile(rgb[None, :, :], (10, 1, 1)))
            self.legend.setPixmap(QPixmap.fromImage(QImage(image.data, 300, 10, 900, QImage.Format.Format_RGB888).copy()))
            self.legend_low.setText("0")
            self.legend_high.setText("20      40+ mm/s")
            meaning = "Colour: track speed (median 3D step speed)"
        else:
            self.legend.clear()
            self.legend.setText("   ".join(f"<span style='color:#{r:02x}{g:02x}{b:02x}'>●</span> {name}"
                                           for (r, g, b), name in zip(DIRECTION, ("Along", "Against", "Uncertain"))))
            self.legend_low.setText("")
            self.legend_high.setText("")
            meaning = "Colour: flow direction against the rat_brain_250225 reference axis"
        self.meaning.setText(meaning+" · Vessels: Wenyu's Jerman reconstruction · Bubbles: the rat-brain viewer's "
                             "measured tracks · Drag to rotate, scroll to zoom, click a bubble to inspect")

    # --- camera and layers ---------------------------------------------------------------
    def fit_view(self):
        low, high = self.bounds[:, 0], self.bounds[:, 1]
        centre, size = (low+high)/2, float(np.linalg.norm(high-low)) or 1.
        camera = self.plotter.camera
        direction = np.asarray(camera.position)-np.asarray(camera.focal_point)
        direction = direction/np.linalg.norm(direction) if np.linalg.norm(direction) > 0 else np.array([0., -1., 0.])
        camera.focal_point = centre
        camera.position = centre+direction*2.5*size
        camera.parallel_scale = .5*size
        if not camera.parallel_projection:
            camera.view_angle = float(np.degrees(2*np.arctan(.5*size/(2.5*size))))
        self.plotter.renderer.ResetCameraClippingRange()
        self._render()

    def camera_preset(self, name: str):
        camera = self.plotter.camera
        direction, up = {"Front": ((0, -1, 0), (0, 0, 1)), "Side": ((1, 0, 0), (0, 0, 1)), "Top": ((0, 0, 1), (0, 1, 0))}[name]
        distance = np.linalg.norm(np.asarray(camera.position)-camera.focal_point)
        camera.position = np.asarray(camera.focal_point)+distance*np.asarray(direction)
        camera.up = up
        self.plotter.renderer.ResetCameraClippingRange()
        self._render()

    def set_perspective(self, enabled: bool):
        camera = self.plotter.camera
        distance = np.linalg.norm(np.asarray(camera.position)-camera.focal_point)
        if enabled:
            camera.view_angle = float(np.degrees(2*np.arctan(camera.parallel_scale/distance)))
        else:
            camera.parallel_scale = distance*np.tan(np.radians(camera.view_angle/2))
        camera.parallel_projection = not enabled
        self.plotter.renderer.ResetCameraClippingRange()
        self._render()

    def set_vessels_visible(self, value: bool):
        self.vessel_actor.SetVisibility(value)
        self.vessel_opacity.setEnabled(value)
        self._render()

    def set_vessel_opacity(self, value: int):
        self.vessel_actor.prop.opacity = value/100
        self.vessel_label.setText(f"{value}%")
        self._render()

    def save_screenshot(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save screenshot", str(self.session/"view.png"), "PNG image (*.png)")
        if path:
            self.plotter.screenshot(path)

    def toggle_fullscreen(self):
        self.showMaximized() if self.isFullScreen() else self.showFullScreen()
        self.fullscreen_button.setText("Exit full screen" if self.isFullScreen() else "Full screen")

    # --- click a bubble ------------------------------------------------------------------
    def eventFilter(self, watched, event):
        if watched is getattr(self, "plotter", None):
            kind = event.type()
            if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._press_at = event.position()
            elif kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                start, end = self._press_at, event.position()
                self._press_at = None
                if start is not None and abs(end.x()-start.x())+abs(end.y()-start.y()) <= 4:  # a click, not a drag
                    # Let VTK handle the release first; it then holds the click in its own pixel coordinates.
                    QTimer.singleShot(0, self._pick_at_last_click)
        return super().eventFilter(watched, event)

    def _pick_at_last_click(self):
        if self.closed:
            return
        try:
            x, y = self.plotter.iren.interactor.GetEventPosition()
            hit = self._bubble_at(x, y)
        except Exception as error:  # show the reason instead of failing silently
            self.inspect_hint.setText(f"Could not pick a bubble: {type(error).__name__}: {error}")
            return
        self.select(hit)
        if hit is None:
            self.inspect_hint.setText("No bubble under the cursor. Click directly on a bubble (zooming in helps).")

    def _bubble_at(self, x: int, y: int, tolerance_px: float = 14.) -> int | None:
        """Track of the shown bubble nearest the click (nearest to the camera on ties)."""
        if len(self._rows) == 0:
            return None
        renderer = self.plotter.renderer
        width, height = renderer.GetSize()
        ox, oy = renderer.GetOrigin()
        matrix = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), -1, 1)
        m = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        clip = np.c_[self._xyz, np.ones(len(self._xyz))]@m.T
        ndc = clip[:, :3]/clip[:, 3:4]
        px = np.c_[ox+(ndc[:, 0]+1)*width/2, oy+(ndc[:, 1]+1)*height/2]
        distance = np.hypot(px[:, 0]-x, px[:, 1]-y)
        near = np.flatnonzero((distance <= tolerance_px) & (np.abs(ndc[:, 2]) <= 1))
        if len(near) == 0:
            return None
        best = near[np.lexsort((ndc[near, 2], np.round(distance[near]/4)))[0]]
        return int(self.data.track[self._rows[best]])

    def select(self, track: int | None):
        self.selected = track
        self._show_selection()
        self._render()

    def _show_selection(self):
        rows, d = self.inspect_rows, self.data
        hit = np.flatnonzero(d.track[self._rows] == self.selected) if self.selected is not None else []
        if len(hit) == 0:
            self.inspect_hint.setText("That track has no detection at this time. Click another bubble."
                                      if self.selected is not None else
                                      "Click a bubble to see its details. It stays marked while it moves.")
            for value in rows.values():
                value.setText("–")
            self.marker.SetVisibility(False)
            self.clear_button.setEnabled(self.selected is not None)
            return
        i = int(hit[0])
        row, track = int(self._rows[i]), int(self.selected)
        block = int(d.track_file[track])
        speed, hue = float(d.speed[track]), int(d.hue[track])
        xyz = self._xyz[i]
        first = int(d.first_frame[track])
        rows["Track"].setText(f"cell {int(d.track_cell[track])+1} of its file")
        rows["File"].setText(d.names[block])
        rows["Frame"].setText(f"{int(d.frame[row])} of {int(d.per_file[block])}")
        rows["Position (mm)"].setText(f"x {xyz[0]:.4f}   y {xyz[1]:.4f}   z {xyz[2]:.4f}")
        if self._moving[i]:
            rows["Shown"].setText(f"straight-line step {self.phase*100:.0f}% of the way to frame {int(d.frame[row])+1}")
        else:
            rows["Shown"].setText("measured position")
        rows["Track speed"].setText("seen once (unknown)" if not np.isfinite(speed) else f"{speed:.2f} mm/s (median step)")
        rows["Direction"].setText(DIRECTION_NAMES[hue] if hue != NO_HUE else "– (no reference axis for these data)")
        n = int(d.track_length[track])
        rows["Track length"].setText(f"{n} detections, frames {first}–{first+n-1}")
        self.inspect_hint.setText("Selected. The ring follows this track.")
        self.marker.position = xyz
        self.marker.SetVisibility(True)
        self.clear_button.setEnabled(True)

    def closeEvent(self, event):
        if not self.closed:
            self.closed = True
            self.timer.stop()
            self.plotter.close()
        super().closeEvent(event)
