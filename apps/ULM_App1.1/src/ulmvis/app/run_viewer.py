"""Viewer for a launcher run, laid out like the rat-brain viewer: header, 3D view, its side panel, transport.

Everything shown is the group's methods:
- vessels: Wenyu's Jerman reconstruction (``outputs/jerman/vessel_surface.vtp``);
- bubbles: the rat-brain viewer's own code (``rendering/rat_brain_viewer``, via
  ``ulmvis.measured.rat_playback``) on its playback cache: file order or frame overlay with each file's
  length and rate, straight-line steps between consecutive frames of a track, track-speed and
  flow-direction colours on the selection's own reference axis, its clock, its View presets
  (``Dataset.home``) and its depth slice;
- styles: its Style menu, drawn by its own renderer (``ulmvis.measured.styles``) behind the vessels.
The run viewer adds the vessel layer, track inspection, screenshots and film export
(``ulmvis.measured.film``).
"""
from __future__ import annotations
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame,
                               QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QProgressDialog, QPushButton, QScrollArea, QSizePolicy, QSlider, QStackedWidget,
                               QToolButton, QVBoxLayout, QWidget)

from .quick_guide import GuideButton, Step
from ulmvis.fittedflow.coloring import CONFIG as RELEASE
from ulmvis.measured.film import DEFAULT_PLAYBACK_RATE
from ulmvis.measured.rat_playback import DEFAULT_RATE, DIRECTION, DIRECTION_NAMES, RATES, substeps
from ulmvis.measured.styles import LOOKS, RatStyles

COLOUR_NAMES = {"direction": "Flow direction", "speed": "Track speed"}  # its viewer.COLOUR_NAMES
# Its viewer.MODES; a selection (every app run) shows "Full view" for "Whole brain", as its viewer does.
MODES = {"side": "Full view (side)", "front": "Full view (front)", "detail": "Gold/blue close-up"}
# Its viewer.STYLES, plus the app's foldable section and progress dialog.
STYLE = """
QWidget { background:#12111c; color:#ece8f3; }
QFrame#panel { background:#1b1927; border:1px solid #373244; border-radius:10px; }
QFrame#panel QLabel, QFrame#panel QWidget#clear, QFrame#panel QCheckBox { background:transparent; }
QScrollArea#panelScroll, QScrollArea#panelScroll > QWidget > QWidget { background:transparent; border:none; }
QLabel#title { font-size:26px; font-weight:600; }
QLabel#sub, QLabel#help { color:#bdb3c6; font-size:13px; }
QLabel#section { color:#bbafc9; font-size:13px; font-weight:600; }
QLabel#readout { color:#f4edf6; font-size:18px; font-weight:600; }
QLabel#key { color:#bdb3c6; font-size:12px; }
QPushButton, QComboBox { background:#242130; border:1px solid #443e51;
                         border-radius:6px; padding:6px 12px; min-height:19px; }
QPushButton:hover, QComboBox:hover { background:#343042; border-color:#686077; }
QPushButton:checked { background:#493c28; color:#ffe197; border-color:#947644; }
QPushButton#play { background:#f1cd83; color:#211b14; border:0; font-weight:600; }
QPushButton#play:hover { background:#ffe0a2; }
QPushButton:focus, QComboBox:focus { border:1px solid #c5a76d; }
QToolButton#fold { background:transparent; border:none; color:#bbafc9; font-size:13px; font-weight:600; padding:2px 0; }
QSlider::groove:horizontal { height:5px; border-radius:2px; background:#393344; }
QSlider::sub-page:horizontal { background:#b89153; border-radius:2px; }
QSlider::handle:horizontal { background:#ffdf9e; width:13px; margin:-5px 0; border-radius:6px; }
QCheckBox::indicator { width:15px; height:15px; border-radius:4px; border:1px solid #443e51; background:#242130; }
QCheckBox::indicator:checked { background:#b89153; border-color:#b89153; }
QToolTip, QLabel#focusNotice { background:#302b3e; color:#f8f1fb; padding:4px; border:1px solid #655971; }
"""
INSPECT_KEYS = ("Track", "File", "Frame", "Position (mm)", "Shown", "Track speed", "Direction", "Track length")


def label(text: str = "", kind: str | None = None) -> QLabel:  # its viewer.label
    item = QLabel(text)
    if kind:
        item.setObjectName(kind)
    return item


def playback_speed_box(initial_rate: float) -> QComboBox:
    box = QComboBox()
    for rate in RATES:
        box.addItem(f"{rate:.3f}×" if rate == .025 else f"{rate:.2f}×", rate)
    box.setCurrentIndex(box.findData(initial_rate))
    return box


def apply_camera(camera, shot) -> None:
    """Its orthographic Camera (centre, axes: right, up, towards the viewer; field height) on a VTK camera."""
    center, axes = np.asarray(shot.center, float), np.asarray(shot.axes, float)
    camera.parallel_projection = True
    camera.focal_point = center
    camera.position = center+axes[2]*max(4*float(shot.height), 1.)
    camera.up = axes[1]
    camera.parallel_scale = float(shot.height)/2


class FilmOptions(QDialog):
    """Set bubble playback speed, resolution, output frame rate and encoding quality for one film."""

    def __init__(self, parent, film):
        super().__init__(parent)
        self.film = film
        self.setWindowTitle("Export film")
        form = QFormLayout(self)
        self.resolution = self._slider(form, "Resolution", 0, len(film.RESOLUTIONS)-1,
                                       [size for _, size in film.RESOLUTIONS].index(film.SIZE),
                                       lambda i: "{} · {} × {}".format(film.RESOLUTIONS[i][0], *film.RESOLUTIONS[i][1]))
        self.playback_speed = playback_speed_box(DEFAULT_PLAYBACK_RATE)
        self.playback_speed.setToolTip("At 0.05×, each second of video advances the bubble timeline by 0.05 seconds.")
        form.addRow("Bubble playback speed", self.playback_speed)
        self.fps = self._slider(form, "Frame rate", *film.FPS_RANGE, film.FPS, lambda v: f"{v} fps")
        self.quality = self._slider(form, "Quality", *film.QUALITY_RANGE, film.QUALITY,
                                    lambda v: f"{v} / 10", tracking=False)
        self.quality.valueChanged.connect(self._warn_about_quality_10)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    @staticmethod
    def _slider(form, name, low, high, value, text, *, tracking=True):
        row = QHBoxLayout()
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setTracking(tracking)
        slider.setValue(value)
        slider.setMinimumWidth(260)
        shown = label(text(value))
        shown.setMinimumWidth(150)
        def show_value(v):
            shown.setText(text(v))

        slider.valueChanged.connect(show_value)
        if not tracking:
            slider.sliderMoved.connect(show_value)
        row.addWidget(slider, 1)
        row.addWidget(shown)
        form.addRow(name, row)
        return slider

    def _warn_about_quality_10(self, value: int) -> None:
        if value == 10:
            QMessageBox.warning(self, "Quality 10 playback",
                                "Some video players cannot play the lossless H.264 video exported at Quality 10. "
                                "Choose Quality 9 for wider compatibility.")

    def values(self) -> tuple[tuple[int, int], int, int, float]:
        size = self.film.RESOLUTIONS[self.resolution.value()][1]
        return size, self.fps.value(), self.quality.value(), self.playback_speed.currentData()


class RunViewer(QMainWindow):
    def __init__(self, *, measured: Path, vessel_mesh: Path | None, session: Path, run_name: str = "", vessel_note: str = ""):
        super().__init__()
        import pyvista as pv
        from pyvista.plotting.themes import Theme
        from pyvistaqt import QtInteractor
        from ulmvis.measured.rat_playback import RatPlayback
        from ulmvis.rendering.fittedflow_look import add_release_lights
        self.closed = False
        self.session = Path(session)
        self.session.mkdir(parents=True, exist_ok=True)
        self.vessel_note, self.run_name = vessel_note, run_name
        self.vessel_mesh_path = Path(vessel_mesh) if vessel_mesh is not None else None  # None: Render only
        try:
            self.data = RatPlayback(measured)
        except ImportError as error:
            raise RuntimeError(f"The rat-brain viewer's code needs numba and opencv-python-headless ({error.name} is "
                               "missing): pip install -e \".[viewer]\"") from error
        meta = self.data.data.meta
        inputs = meta.get("inputs", [])
        self.track_clock = any(row.get("kind") == "tracks" for row in inputs)
        self.slab_depth = float(meta["reference"]["half_depth"])  # its viewer.slab_depth
        self.ordered = False  # Frame overlay
        self.position, self.phase = 1, 0.
        self.last_block = 0
        self.rate = DEFAULT_RATE
        self.steps = 2
        self.playing = False
        self.color_mode = "direction"
        self.mode = "side"
        self.depth_slice = False
        self._focus_point: tuple[float, float, float] | None = None
        self.selected: int | None = None
        self._rows, self._source = None, None
        self._xyz = np.zeros((0, 3))
        self._moving = np.zeros(0, bool)
        self.look = LOOKS[0][1]
        self.light = "left"
        self.styles = RatStyles(self.data)
        self._style_key = None
        self._texture = None
        self.setWindowTitle(f"ULMvis | {run_name or 'run'} | "
                            +("Vessels + measured bubbles" if vessel_mesh is not None else "Measured bubbles"))
        self.resize(1500, 920)

        theme = Theme()
        theme.background, theme.font.color = "black", "white"
        self.plotter = QtInteractor(None, auto_update=False, off_screen=False, theme=theme, lighting="none")
        add_release_lights(self.plotter)
        self.plotter.setAcceptDrops(False)
        self.plotter.enable_trackball_style()
        self.plotter.iren.clear_key_event_callbacks()
        self.plotter.iren.interactor.RemoveObservers("CharEvent")
        pv.global_theme.allow_empty_mesh = True
        self.vessel_mesh = pv.read(vessel_mesh) if vessel_mesh is not None else pv.PolyData()
        self.vessel_actor = self.plotter.add_mesh(
            self.vessel_mesh, color="#9fb3c8", opacity=.25, smooth_shading=True, name="reconstructed_vessels",
            ambient=.35, diffuse=.75, specular=.1, reset_camera=False)
        self.marker = self.plotter.add_mesh(pv.Sphere(radius=1., theta_resolution=24, phi_resolution=12),
                                            color="white", style="wireframe", line_width=1.5, lighting=False,
                                            name="selected_bubble", reset_camera=False)
        self.marker.SetVisibility(False)
        prop = self.vessel_actor.prop  # tuned for one headlight; the three camera lights give ~3.9x
        prop.diffuse, prop.specular = .75/3.9, .1/3.9
        self.plotter.set_background(RELEASE["background"])
        self._press_at = None
        self._click_frame = None
        self.plotter.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.focus_notice = QLabel(self.plotter)
        self.focus_notice.setObjectName("focusNotice")
        self.focus_notice.setTextFormat(Qt.TextFormat.PlainText)
        self.focus_notice.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.focus_notice.hide()
        self.focus_notice_timer = QTimer(self.focus_notice)
        self.focus_notice_timer.setSingleShot(True)
        self.focus_notice_timer.setInterval(1400)
        self.focus_notice_timer.timeout.connect(self.focus_notice.hide)

        self._build(inputs)
        self.setStyleSheet(STYLE)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(6)  # as its viewer; frames are due by time, not by tick
        self.timer.timeout.connect(self.tick)
        # As its viewer: scrolling draws its quick preview, then full quality 100 ms after the last step.
        self._wheeling = False
        self.wheel_timer = QTimer(self)
        self.wheel_timer.setSingleShot(True)
        self.wheel_timer.setInterval(100)
        self.wheel_timer.timeout.connect(self._wheel_settled)
        self.plotter.installEventFilter(self)
        self.plotter.ren_win.AddObserver("StartEvent", self._before_render)
        QTimer.singleShot(0, lambda: self.home(self.mode))
        self.show_now()
        self.set_playing(True)  # its viewer starts playing
        self.timer.start()

    # --- layout (its viewer.Window) ------------------------------------------------------
    def _build(self, inputs):
        base = QWidget()
        self.setCentralWidget(base)
        root = QVBoxLayout(base)
        root.setContentsMargins(20, 15, 20, 13)
        root.setSpacing(12)
        header = QHBoxLayout()
        root.addLayout(header)
        identity = QVBoxLayout()
        identity.setSpacing(1)
        self.heading = label("", "title")  # not shown: controls only
        self.heading.setVisible(False)
        header.addLayout(identity)
        self.guide_button = GuideButton("viewer", self)
        header.addWidget(self.guide_button)
        header.addStretch()
        shot = QPushButton("Save screenshot")
        shot.clicked.connect(self.save_screenshot)
        header.addWidget(shot)
        self.film_button = QPushButton("Export film…")
        self.film_button.setToolTip("Turn around the full view, then zoom in on a vessel segment selected "
                                    "from the measured bubbles. Choose bubble playback speed, resolution, frame rate and quality.")
        self.film_button.clicked.connect(self.export_film)
        header.addWidget(self.film_button)
        header.addWidget(label("Timeline", "sub"))
        self.timeline = QComboBox()
        self.timeline.addItem("File order", True)
        self.timeline.addItem("Frame overlay", False)
        self.timeline.setCurrentIndex(self.timeline.findData(self.ordered))
        self.timeline.setToolTip("File order plays each acquisition in turn. Frame overlay aligns matching frame "
                                 "numbers across acquisitions.")
        self.timeline.currentIndexChanged.connect(self.change_timeline)
        header.addWidget(self.timeline)
        self.device = label("", "sub")
        header.addWidget(self.device)
        self.fullscreen_button = QPushButton("Full screen")
        self.fullscreen_button.setToolTip("F11")
        self.fullscreen_button.clicked.connect(self.toggle_fullscreen)
        header.addWidget(self.fullscreen_button)

        body = QHBoxLayout()
        body.setSpacing(13)
        root.addLayout(body, 1)
        body.addWidget(self.plotter, 1)
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(276)
        body.addWidget(panel)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setObjectName("panelScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        content = QWidget()
        content.setObjectName("clear")
        scroll.setWidget(content)
        side = QVBoxLayout(content)
        side.setContentsMargins(16, 17, 16, 16)
        side.setSpacing(9)
        side.addWidget(label("View", "section"))
        self.views = {}
        for mode, name in MODES.items():
            button = QPushButton(name)
            button.setCheckable(True)
            button.setChecked(mode == self.mode)
            button.clicked.connect(lambda _=False, k=mode: self.home(k))
            side.addWidget(button)
            self.views[mode] = button
        side.addSpacing(5)
        row = QHBoxLayout()
        row.addWidget(label("Style", "section"))
        self.style_box = QComboBox()
        for name, look in LOOKS:
            self.style_box.addItem(name, look)
        self.style_box.setCurrentIndex(self.style_box.findData(self.look))
        self.style_box.setToolTip("Microbubble close-up shows current positions as matte particles. "
                                 "Dimmer particles mark recent positions. Pause to compare styles on the same frame.")
        self.style_box.currentIndexChanged.connect(self.set_style)
        row.addWidget(self.style_box, 1)
        side.addLayout(row)
        self.lamp = QPushButton("Key light · upper left")
        self.lamp.setToolTip("Switch the key light between the upper left and upper right.")
        self.lamp.clicked.connect(self.change_light)
        self.lamp.setVisible(self.look == "studio")
        side.addWidget(self.lamp)
        self._colour_controls(side)
        side.addSpacing(11)
        self.slab = QPushButton("Depth slice")
        self.slab.setCheckable(True)
        self.slab.setToolTip(f"Left-click to set the focus. Show positions within {self.slab_depth:.3g} mm on either side. "
                             "The vessels are not cut.")
        self.slab.clicked.connect(self.set_depth_slice)
        side.addWidget(self.slab)

        side.addSpacing(6)
        vessel_heading = label("Vessels", "section")
        side.addWidget(vessel_heading)
        self.vessel_box = QCheckBox("Reconstructed vessels")
        self.vessel_box.setChecked(True)
        self.vessel_box.setToolTip(self.vessel_note+f" · {self.vessel_mesh.n_cells:,} triangles")
        self.vessel_box.toggled.connect(self.set_vessels_visible)
        side.addWidget(self.vessel_box)
        row = QHBoxLayout()
        self.vessel_opacity = QSlider(Qt.Orientation.Horizontal)
        self.vessel_opacity.setRange(2, 100)
        self.vessel_opacity.setValue(25)
        self.vessel_opacity.valueChanged.connect(self.set_vessel_opacity)
        self.vessel_label = label("25%", "help")
        self.vessel_label.setMinimumWidth(36)
        opacity_label = label("Opacity", "help")
        row.addWidget(opacity_label)
        row.addWidget(self.vessel_opacity, 1)
        row.addWidget(self.vessel_label)
        side.addLayout(row)
        if self.vessel_mesh_path is None:  # Render only: no vessel controls
            self.vessel_box.blockSignals(True)
            self.vessel_box.setChecked(False)
            self.vessel_box.blockSignals(False)
            self.vessel_actor.SetVisibility(False)
            for widget in (vessel_heading, self.vessel_box, opacity_label, self.vessel_opacity, self.vessel_label):
                widget.hide()

        side.addSpacing(6)
        self.fold = QToolButton()
        self.fold.setObjectName("fold")
        self.fold.setCheckable(True)
        self.fold.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.fold.setArrowType(Qt.ArrowType.RightArrow)
        self.fold.setText("Track bubble")
        self.fold.setToolTip("Left-click to focus. Right-click a microbubble to inspect its track.")
        self.fold.toggled.connect(self.set_folded)
        side.addWidget(self.fold)
        self.inspector = QWidget()
        self.inspector.setObjectName("clear")
        details = QVBoxLayout(self.inspector)
        details.setContentsMargins(4, 0, 0, 0)
        details.setSpacing(2)
        self.inspect_hint = label("", "help")  # shown only for a picking error
        self.inspect_hint.setWordWrap(True)
        self.inspect_hint.setVisible(False)
        details.addWidget(self.inspect_hint)
        self.inspect_rows = {}
        for key in INSPECT_KEYS:
            details.addWidget(label(key, "key"))
            value = label("–")
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            details.addWidget(value)
            self.inspect_rows[key] = value
        self.clear_button = QPushButton("Clear selection")
        self.clear_button.clicked.connect(lambda: self.select(None))
        details.addWidget(self.clear_button)
        self.inspector.setVisible(False)
        side.addWidget(self.inspector)

        side.addStretch()
        side.addWidget(label("Bubbles in view", "section"))
        self.heads = label("…", "readout")
        side.addWidget(self.heads)
        self.file_picker = QComboBox()
        for block, name in enumerate(self.data.names, 1):
            self.file_picker.addItem(f"{block:03d} / {len(self.data.names)}")
            self.file_picker.setItemData(block-1, name, Qt.ItemDataRole.ToolTipRole)
        row = QHBoxLayout()
        row.addWidget(label("File", "section"))
        row.addWidget(self.file_picker, 1)
        side.addLayout(row)
        self.file_picker.activated.connect(self.jump_file)
        self.source_note = label("", "help")  # not shown: controls only
        self.source_note.setVisible(False)

        transport = QHBoxLayout()
        transport.setSpacing(8)
        root.addLayout(transport)
        self.play_button = QPushButton("Pause")
        self.play_button.setObjectName("play")
        self.play_button.setMinimumWidth(63)
        self.play_button.clicked.connect(self.toggle_play)
        transport.addWidget(self.play_button)
        for text, delta in (("‹", -1), ("›", 1)):
            button = QPushButton(text)
            button.setFixedWidth(35)
            button.setToolTip("Previous frame" if delta < 0 else "Next frame")
            button.clicked.connect(lambda _=False, d=delta: self.step(d))
            transport.addWidget(button)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.sliderPressed.connect(lambda: self.set_playing(False))
        self.slider.valueChanged.connect(self._slider_changed)
        transport.addWidget(self.slider, 1)
        self.clock = label("")
        transport.addWidget(self.clock)
        self.speed_box = playback_speed_box(self.rate)
        self.speed_box.setToolTip("Slow playback interpolates consecutive positions. Pause or use the arrow keys to "
                                  "step through the file timeline.")
        self.speed_box.currentIndexChanged.connect(self.change_rate)
        transport.addWidget(self.speed_box)
        for key, action in (("Space", self.toggle_play), ("Left", lambda: self.step(-1)), ("Right", lambda: self.step(1)),
                            ("F11", self.toggle_fullscreen), ("R", lambda: self.home(self.mode)),
                            ("Escape", lambda: self.showMaximized() if self.isFullScreen() else None)):
            QShortcut(QKeySequence(key), self, activated=action)
        self._update_slider()
        self._show_heading()
        self._show_device()
        self.guide_button.steps = (
            Step(self.plotter, "Focus and navigate",
                 "<b>Left-click</b> a vessel to set the focus depth. <b>Left-drag</b> to rotate. "
                 "Use the wheel or drag with the right button to zoom.", canvas=True),
            Step(self.fold, "Inspect a bubble",
                 "<b>Right-click</b> a visible bubble in the 3D view. <b>Track bubble</b> opens here with its "
                 "track, position and speed."),
            Step(self.play_button, "Control playback",
                 "Click <b>Play</b> or <b>Pause</b>, or press <b>Space</b>. Drag the bottom slider to a frame "
                 "and use the arrow buttons to move one frame at a time."),
            Step(self.timeline, "Compare acquisitions",
                 "<b>Frame overlay</b> aligns matching frame numbers across files. "
                 "<b>File order</b> plays one file after another."),
            Step(self.colour_picker, "Read flow direction",
                 "Choose <b>Flow direction</b> to colour motion relative to the reference axis. "
                 "<span style='color:#ffd34f'>Gold</span> follows it, <span style='color:#52d8ff'>blue</span> goes "
                 "against it and <span style='color:#c6a4d0'>lilac</span> marks uncertain direction.", placement="above"),
            Step(self.slab, "Isolate a depth slice",
                 "Left-click to set the focus, then enable <b>Depth slice</b> to see bubbles near that plane. "
                 "Use <b>View</b> and <b>Style</b> above for other angles and rendering styles."),
            Step(self.film_button, "Save a film or picture",
                 "<b>Export film…</b> makes a 15-second MP4. Choose the bubble playback speed, resolution, frame rate and quality. "
                 "For a PNG of the current view, use <b>Save screenshot</b>.", placement="below"),
        )

    def _colour_controls(self, side):  # its viewer.add_colour_controls
        row = QHBoxLayout()
        row.addWidget(label("Colour", "section"))
        self.colour_picker = QComboBox()
        for value, name in COLOUR_NAMES.items():
            self.colour_picker.addItem(name, value)
        self.colour_picker.setCurrentIndex(self.colour_picker.findData(self.color_mode))
        row.addWidget(self.colour_picker, 1)
        side.addLayout(row)
        self.legend = QStackedWidget()
        self.legend.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        side.addWidget(self.legend)
        direction, speed = QWidget(), QWidget()
        for page in (direction, speed):
            page.setObjectName("clear")
            layout = QVBoxLayout(page)
            layout.setContentsMargins(0, 2, 0, 0)
            layout.setSpacing(3)
            self.legend.addWidget(page)
        for (r, g, b), text in zip(DIRECTION, ("Along", "Against", "Uncertain")):
            item = label("●   "+text)
            item.setStyleSheet(f"color:#{r:02x}{g:02x}{b:02x};")
            direction.layout().addWidget(item)
        axis = ", ".join(f"{v:+.2f}" for v in self.data.data.meta["reference"]["direction"])
        direction.setToolTip(f"Displacement along this selection's reference axis ({axis}): the dominant direction of "
                             "track displacement. Axes differ between selections.")
        speed.layout().addWidget(label("mm/s", "help"))
        bar = QFrame()
        bar.setFixedHeight(8)
        rgb = self.data.speed_rgb(np.array([0., 12., 22., 31., 40.]))
        stops = ", ".join(f"stop:{v/40:g} rgb({r},{g},{b})" for v, (r, g, b) in zip((0, 12, 22, 31, 40), rgb))
        bar.setStyleSheet("background:qlineargradient(x1:0,y1:0,x2:1,y2:0,"+stops+");border-radius:3px;")
        speed.layout().addWidget(bar)
        ticks = QHBoxLayout()
        for i, text in enumerate(("0", "20", "40+")):
            if i:
                ticks.addStretch()
            ticks.addWidget(label(text, "help"))
        speed.layout().addLayout(ticks)
        missing = label("●   Unknown", "help")
        missing.setStyleSheet("color:rgb(%d,%d,%d);" % tuple(int(c) for c in self.data.unknown))
        speed.layout().addWidget(missing)
        speed.setToolTip("Each track is coloured by its median speed between consecutive 3D positions. A single-frame "
                         "track has no speed estimate and appears grey.")
        self.legend.setCurrentIndex(self.colour_picker.findData(self.color_mode))
        self.colour_picker.currentIndexChanged.connect(self.change_colour)

    def _show_heading(self):
        self.heading.setText("Microbubble tracks · "+COLOUR_NAMES[self.color_mode])

    def _show_device(self):
        self.device.setText(self.styles.device_label)
        self.device.setToolTip("")

    # --- clock (its viewer.anchor / sample_interval / tick) -------------------------------
    def frames(self) -> int:
        return self.data.frames(self.ordered)

    def anchor(self):
        self.frame_anchor = self.data.clock(self.position, self.phase, self.ordered)
        self.time_anchor = perf_counter()
        self.next_due = self.time_anchor+self.sample_interval()

    def sample_interval(self) -> float:
        if self.rate > .10:
            return 1/60.
        interval, boundary = self.data.interval(self.position, self.ordered)
        self.steps = substeps(interval, self.rate)
        return interval/(self.rate*(1 if boundary else self.steps))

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
        self.play_button.setText("Pause" if on else "Play")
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
            if step >= self.steps or self.data.interval(self.position, self.ordered)[1]:
                self.position = self.position % limit+1
                self.phase = 0.
            else:
                self.phase = step/self.steps
        else:
            target = self.frame_anchor+(now-self.time_anchor)*self.rate
            where = self.data.from_seconds(target, self.ordered)
            self.position = int(where)
            self.phase = 0. if self.data.interval(self.position, self.ordered)[1] else where-self.position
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

    def change_timeline(self, index: int):
        ordered = bool(self.timeline.itemData(index))
        if ordered == self.ordered:
            return
        block, local = self.data.locate(self.position, self.ordered)
        if block is not None:
            self.last_block = block
        self.ordered = ordered
        self.position = self.data.position(self.last_block, local) if ordered else local
        self.position = max(1, min(self.frames(), self.position))
        self._update_slider()
        self.anchor()
        self.show_now()

    def jump_file(self, index: int):
        if not self.ordered:
            self.timeline.setCurrentIndex(0)
        self.seek(self.data.file_start(index)+1)

    def _update_slider(self):
        self.slider.blockSignals(True)
        self.slider.setRange(1, max(1, self.frames()))
        self.slider.setValue(self.position)
        self.slider.blockSignals(False)
        self.file_picker.setEnabled(self.ordered)

    # --- what is shown ---------------------------------------------------------------------
    def _focus_center(self, camera) -> np.ndarray:
        """Centre the focal plane at the clicked depth while preserving the camera's framing."""
        center = np.asarray(camera.focal_point, float)
        if self._focus_point is None:
            return center
        # Only depth changes. The other two components would pan the image toward the click.
        forward = np.asarray(camera.direction, float)
        return center + forward * ((self._focus_point - center) @ forward)

    def _slab_mask(self, xyz: np.ndarray) -> np.ndarray:
        """Its depth slice: positions within half_depth of the focus along the view axis."""
        if not self.depth_slice or len(xyz) == 0:
            return np.ones(len(xyz), bool)
        camera = self.plotter.camera
        return np.abs((xyz-self._focus_center(camera)) @ camera.direction) <= self.slab_depth

    def show_now(self):
        if self.closed or not self.frames():
            return
        d = self.data
        self._rows, self._moving, self._source = d.heads(self.position, self.phase, self.ordered)
        self._xyz = self._rows["p"].astype(float)
        self.slider.blockSignals(True)
        self.slider.setValue(self.position)
        self.slider.blockSignals(False)
        block, local = d.locate(self.position, self.ordered)
        seconds = d.clock(self.position, self.phase, self.ordered)
        if block is not None:
            self.last_block = block
            if self.file_picker.currentIndex() != block:
                self.file_picker.setCurrentIndex(block)
            self.source_note.setText(f"{d.file_label(block)} · frame {local} / {d.file_frames(block)}")
            self.clock.setText(f"Frame {self.position:,} / {self.frames():,}  ·  {seconds:.4f} s")
        else:
            self.source_note.setText(f"{len(d.names)} files overlaid by frame number")
            self.clock.setText(f"Frame {local:03d} / {self.frames()}  ·  {seconds*1000:.1f} ms")
        self._show_selection()
        self._render()

    def _render(self):
        if self.marker.GetVisibility():
            self.marker.scale = [.025*self.plotter.camera.parallel_scale]*3
        self.plotter.render()

    # --- views (its Dataset.home) ------------------------------------------------------------
    def home(self, mode: str):
        self._focus_point = None
        self.focus_notice.hide()
        self.mode = mode
        w, h = self.plotter.renderer.GetSize()
        if w < 1 or h < 1:
            w, h = self.plotter.width(), self.plotter.height()
        cam = self.data.data.home(mode, max(1, w)/max(1, h))
        apply_camera(self.plotter.camera, cam)
        self.plotter.renderer.ResetCameraClippingRange()
        for key, button in self.views.items():
            button.setChecked(key == mode)
        self.slab.setChecked(bool(cam.slab))  # its close-up opens with the depth slice
        self.depth_slice = bool(cam.slab)
        self._style_key = None
        self.show_now()

    def set_depth_slice(self, on: bool):
        self.depth_slice = bool(on)
        self._style_key = None
        self.show_now()

    # --- styles (its renderer) -----------------------------------------------------------------
    def set_style(self, index: int):
        self.look = self.style_box.itemData(index)
        self.lamp.setVisible(self.look == "studio")
        self._style_key = None
        self.show_now()

    def change_light(self):
        self.light = "right" if self.light == "left" else "left"
        self.lamp.setText("Key light · upper right" if self.light == "right" else "Key light · upper left")
        self._style_key = None
        self._render()

    def style_picture(self, camera, w: int, h: int, position: int, phase: float, navigating: bool = False,
                      slab: float | None = None, *, remember_frame: bool = False):
        cam = self.styles.camera(camera.position, camera.focal_point, camera.up, 2*camera.parallel_scale,
                                 (self.slab_depth if self.depth_slice else 0.) if slab is None else slab)
        if slab is None:  # The interactive view uses the clicked depth. Film shots supply their own focal plane.
            cam.center = self._focus_center(camera)
        return self.styles.draw(cam, position, phase, self.ordered, w, h, self.look, self.light,
                                navigating=navigating, colour=self.color_mode, remember_frame=remember_frame)

    def _before_render(self, *_):
        if self.closed:
            return
        renderer = self.plotter.renderer
        w, h = renderer.GetSize()
        camera = self.plotter.camera
        if w < 2 or h < 2 or not camera.parallel_projection:
            return
        navigating = self._wheeling or (self._press_at is not None and self._click_frame is None)
        key = (tuple(camera.position), tuple(camera.focal_point), tuple(camera.up), camera.parallel_scale, w, h,
               self.position, self.phase, self.ordered, self.look, self.color_mode, self.light, self.depth_slice,
               self._focus_point, navigating)
        if key == self._style_key:
            return
        self._style_key = key
        try:
            rgb, count = self.style_picture(camera, w, h, self.position, self.phase,
                                            navigating, remember_frame=True)
            self._set_background(renderer, rgb)
            renderer.TexturedBackgroundOn()
            self.heads.setText(f"{int(count):,}")
            self._show_device()
        except Exception as error:
            self.styles.pick_frame = None
            renderer.TexturedBackgroundOff()
            self.heads.setText("–")
            self.device.setText(f"{self.style_box.currentText()} unavailable")
            self.device.setToolTip(f"{type(error).__name__}: {error}")
            if self.playing:
                QTimer.singleShot(0, self, lambda: self.set_playing(False))

    def _set_background(self, renderer, rgb: np.ndarray, texture=None):
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkCommonDataModel import vtkImageData
        from vtkmodules.vtkRenderingCore import vtkTexture
        h, w = rgb.shape[:2]
        image = vtkImageData()
        image.SetDimensions(w, h, 1)
        scalars = numpy_to_vtk(np.ascontiguousarray(rgb[::-1]).reshape(-1, 3), deep=True)  # VTK rows start at the bottom
        image.GetPointData().SetScalars(scalars)
        if texture is None:
            if self._texture is None:
                self._texture = vtkTexture()
                self._texture.InterpolateOff()
                renderer.SetBackgroundTexture(self._texture)
            texture = self._texture
        texture.SetInputData(image)
        texture.Modified()
        return texture

    # --- colour ---------------------------------------------------------------------------------
    def change_colour(self, index: int):
        self.color_mode = self.colour_picker.itemData(index)
        self.legend.setCurrentIndex(index)
        self._show_heading()
        self._style_key = None
        self.show_now()

    # --- vessels, screenshot, full screen --------------------------------------------------------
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

    # --- export film (ulmvis.measured.film) --------------------------------------------------------
    def export_film(self):
        from ulmvis.measured import film
        try:
            import imageio.v2 as imageio
        except ImportError:
            QMessageBox.warning(self, "Export film", "Writing MP4 needs the video extra: pip install -e \".[video]\"")
            return
        options = FilmOptions(self, film)
        if options.exec() != QDialog.DialogCode.Accepted:
            return
        size, fps, quality, playback_rate = options.values()
        path, _ = QFileDialog.getSaveFileName(self, "Export film", str(self.session/"film.mp4"), "MP4 video (*.mp4)")
        if not path:
            return
        was_playing = self.playing
        self.set_playing(False)
        times = film.frame_times(fps)
        progress = QProgressDialog("Rendering the film…", "Cancel", 0, len(times), self)
        progress.setWindowTitle("Export film")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        try:
            self._write_film(Path(path), film, imageio, times, progress, size, fps, quality, playback_rate=playback_rate)
        except Exception as error:
            QMessageBox.critical(self, "Export film", f"{type(error).__name__}: {error}")
        finally:
            progress.close()
            if was_playing:
                self.set_playing(True)

    def _write_film(self, path: Path, film, imageio, times, progress, size=None, fps=None, quality=None,
                    *, playback_rate: float = DEFAULT_PLAYBACK_RATE):
        import pyvista as pv
        from ulmvis.rendering.fittedflow_look import add_release_lights
        w, h = size or film.SIZE
        fps, quality = fps or film.FPS, quality or film.QUALITY
        aspect = w/h
        full = film.Shot(*self._home_shot("side", aspect))
        from ulmvis.measured.film_focus import vessel_focus
        start = self.data.clock(self.position, self.phase, self.ordered)
        detail = vessel_focus(self.data, start, playback_rate, self.ordered, aspect)
        corners = self.data.data.corners
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkCommonDataModel import vtkPlane, vtkPlaneCollection
        from vtkmodules.vtkRenderingCore import vtkTexture, vtkWindowToImageFilter
        off = pv.Plotter(off_screen=True, window_size=(w, h), lighting="none")
        add_release_lights(off)
        # Render and read each frame through VTK itself: PyVista's screenshot() on a plotter that was never
        # shown resets the camera once and then keeps returning that first image.
        window = off.ren_win
        window.SetOffScreenRendering(1)
        window.SetSize(w, h)
        grab = vtkWindowToImageFilter()
        grab.SetInput(window)
        grab.SetInputBufferTypeToRGB()
        grab.ReadFrontBufferOff()

        def capture() -> np.ndarray:
            window.Render()
            grab.Modified()
            grab.Update()
            image = grab.GetOutput()
            gw, gh, _ = image.GetDimensions()
            pixels = vtk_to_numpy(image.GetPointData().GetScalars()).reshape(gh, gw, -1)
            return np.ascontiguousarray(pixels[::-1, :, :3])  # VTK rows start at the bottom
        try:
            vessels = off.add_mesh(self.vessel_mesh, color="#9fb3c8", opacity=self.vessel_actor.prop.opacity,
                                   smooth_shading=True, ambient=.35, diffuse=.75/3.9, specular=.1/3.9, reset_camera=False)
            vessels.SetVisibility(self.vessel_actor.GetVisibility())
            planes = vtkPlaneCollection()
            if self.vessel_mesh.n_cells and vessels.GetVisibility():
                planes.AddItem(vtkPlane())
                planes.AddItem(vtkPlane())
            off.set_background(RELEASE["background"])
            texture = vtkTexture()
            texture.InterpolateOff()
            off.renderer.SetBackgroundTexture(texture)
            off.renderer.TexturedBackgroundOn()
            writer = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=quality, macro_block_size=1)
            looks = set()
            try:
                for k, t in enumerate(times):
                    if progress.wasCanceled():
                        break
                    # The camera uses film seconds. Only the acquisition clock scales with bubble speed.
                    where = self.data.from_seconds(start+t*playback_rate, self.ordered)
                    position = max(1, min(self.frames(), int(where)))
                    phase = 0. if self.data.interval(position, self.ordered)[1] else max(0., min(where-position, .999999))
                    view = film.shot(t, full, detail, corners)
                    apply_camera(off.camera, view)
                    if planes.GetNumberOfItems():
                        if view.slab:
                            for sign, plane in zip((1., -1.), planes):
                                normal = sign*view.axes[2]
                                plane.SetNormal(*normal)
                                plane.SetOrigin(*(view.center-view.slab*normal))
                            vessels.mapper.SetClippingPlanes(planes)
                        else:
                            vessels.mapper.RemoveAllClippingPlanes()
                    off.renderer.ResetCameraClippingRange()
                    rgb, _ = self.style_picture(off.camera, w, h, position, phase, slab=view.slab)
                    self._set_background(off.renderer, rgb, texture)
                    picture = capture()
                    looks.add(hash(picture[::8, ::8].tobytes()))
                    writer.append_data(picture)
                    progress.setValue(k+1)
            finally:
                writer.close()
            if len(looks) == 1 and progress.value() > 1:
                raise RuntimeError("Every frame of the film came out identical; the off-screen view did not update.")
        finally:
            off.close()
        self._style_key = None
        self._render()

    def _home_shot(self, mode: str, aspect: float):
        cam = self.data.data.home(mode, aspect)
        return np.asarray(cam.center, float), np.asarray(cam.axes, float), float(cam.height)

    # --- mouse focus and track inspection --------------------------------------------------------
    def set_folded(self, open_: bool):
        self.inspector.setVisible(open_)
        self.fold.setArrowType(Qt.ArrowType.DownArrow if open_ else Qt.ArrowType.RightArrow)

    def eventFilter(self, watched, event):
        if watched is not getattr(self, "plotter", None):
            return super().eventFilter(watched, event)
        kind = event.type()
        if kind == QEvent.Type.Wheel:
            self.focus_notice.hide()
            self._click_frame = None
            self._wheeling = True
            self.wheel_timer.start()
        elif kind == QEvent.Type.MouseButtonPress:
            self.focus_notice.hide()
            button = event.button()
            self._press_at = (button, event.position())
            plain_click = (button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton)
                           and event.buttons() == button and not event.modifiers())
            # Playback may advance before release. Resolve the click against the image seen at press.
            self._click_frame = self.styles.pick_frame if plain_click else None
        elif kind == QEvent.Type.MouseMove and self._click_frame is not None:
            if (event.position()-self._press_at[1]).manhattanLength() <= 4 and not event.modifiers():
                return True  # Keep a small hand movement from rotating or zooming the camera.
            self._click_frame = None  # A drag stays a drag even if the pointer returns to its start.
        elif kind == QEvent.Type.MouseButtonRelease:
            press, pick = self._press_at, self._click_frame
            self._press_at = self._click_frame = None
            self._style_key = None
            QTimer.singleShot(0, self._render)
            if (pick is not None and press[0] == event.button() and not event.buttons() and not event.modifiers()
                    and (event.position()-press[1]).manhattanLength() <= 4):
                self._click_view(press[0], press[1], pick)
        elif kind in (QEvent.Type.MouseButtonDblClick, QEvent.Type.UngrabMouse, QEvent.Type.Hide, QEvent.Type.Resize):
            self._press_at = self._click_frame = None
            if kind != QEvent.Type.UngrabMouse:
                self.focus_notice.hide()
        return super().eventFilter(watched, event)

    def _wheel_settled(self):
        self._wheeling = False
        self._style_key = None
        self._render()

    def _show_focus_notice(self, point, text: str):
        notice = self.focus_notice
        notice.setText(text)
        notice.resize(notice.sizeHint().boundedTo(self.plotter.size()))
        px, py = round(point.x()), round(point.y())
        x, y = px+14, py+16
        if x+notice.width() > self.plotter.width():
            x = px-14-notice.width()
        if y+notice.height() > self.plotter.height():
            y = py-12-notice.height()
        notice.move(max(0, x), max(0, y))
        notice.show()
        notice.raise_()
        self.focus_notice_timer.start()

    def _click_view(self, button, point, pick):
        # The renderer uses top-down device pixels. Qt gives us logical pixels on the widget.
        scale = self.plotter.devicePixelRatioF()
        x, y = (point.x()+.5)*scale, (point.y()+.5)*scale
        select_track = button == Qt.MouseButton.RightButton
        try:
            hit = pick(x, y, 12*scale, current_track=select_track)
        except Exception as error:
            if select_track:
                self.fold.setChecked(True)
                self.inspect_hint.setText(f"Could not pick a bubble: {type(error).__name__}: {error}")
                self.inspect_hint.setVisible(True)
            else:
                self._show_focus_notice(point, f"Left-click focus failed ({type(error).__name__})")
            return
        if select_track:
            self.select(hit)
            if hit is not None:
                self.fold.setChecked(True)
            return
        world = hit[0] if hit is not None else self._vessel_point(x, y)
        if world is None:
            self._show_focus_notice(point, "Left-click focus · No target here")
            return
        self._focus_point = tuple(world)
        self._show_focus_notice(point, "Left-click focus")
        self._show_selection()
        self._render()

    def _vessel_point(self, x: float, y: float):
        """Focus a visible reconstructed surface where the measured-bubble image is empty."""
        if not self.vessel_actor.GetVisibility() or not self.vessel_mesh.n_cells:
            return None
        from vtkmodules.vtkRenderingCore import vtkCellPicker
        picker = vtkCellPicker()
        picker.PickFromListOn()
        picker.AddPickList(self.vessel_actor)
        renderer = self.plotter.renderer
        ox, oy = renderer.GetOrigin()
        if picker.Pick(ox+x, oy+renderer.GetSize()[1]-y, 0., renderer):
            return np.asarray(picker.GetPickPosition())
        return None

    def select(self, track: int | None):
        self.selected = track
        self._show_selection()
        self._render()

    def _show_selection(self):
        rows, d = self.inspect_rows, self.data
        hit = []
        if self.selected is not None and self._rows is not None:
            matches = np.flatnonzero(self._rows["uid"] == self.selected)
            # The camera may have rotated the depth slice since the last playback frame.
            hit = matches[self._slab_mask(self._xyz[matches])]
        if len(hit) == 0:
            self.inspect_hint.setVisible(False)
            for value in rows.values():
                value.setText("–")
            self.marker.SetVisibility(False)
            self.clear_button.setEnabled(self.selected is not None)
            return
        i = int(hit[0])
        record, track = self._rows[i], int(self.selected)
        block, number = d.track_file(track)
        speed, hue = d.speed(track, self._source), int(record["hue"])
        xyz = self._xyz[i]
        _, local = d.locate(self.position, self.ordered)
        rows["Track"].setText(f"track {number:,} of its file")
        rows["File"].setText(d.file_label(block))
        rows["Frame"].setText(f"{local} of {d.file_frames(block)}")
        rows["Position (mm)"].setText(f"x {xyz[0]:.4f}   y {xyz[1]:.4f}   z {xyz[2]:.4f}")
        rows["Shown"].setText(f"straight-line step {self.phase*100:.0f}% of the way to frame {local+1}"
                              if self._moving[i] else "measured position")
        rows["Track speed"].setText("unknown (fewer than two samples)" if not np.isfinite(speed) else
                                    f"{speed:.2f} mm/s (median)")
        rows["Direction"].setText(DIRECTION_NAMES[min(hue, 2)])
        rows["Track length"].setText(f"{int(record['span'])} positions")
        self.inspect_hint.setVisible(False)
        self.marker.position = xyz
        self.marker.SetVisibility(True)
        self.clear_button.setEnabled(True)

    def closeEvent(self, event):
        if not self.closed:
            self.closed = True
            self.timer.stop()
            self.plotter.close()
        super().closeEvent(event)
