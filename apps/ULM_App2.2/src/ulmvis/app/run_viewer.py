"""Viewer for a launcher run, laid out like the rat-brain viewer: header, 3D view, its side panel, transport.

The viewer combines these layers:
- vessels: the run's Jerman or plug-in surface in physical XYZ coordinates;
- bubbles: the rat-brain viewer's own code (``rendering/rat_brain_viewer``, via
  ``ulmvis.measured.rat_playback``) on its playback cache: file order or frame overlay with each file's
  length and rate, straight-line steps between consecutive frames of a track, track-speed and
  flow-direction colours on the selection's own reference axis, its clock and its depth slice. The viewer
  restores the archived gold/blue branch view for the matching recording.
- styles: its Style menu, drawn by its own renderer (``ulmvis.measured.styles``) behind the vessels.
The run viewer adds the vessel layer, track inspection, named views, a scale bar, screenshots and film export
(``ulmvis.app.film_editor``).
"""
from __future__ import annotations
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame,
                               QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QScrollArea, QSizePolicy, QSlider, QStackedWidget,
                               QToolButton, QVBoxLayout, QWidget)

from .quick_guide import APP_VERSION, GuideButton, Step
from .camera_motion import CameraMotion, half_height
from .viewer_display import PreviewPacer, ViewerDisplay, preview_size
from .measurement_overlays import (ScaleBar, DistanceOverlay, on_same_plane,
                                   point_on_view_plane, view_pixel, view_plane)
from .distance_tool import DistanceTool
from .track_path import TrackPath
from .view_bookmarks import Bookmarks
from ulmvis.fittedflow.coloring import CONFIG as RELEASE
from ulmvis.measured.rat_playback import DEFAULT_RATE, DIRECTION, DIRECTION_NAMES, RATES, substeps
from ulmvis.measured.styles import COLOURS, LOOKS, RatStyles
from .palette_progress import BranchColours, TIP
from ulmvis.measured.view_presets import viewer_home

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
QComboBox#previewMode[lightweight="true"] {
    background:#163536; color:#8eead8; border-color:#408e85; font-weight:600;
}
QComboBox#previewMode[lightweight="true"]:hover { border-color:#83d6c5; }
QPushButton#play { background:#f1cd83; color:#211b14; border:0; font-weight:600; }
QPushButton#play:hover { background:#ffe0a2; }
QPushButton:focus, QComboBox:focus { border:1px solid #c5a76d; }
QToolButton#fold { background:transparent; border:none; color:#bbafc9; font-size:13px; font-weight:600; padding:2px 0; }
QSlider::groove:horizontal { height:5px; border-radius:2px; background:#393344; }
QSlider::sub-page:horizontal { background:#b89153; border-radius:2px; }
QSlider::handle:horizontal { background:#ffdf9e; width:13px; margin:-5px 0; border-radius:6px; }
QCheckBox::indicator { width:15px; height:15px; border-radius:4px; border:1px solid #443e51; background:#242130; }
QCheckBox::indicator:checked { background:#b89153; border-color:#b89153; }
QToolButton#edge { background:#1b1927; border:1px solid #373244; border-radius:6px; color:#bbafc9; }
QToolButton#edge:hover { background:#343042; border-color:#686077; }
QFrame#legendOverlay { background:#1b1927; border:1px solid #373244; border-radius:8px; }
QFrame#legendOverlay QLabel, QFrame#legendOverlay QWidget#clear { background:transparent; }
QToolTip, QLabel#focusNotice { background:#302b3e; color:#f8f1fb; padding:4px; border:1px solid #655971; }
"""
INSPECT_KEYS = ("Track", "File", "Frame", "Position (mm)", "Shown", "Track speed", "Direction", "Track length")


def label(text: str = "", kind: str | None = None) -> QLabel:  # its viewer.label
    item = QLabel(text)
    if kind:
        item.setObjectName(kind)
    return item


class LegendOverlay(QFrame):
    """Keep the colour key on the image while the side panel is hidden."""

    MARGIN = 14

    def __init__(self, canvas: QWidget):
        super().__init__(canvas)
        self.setObjectName("legendOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(11, 8, 11, 9)
        self.setFixedWidth(172)
        self.hide()
        canvas.installEventFilter(self)

    def place(self):
        self.adjustSize()
        canvas = self.parentWidget()
        self.move(max(0, canvas.width()-self.width()-self.MARGIN),
                  max(0, canvas.height()-self.height()-self.MARGIN))

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize and not self.isHidden():
            self.place()
        return False

    def event(self, event):
        done = super().event(event)
        # The key changes height between speed, direction and branch colours.
        if event.type() == QEvent.Type.LayoutRequest and not self.isHidden():
            self.place()
        return done


def playback_speed_box(initial_rate: float) -> QComboBox:
    box = QComboBox()
    for rate in RATES:
        box.addItem(f"{rate:.3f}×" if rate == .025 else f"{rate:.2f}×", rate)
    box.setCurrentIndex(box.findData(initial_rate))
    return box


def apply_camera(camera, shot, *, perspective=False, parallel_distance=None) -> None:
    """Preserve the target, orientation and image scale at the target plane."""
    center, axes = np.asarray(shot.center, float), np.asarray(shot.axes, float)
    height = float(shot.height)
    camera.parallel_projection = not perspective
    if perspective:
        from spectral_flow import FOV_DEGREES, HALF_TAN
        camera.SetUseHorizontalViewAngle(False)
        camera.SetViewAngle(FOV_DEGREES)
        distance = height / (2. * HALF_TAN)
    else:
        distance = parallel_distance or max(4 * height, 1.)
    camera.focal_point = center
    camera.position = center + axes[2] * distance
    camera.up = axes[1]
    camera.parallel_scale = height / 2


def apply_view_camera(viewer, shot, look, *, parallel_distance=None):
    """Use one projection policy for the ruler, presets, history and bookmarks."""
    flow = look == "spectral"
    measuring = getattr(getattr(viewer, "measure", None), "active", False)
    if flow and measuring:
        # A close perspective eye can be inside the data. Move the parallel
        # eye beyond the whole volume without changing the target or mm/px.
        corners = viewer.data.data.corners
        parallel_distance = max(1., 1.1 * float(np.linalg.norm(corners - shot.center, axis=1).max()))
    apply_camera(viewer.plotter.camera, shot, perspective=flow and not measuring,
                 parallel_distance=parallel_distance)
    viewer.plotter.renderer.ResetCameraClippingRange()


def optional_surface(parent, path):
    """Keep intact playback available even when an optional surface no longer loads."""
    import pyvista as pv
    from .validation import explain

    while path is not None:
        try:
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"{path.name} is missing or empty.")
            mesh = pv.read(path)
            if (not isinstance(mesh, pv.PolyData) or not mesh.n_cells or not mesh.n_points
                    or not mesh.is_all_triangles or not np.isfinite(mesh.points).all()):
                raise ValueError(f"{path.name} has no valid triangular surface.")
            indices = mesh.GetPolys().GetConnectivityArray()
            low, high = indices.GetRange()
            if low < 0 or high >= mesh.n_points:
                raise ValueError(f"{path.name} references missing points.")
            return mesh, path
        except Exception as error:
            buttons = QMessageBox.StandardButton
            answer = QMessageBox.warning(
                parent, "Vessel surface unavailable",
                explain(error) + "\n\nRestore the surface and choose Retry, or choose Ignore to open "
                "the measured bubbles alone. No run files will be changed.",
                buttons.Retry | buttons.Ignore, buttons.Ignore)
            if answer != buttons.Retry:
                break
    return pv.PolyData(), None


class RunViewer(QMainWindow):
    def __init__(self, *, measured: Path, vessel_mesh: Path | None, session: Path, run_name: str = "",
                 vessel_note: str = "", bookmark_file: Path | None = None, prepared=None):
        super().__init__()
        import pyvista as pv
        from pyvista.plotting.themes import Theme
        from pyvistaqt import QtInteractor
        from vtkmodules.vtkFiltersSources import vtkRegularPolygonSource
        from ulmvis.measured.rat_playback import RatPlayback
        from ulmvis.rendering.fittedflow_look import add_release_lights
        self.closed = False
        self._panel_for_measure = False
        self._film_open = False
        self.measured_path=Path(measured)
        self.session = Path(session)
        self.session.mkdir(parents=True, exist_ok=True)
        shared = self.session.parent if self.session.name.startswith("viewer_") else self.session
        self.bookmark_file = Path(bookmark_file) if bookmark_file is not None else shared / "view_bookmarks.json"
        self.vessel_note, self.run_name = vessel_note, run_name
        try:
            self.data = RatPlayback(measured) if prepared is None else prepared[0]
        except ImportError as error:
            raise RuntimeError(f"The rat-brain viewer's code needs numba and opencv-python-headless ({error.name} is "
                               "missing): pip install -e \".[viewer]\"") from error
        # Keep an empty actor for opacity, raw mode and film controls. The
        # expensive mesh and its smooth normals are needed only when shown.
        self.vessel_mesh_path = Path(vessel_mesh) if vessel_mesh is not None else None
        self._surface_loaded = self.vessel_mesh_path is None
        self._vessel_mesh = pv.PolyData()
        meta = self.data.data.meta
        inputs = meta.get("inputs", [])
        self.track_clock = any(row.get("kind") == "tracks" for row in inputs)
        self.default_slab_depth = float(meta["reference"]["half_depth"])
        self.slab_depth = self.default_slab_depth
        self.ordered = False  # Frame overlay
        self.position, self.phase = 1, 0.
        self.last_block = 0
        self.rate = DEFAULT_RATE
        self.steps = 2
        self.playing = False
        self.color_mode = "direction"
        self._standard_colour = "direction"
        self._spectral_colour = "speed"
        self.mode = "side"
        self.depth_slice = False
        self._focus_point: tuple[float, float, float] | None = None
        self._at_preset = False
        self._full_heights = {}
        self._warmup = None
        self._awaiting_field = False
        self._parallel_focus = None
        self._parallel_distance = None
        self.selected: int | None = None
        self._rows, self._source = None, None
        self._xyz = np.zeros((0, 3))
        self._moving = np.zeros(0, bool)
        self.look = LOOKS[0][1]
        self.light = "left"
        self.performance = False
        self.preview_pacer = PreviewPacer()
        self._resident_look = None
        self.styles = RatStyles(self.data)
        if prepared is not None:
            self.styles.renderer.support = prepared[1]
        self._style_key = None
        self._texture = None
        self.display = ViewerDisplay()
        self.motion = CameraMotion()
        self._motion_hz = 60.
        self.setWindowTitle(f"ULMvis {APP_VERSION} | {run_name or 'run'} | "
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
        self.vessel_actor = pv.Actor()
        self.vessel_actor.prop.opacity = .25
        self.vessel_actor.SetVisibility(False)
        # Leave the coloured bubble and even very short paths visible inside the ring.
        self.marker_ring = vtkRegularPolygonSource()
        self.marker_ring.SetNumberOfSides(64)
        self.marker_ring.SetRadius(1.)
        self.marker_ring.GeneratePolygonOff()
        self.marker = self.plotter.add_mesh(
            self.marker_ring, color="white", line_width=2., lighting=False,
            name="selected_bubble", pickable=False, reset_camera=False,
        )
        self.marker.SetVisibility(False)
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

        self.track_path = TrackPath(self.plotter.renderer)
        self.ruler = ScaleBar(self.plotter.renderer)
        self.distance_overlay = DistanceOverlay(self.plotter.renderer)
        self._plane_at_pick = None
        self.measure = DistanceTool(3, has_surface=self.vessel_mesh_path is not None)
        self.measure.set_flow_mode(self.look == "spectral")
        self.measure.button.toggled.connect(self._toggle_measure)
        self.measure.changed.connect(self._render)
        self._surface_picker = None
        self._build(inputs)
        self.setStyleSheet(STYLE)
        # Keep the viewport width stable when a sidebar section opens.
        self.ensurePolished()
        needed = max(270,self.side_scroll.widget().minimumSizeHint().width())
        self.side_panel.setFixedWidth(needed+self.side_scroll.verticalScrollBar().sizeHint().width()+6)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(6)  # as its viewer; frames are due by time, not by tick
        self.timer.timeout.connect(self.tick)
        from .research import Research
        self.research=Research(self,True)
        self.plotter.installEventFilter(self)
        self.first_frame_drawn = False
        self.plotter.ren_win.AddObserver("StartEvent", self._before_render)
        self.plotter.ren_win.AddObserver("EndEvent", self._preview_finished)
        QTimer.singleShot(0, self, lambda: self.home(self.mode))
        self.set_playing(True)  # Includes the initial control update and draw.
        self.timer.start()
        QTimer.singleShot(120, self, self._prepare_styles)

    def _prepare_styles(self):
        if self.closed or not self.isVisible() or self._film_open:
            return
        from .style_warmup import StyleWarmup
        w, h = self.plotter.renderer.GetSize()
        if min(w, h) < 2:
            return
        try:
            self._warmup = StyleWarmup(self.styles.renderer, self.mode, w / h)
        except (MemoryError, OSError, RuntimeError):
            return  # Normal on-demand creation remains available.
        self._collect_styles()

    def _collect_styles(self):
        tasks = self._warmup
        if self.closed or tasks is None:
            return
        if tasks.collect(self.styles.renderer, self._full_heights):
            tasks.close()
            self._warmup = None
        else:
            QTimer.singleShot(25, self, self._collect_styles)
        if self._awaiting_field and "field" not in tasks.jobs:
            self._awaiting_field = False
            # Never replay a stale selection after the user chose a different style.
            if self.look == "macro" and not self._film_open:
                self._style_key = None
                self._render()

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
        self.tools=QPushButton("Tools")
        header.addWidget(self.tools)
        header.addStretch()
        header.addWidget(self.measure.button)
        self.map_button = QPushButton("Direction map…")
        self.map_button.setToolTip("Count tracks across all frames. Use Ctrl+2 for linked sections of the current frame.")
        self.map_button.clicked.connect(self.direction_map)
        header.addWidget(self.map_button)
        self.image_button = QPushButton("Save image…")
        header.addWidget(self.image_button)
        self.film_button = QPushButton("Export film…")
        self.film_button.setToolTip("Preview a fixed view, orbit, move between views or automatic tour. "
                                    "Choose the starting frame, playback speed and MP4 settings.")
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
        self.preview_mode = QComboBox()
        self.preview_mode.setObjectName("previewMode")
        self.preview_mode.setAccessibleName("Live preview quality")
        self.preview_mode.addItem("Standard", False)
        self.preview_mode.addItem("Lite", True)
        self.preview_mode.setItemData(0, "Native resolution and full trails", Qt.ItemDataRole.ToolTipRole)
        self.preview_mode.setItemData(1, "Lower rendering load, adaptive refresh, up to 1080p and 8 previous frames", Qt.ItemDataRole.ToolTipRole)
        self.preview_mode.currentIndexChanged.connect(self.change_preview_mode)
        header.addWidget(self.preview_mode)
        self.device = label("", "sub")
        self.device.hide()
        self.fullscreen_button = QPushButton("Full screen")
        self.fullscreen_button.setToolTip("F11")
        self.fullscreen_button.clicked.connect(self.toggle_fullscreen)
        header.addWidget(self.fullscreen_button)

        body = QHBoxLayout()
        body.setSpacing(13)
        root.addLayout(body, 1)
        body.addWidget(self.plotter, 1)
        self.panel_toggle = QToolButton()
        self.panel_toggle.setObjectName("edge")
        self.panel_toggle.setFixedSize(18, 64)
        self.panel_toggle.clicked.connect(lambda: self.show_panel(self.side_panel.isHidden()))
        body.setSpacing(5)
        body.addWidget(self.panel_toggle, 0, Qt.AlignmentFlag.AlignVCenter)
        self.legend_overlay = LegendOverlay(self.plotter)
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
        self.side_panel,self.side_scroll = panel,scroll
        content = QWidget()
        content.setObjectName("clear")
        scroll.setWidget(content)
        side = QVBoxLayout(content)
        side.setContentsMargins(16, 17, 16, 16)
        side.setSpacing(9)
        side.addWidget(self.measure)
        # Tools > View lists these. An optional group lets a restored camera clear every tick.
        self.views = {}
        group = QActionGroup(self)
        group.setExclusionPolicy(QActionGroup.ExclusionPolicy.ExclusiveOptional)
        for mode, name in MODES.items():
            view = QAction(name, self)
            view.setCheckable(True)
            view.setChecked(mode == self.mode)
            view.triggered.connect(lambda _=False, k=mode: self.home(k))
            group.addAction(view)
            self.views[mode] = view
        row = QHBoxLayout()
        row.addWidget(label("Style", "section"))
        self.style_box = QComboBox()
        for name, look in LOOKS:
            self.style_box.addItem(name, look)
        self.style_box.setCurrentIndex(self.style_box.findData(self.look))
        self.style_box.setToolTip("Side lighting: bubbles lit from one side, for a 3D look.\n"
                                 "Clear: plain and bright. Vessels: brings out the vessel structure.\n"
                                 "Cinematic: for films and figures. Left-click a vessel to focus and press Esc to show all depths.\n"
                                 "Flow: perspective except while measuring. Left-click focus is off.")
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
        self._set_slice_depth(self.default_slab_depth)
        self.slab.clicked.connect(self.set_depth_slice)
        side.addWidget(self.slab)
        self.scale_box = QCheckBox("Scale bar")
        self.scale_box.setChecked(True)
        self.scale_box.setToolTip("Show physical length in the view and screenshots. In Flow it applies at the target plane outside measurement mode. Film export has its own switch.")
        self.scale_box.toggled.connect(self._render)
        side.addWidget(self.scale_box)

        side.addSpacing(6)
        self.vessel_box = QCheckBox("Reconstructed vessels")
        self.vessel_box.setChecked(bool(self.vessel_actor.GetVisibility()))
        self.vessel_box.setToolTip(self.vessel_note + " · Loads on first use")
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
        self.opacity_widgets = (opacity_label, self.vessel_opacity, self.vessel_label)
        self.vessel_box.setVisible(self.vessel_mesh_path is not None)
        self._show_opacity(self.vessel_box.isChecked())

        side.addSpacing(6)
        self.fold = QToolButton()
        self.fold.setObjectName("fold")
        self.fold.setCheckable(True)
        self.fold.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.fold.setArrowType(Qt.ArrowType.RightArrow)
        self.fold.setText("Track bubble")
        self.fold.setToolTip("Right-click a bubble outside measurement mode to trace its full path in white.")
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
            value.setWordWrap(True)
            value.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            details.addWidget(value)
            self.inspect_rows[key] = value
        self.clear_button = QPushButton("Clear selection")
        self.clear_button.setToolTip("Remove the white path and the current bubble marker.")
        self.clear_button.clicked.connect(lambda: self.select(None))
        details.addWidget(self.clear_button)
        inspect=QPushButton("Track inspector…")
        inspect.clicked.connect(lambda:self.research.inspect())
        details.addWidget(inspect)
        self.inspector.setVisible(False)
        side.addWidget(self.inspector)
        self.bookmarks = Bookmarks(self, side, self.bookmark_file)

        side.addStretch()
        side.addWidget(label("Bubbles in view", "section"))
        self.heads = label("…", "readout")
        side.addWidget(self.heads)
        self.file_picker = QComboBox()
        for block, name in enumerate(self.data.names, 1):
            self.file_picker.addItem(f"{block:03d} / {len(self.data.names)}")
            self.file_picker.setItemData(block-1, name, Qt.ItemDataRole.ToolTipRole)
        row = QHBoxLayout()
        self.file_label=label("File","section")
        row.addWidget(self.file_label)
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
                            ("F8", self.toggle_preview_mode), ("F9", lambda: self.show_panel(self.side_panel.isHidden())), ("F11", self.toggle_fullscreen), ("R", lambda: self.home(self.mode)),
                            ("Escape", self._escape)):
            QShortcut(QKeySequence(key), self, activated=action)
        self.show_panel(True)
        self._update_slider()
        self._show_heading()
        self._show_device()
        surface_steps = ()
        if self.vessel_mesh_path is not None:
            surface_steps = (
                Step(self.vessel_box, "Show the vessel surface",
                     "Tick <b>Reconstructed vessels</b>. It starts hidden."),
            )
        self.guide_button.intro = (
            Step(self.plotter, "Explore the volume",
                 "Drag to rotate, scroll to zoom and middle-drag to pan. "
                 "<b>Right-click</b> a bubble to inspect its track.", canvas=True),
            Step(self.play_button, "Find a frame",
                 "Press <b>Space</b> to pause or play. Drag the timeline to move through the recording.",
                 placement="above"),
            Step(self.tools, "Change the view",
                 "Open <b>Tools → View</b> for side, front or close-up.", placement="below"),
            Step(self.panel_toggle, "Make more room",
                 "Click the arrow or press <b>F9</b> to hide the side panel.", placement="left"),
            Step(self.image_button, "Keep a view",
                 "Press <b>Ctrl+E</b> and Enter for a PNG. Use <b>Ctrl+S</b> for a project. "
                 "Press <b>F1</b> for the full guide.", placement="below"),
        )
        self.guide_button.steps = (
            Step(self.tools, "Views and tools",
                 "<b>View</b> has side, front and close-up. The rest of the menu has track analysis, "
                 "linked windows and projects.", placement="below"),
            Step(self.plotter, "Move around",
                 "<b>Left-drag</b> to rotate, <b>middle-drag</b> to pan, scroll to zoom. "
                 "Click <b>X, Y or Z</b> for a straight-on view. <b>R</b> resets.", canvas=True),
            Step(self.play_button, "Play or pause",
                 "Press <b>Space</b>, or drag the slider. Arrow keys step one frame.",
                 placement="above"),
            Step(self.timeline, "Several files",
                 "<b>Frame overlay</b> plays all files together. <b>File order</b> plays them one by one.",
                 placement="below"),
            Step(self.preview_mode, "If playback is slow",
                 "Choose <b>Lite</b>. Saved images and films keep full quality.", placement="below"),
            Step(self.style_box, "Style",
                 "Changes how the bubbles look. The data stays the same."),
            Step(self.colour_picker, "Colour",
                 "<b>Track speed</b> shows how fast. <b>Flow direction</b> shows which way: "
                 "<span style='color:#ffd34f'>gold</span> along the reference axis, "
                 "<span style='color:#52d8ff'>blue</span> against it, lilac uncertain."),
            Step(self.slab, "See one depth",
                 "<b>Left-click</b> a vessel, then turn on <b>Depth slice</b> to hide other depths. "
                 "<b>Esc</b> shows everything again."),
            *surface_steps,
            Step(self.fold, "Follow one bubble",
                 "<b>Right-click</b> a bubble to see its full path."),
            Step(self.scale_box, "Scale bar",
                 "Follows zoom. In <b>Flow</b>, the scale applies at the target plane until you start measuring."),
            Step(self.measure.button, "Measure",
                 "Click any two points for a <b>2D projected distance</b>. Depth is excluded. "
                 "<b>Flow</b> switches to orthographic view. Press <b>Esc</b> to return.", placement="below"),
        )

    def _colour_controls(self, side):  # its viewer.add_colour_controls
        row = QHBoxLayout()
        row.addWidget(label("Colour", "section"))
        self.colour_picker = QComboBox()
        for name, value in COLOURS:
            self.colour_picker.addItem(name, value)
        row.addWidget(self.colour_picker, 1)
        side.addLayout(row)
        self.branch_box = BranchColours(self.colour_picker, self.color_mode)
        from .directions import DirectionBox
        self.axis_box=DirectionBox("XYZ",self.data.data.meta["reference"]["direction"])
        self.axis_box.changed.connect(self.change_axis)
        side.addWidget(self.axis_box)
        side.addWidget(self.branch_box)
        self.legend = QStackedWidget()
        self.legend.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.legend.setObjectName("clear")
        self.legend_home = QVBoxLayout()
        self.legend_home.addWidget(self.legend)
        side.addLayout(self.legend_home)
        direction, speed, branch = QWidget(), QWidget(), QWidget()
        self._legends = {"direction": direction, "speed": speed, "branch": branch}
        for page in self._legends.values():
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
        self.speed_bar = bar
        self._set_speed_palette()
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
        self.branch_method = label("Branch consensus", "help")
        branch.layout().addWidget(self.branch_method)
        for rgb, text in (("#ffd34f", "Gold group"), ("#50ccff", "Blue group")):
            item = label("●   " + text)
            item.setStyleSheet(f"color:{rgb};")
            branch.layout().addWidget(item)
        branch.setToolTip(TIP)
        self.legend.setCurrentWidget(self._legends[self.color_mode])
        self.colour_picker.currentIndexChanged.connect(self.change_colour)
        self.branch_box.toggled.connect(self.change_colour)

    def show_panel(self, visible: bool):
        """Fold the side panel away. The colour key moves onto the image so colours stay readable."""
        overlay = self.legend_overlay
        if visible:
            overlay.hide()
            self.legend_home.addWidget(self.legend)
        else:
            overlay.layout().addWidget(self.legend)
        self.side_panel.setVisible(visible)
        self.legend.show()
        if not visible:
            overlay.show()
            overlay.raise_()
            overlay.place()
        self.panel_toggle.setArrowType(Qt.ArrowType.RightArrow if visible else Qt.ArrowType.LeftArrow)
        self.panel_toggle.setToolTip(("Hide" if visible else "Show")+" the side panel (F9)")

    def _show_heading(self):
        name = self.branch_box.text() if self.color_mode == "branch" else self.colour_picker.currentText()
        self.heading.setText("Microbubble tracks · "+name)

    def _show_device(self):
        self.device.setText(self.styles.device_label)
        self.device.setToolTip("")
        self.tools.setToolTip("Research tools  ·  "+self.styles.device_label)
        if self.preview_mode.property("device") != self.styles.device_label:
            self.preview_mode.setProperty("device", self.styles.device_label)
            self.preview_mode.setToolTip(
                f"{self.styles.device_label}  ·  F8 switches preview quality\n"
                "Standard uses full resolution and trails.\n"
                "Lite reduces rendering load with adaptive refresh, up to 1080p and 8 earlier frames.\n"
                "All current bubbles stay available. Figures and films use full quality."
            )

    def toggle_preview_mode(self):
        self.preview_mode.setCurrentIndex(0 if self.performance else 1)

    def change_preview_mode(self, index):
        """Change only this window's display budget at the current playback instant."""
        self.performance = bool(self.preview_mode.itemData(index))
        self.preview_mode.setProperty("lightweight", self.performance)
        self.preview_mode.style().unpolish(self.preview_mode)
        self.preview_mode.style().polish(self.preview_mode)
        self._press_at = self._click_frame = self.styles.pick_frame = None
        self._style_key = self._resident_look = None
        self._render()
        self.anchor()

    # --- clock (its viewer.anchor / sample_interval / tick) -------------------------------
    def frames(self) -> int:
        return self.data.frames(self.ordered)

    def anchor(self):
        self.frame_anchor = self.data.clock(self.position, self.phase, self.ordered)
        if self.performance:
            self.preview_pacer = PreviewPacer()
            self._update_refresh_rate()
        self._set_tick_period()
        self.time_anchor = perf_counter()
        self.next_due = self.time_anchor+self.sample_interval()

    def _update_refresh_rate(self):
        screen = self.plotter.screen()
        self._motion_hz = screen.refreshRate() if screen is not None else 60.

    def _set_tick_period(self):
        interval = 2 if self.motion.active or (self.performance and self.playing) else 6
        if self.timer.interval() != interval:
            self.timer.setInterval(interval)

    def _preview_finished(self, *_):
        if not self.first_frame_drawn and getattr(self, "_ready", False):
            self.first_frame_drawn = True
        if self.performance and self.preview_pacer.started is not None:
            self.next_due = self.preview_pacer.finish(perf_counter(), self.next_due)

    def sample_interval(self) -> float:
        if self.performance:
            return self.preview_pacer.interval(self._motion_hz)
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
        if self.closed:
            return
        now = perf_counter()
        # Coalesce playback and mouse events. Retain the full accumulated
        # camera displacement, even when both arrive during the same interval.
        if self.performance:
            if now < self.next_due or self.preview_pacer.pending(now):
                return
            if not self.motion.active and not self.playing:
                return
            self._update_refresh_rate()
        moved = False
        if self.motion.active:
            if not self.performance and now < self.motion.due:
                return
            moved = self.motion.advance(self.plotter.camera, now, self._motion_hz, paced=self.performance)
            if moved:
                self.plotter.renderer.ResetCameraClippingRange()
            if not self.motion.active:
                self._set_tick_period()
        # Playback and mouse motion share a single draw when both are due.
        limit = self.frames()
        if not self.playing or not limit or (not moved and now < self.next_due):
            if moved:
                if self.performance:
                    self.next_due = self.preview_pacer.begin(now, self.next_due, self._motion_hz)
                if self.selected is not None:
                    self._show_selection()
                self._render(scheduled=True)
            return
        if self.ordered and self.position >= limit:
            self.set_playing(False)
            return
        if self.rate <= .10 and not moved and not self.performance:
            step = math.floor(self.phase*self.steps+1.e-8)+1
            if step >= self.steps or self.data.interval(self.position, self.ordered)[1]:
                self.position = self.position % limit+1
                self.phase = 0.
            else:
                self.phase = step/self.steps
        else:
            # Keep the selected playback rate even when the monitor refreshes
            # more slowly than the subframe clock. Never interpolate across files.
            target = self.frame_anchor+(now-self.time_anchor)*self.rate
            where = self.data.from_seconds(target, self.ordered)
            self.position = int(where)
            self.phase = 0. if self.data.interval(self.position, self.ordered)[1] else where-self.position
        if self.performance:
            self.next_due = self.preview_pacer.begin(now, self.next_due, self._motion_hz)
        elif moved:
            self.next_due = now+self.sample_interval()
        else:
            self.next_due = max(now, self.next_due+self.sample_interval())
        self.show_now(scheduled=True)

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
        self.file_picker.setVisible(self.ordered)
        self.file_label.setText("File" if self.ordered else f"Overlay  ·  {len(self.data.names)} files")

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

    def show_now(self, *, scheduled=False):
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
        if not self.playing:self.research.status()
        self._render(scheduled=scheduled)

    def _set_perspective_clip(self, camera):
        from spectral_flow import clip_range
        limits = clip_range(self.data.data, np.asarray(camera.focal_point),
                            -np.asarray(camera.direction), camera.GetDistance())
        if camera.GetClippingRange() != limits:
            camera.SetClippingRange(*limits)

    def _render(self, *, scheduled=False):
        camera = self.plotter.camera
        if getattr(getattr(self,"research",None),"raw",False):
            self.marker.SetVisibility(False)
            self.vessel_actor.SetVisibility(False)
        if self.marker.GetVisibility():
            size = half_height(camera)
            if not camera.GetParallelProjection():
                depth = float((np.asarray(self.marker.position) - camera.position) @ camera.direction)
                size *= max(0., depth) / camera.GetDistance()
            self.marker.scale = [.025 * size] * 3
        if scheduled and self.performance:
            # Qt's paintGL performs a VTK render. Request a single paint for a
            # timer tick instead of rendering and then painting the same view.
            # Explicit measurements, exports and mode switches stay synchronous.
            QWidget.update(self.plotter)
        else:
            self.plotter.render()

    # --- views (its Dataset.home) ------------------------------------------------------------
    def _view_shot(self, mode, aspect, *, turn=False, look=None):
        shot = viewer_home(self.data.data, mode, aspect)
        if (look or self.look) != "spectral" or mode == "detail":
            return shot
        from spectral_flow import fit_height
        from ulmvis.measured.film import Shot
        key = mode, aspect, turn
        if key not in self._full_heights:
            height = fit_height(self.data.data.rows["p"], shot.center, shot.axes, aspect, turn)
            self._full_heights[key] = max(shot.height, height + .003 * shot.height)
        return Shot(shot.center, shot.axes, self._full_heights[key])

    def remember_view(self,continuous=False):
        if hasattr(self,"research") and getattr(self,"_ready",False):
            self.research.mark(continuous)

    def home(self, mode: str):
        RunViewer.remember_view(self)
        self._ready=True
        self._stop_motion()
        self._focus_point = self._parallel_focus = None
        self._parallel_distance = None
        self.focus_notice.hide()
        self.mode = mode
        w, h = self.plotter.renderer.GetSize()
        if w < 1 or h < 1:
            w, h = self.plotter.width(), self.plotter.height()
        self._at_preset = True
        cam = self._view_shot(mode, max(1, w)/max(1, h))
        self._set_slice_depth(cam.slab or self.default_slab_depth)
        apply_view_camera(self, cam, self.look)
        for key, button in self.views.items():
            button.setChecked(key == mode)
        self.slab.setChecked(bool(cam.slab))  # its close-up opens with the depth slice
        self.depth_slice = bool(cam.slab)
        self._style_key = None
        self.show_now()

    def restore_camera(self, view):
        """Frame the saved target using the active style's projection."""
        RunViewer.remember_view(self)
        shot = self.styles.camera(view["position"], view["target"], view["up"],
                                  view["height_mm"], 0.)
        spectral = self.look == "spectral"
        distance = math.dist(view["position"], view["target"])
        # A close perspective eye can sit inside the volume. Moving the parallel
        # eye back keeps the vessel mesh in front of it at the same image scale.
        bounds = self.data.data.meta.get("world_bounds")
        if bounds is not None:
            extent = np.max(np.abs(np.asarray(bounds) - shot.center), axis=0)
            distance = max(distance, 1.05 * float(np.linalg.norm(extent)))

        self._stop_motion()
        self._press_at = self._click_frame = None
        self.focus_notice.hide()
        self._at_preset = False
        for button in self.views.values():
            button.setChecked(False)
        self._parallel_distance = distance
        self._parallel_focus = tuple(view["focus"]) if view["focus"] is not None else None
        self._focus_point = None if spectral else self._parallel_focus
        apply_view_camera(self, shot, self.look, parallel_distance=distance)
        self._style_key = None
        self._show_selection()
        self._render()

    def _set_slice_depth(self, depth: float):
        self.slab_depth = float(depth)
        hint = ("The slice stays centred on the rotation point." if self.look == "spectral"
                else "Left-click to set the focus depth.")
        self.slab.setToolTip(f"{hint} Show bubbles within {self.slab_depth:.3g} mm on either side. "
                             "The vessels are not cut.")

    def set_depth_slice(self, on: bool):
        RunViewer.remember_view(self)
        self.depth_slice = bool(on)
        self._style_key = None
        self.show_now()

    # --- styles (its renderer) -----------------------------------------------------------------
    def _set_speed_palette(self):
        # Both palettes use the same 0 to 40 mm/s scale. Use the renderer's
        # actual stops so the legend stays accurate when the style changes.
        if self.look == "spectral":
            from spectral_flow import COLOURS, STOPS
        else:
            from speed_colour import COLOURS, STOPS
        stops = ", ".join(f"stop:{v/STOPS[-1]:g} rgb({r},{g},{b})"
                          for v, (r, g, b) in zip(STOPS, COLOURS))
        self.speed_bar.setStyleSheet("background:qlineargradient(x1:0,y1:0,x2:1,y2:0," + stops + ");border-radius:3px;")

    def set_style(self, index: int):
        look = self.style_box.itemData(index)
        if (look == "spectral") != (self.look == "spectral"):
            self._stop_motion()
            self.focus_notice.hide()
            # Cancel an in-flight gesture. A completed click belongs to the
            # same orthographic plane across all five styles while measuring.
            self._press_at = self._click_frame = None
            if look == "spectral":
                self._parallel_focus = self._focus_point
                self._focus_point = None
            else:
                self._focus_point = self._parallel_focus
            camera = self.plotter.camera
            if look == "spectral":
                self._parallel_distance = camera.GetDistance()
            # While measuring, both styles already use exactly the same projection.
            # Reconstructing its axes can change the rounding of shutter samples.
            if not (self.measure.active and camera.GetParallelProjection()):
                if self._at_preset and self.mode != "detail" and not self.measure.active:
                    w, h = self.plotter.renderer.GetSize()
                    shot = self._view_shot(self.mode, max(1, w)/max(1, h), look=look)
                else:
                    shot = self.styles.camera(camera.position, camera.focal_point, camera.up,
                                              2*half_height(camera), 0.)
                apply_view_camera(self, shot, look, parallel_distance=self._parallel_distance)
        self.look = look
        self.preview_pacer = PreviewPacer()
        self.measure.set_flow_mode(look == "spectral")
        self._set_slice_depth(self.slab_depth)
        self.lamp.setVisible(self.look == "studio")
        self._set_speed_palette()
        colour = self._spectral_colour if self.look == "spectral" else self._standard_colour
        if self.color_mode == "branch":
            colour = "direction"
        target = self.colour_picker.findData(colour)
        if target == self.colour_picker.currentIndex():
            self.change_colour()
        else:
            self.colour_picker.setCurrentIndex(target)

    def change_light(self):
        self.light = "right" if self.light == "left" else "left"
        self.lamp.setText("Key light · upper right" if self.light == "right" else "Key light · upper left")
        self._style_key = None
        self._render()

    def style_picture(self, camera, w: int, h: int, position: int, phase: float, navigating: bool = False,
                      slab: float | None = None, *, remember_frame: bool = False, live=False):
        cam = self.styles.camera(camera.position, camera.focal_point, camera.up, 2*half_height(camera),
                                 (self.slab_depth if self.depth_slice else 0.) if slab is None else slab)
        if self.look == "spectral":
            cam.flow_orthographic = bool(camera.GetParallelProjection())
        if slab is None and self.look != "spectral":
            cam.center = self._focus_center(camera)
            if self.look == "macro":
                cam.focus_point = self._focus_point
                cam.macro_depth = float(self._focus_point is not None)
        viewport = None
        if self.performance and (remember_frame or live):
            cam.performance = True
            viewport = w, h
            w, h = preview_size(w, h)
        return self.styles.draw(cam, position, phase, self.ordered, w, h, self.look, self.light,
                                viewport=viewport,
                                navigating=False, colour=self.color_mode, remember_frame=remember_frame,
                                direct=remember_frame and self.display.error is None)

    def _update_distance(self, camera, width, height):
        # Navigation only changes the display projection. Keep the measured length
        # and distinguish it from the foreshortened line in a different view.
        caption = self.measure.overlay_label
        if (self.measure.projected and len(self.measure.points) == 2
                and not on_same_plane(self._plane_at_pick, view_plane(camera))):
            caption = f"2D (original view)   {self.measure.label}"
        self.distance_overlay.update(camera, width, height, () if getattr(getattr(self,"research",None),"raw",False) else self.measure.points, caption,[])

    def _before_render(self, *_):
        if self.closed or self._film_open:
            return
        renderer = self.plotter.renderer
        w, h = renderer.GetSize()
        camera = self.plotter.camera
        if w < 2 or h < 2:
            return
        if not camera.GetParallelProjection():
            if self.look != "spectral":
                return
            self._set_perspective_clip(camera)
        if self.selected is not None:
            if self.marker.GetVisibility():
                self.marker_ring.SetNormal(camera.GetDirectionOfProjection())
            self.track_path.update(
                camera, h, raw=self.research.raw, block=self.last_block if self.ordered else None,
                centre=self._focus_center(camera) if self.depth_slice else None, half_depth=self.slab_depth,
            )
        self.ruler.update(camera,w,h,self.scale_box.isChecked())
        self._update_distance(camera, w, h)
        self.research.compass.refresh()
        self.research.records.update(camera,w,h)
        key = (tuple(camera.position), tuple(camera.focal_point), tuple(camera.up), camera.parallel_scale, w, h,
               self.position, self.phase, self.ordered, self.look, self.color_mode, self.light, self.depth_slice,
               self._focus_point, self.performance, camera.GetParallelProjection())
        if key == self._style_key:
            return
        # Keep the previous image while the first lighting field is computed.
        # Never block Qt on a future or compute the field twice for an early click.
        if (self.look == "macro" and self._warmup and "field" in self._warmup.jobs
                and self.styles.renderer.macro_field is None and not self.research.raw
                and not self.research.replaying):
            self._awaiting_field = True
            self._style_key = self.styles.pick_frame = None
            self.heads.setText("Preparing…")
            return
        self._awaiting_field = False
        self._style_key = key
        try:
            # Preserve a pending click only if playback would replace its image.
            # A drag that has already crossed the threshold needs no pixel readback.
            self._freeze_click()
            if self.display.device is not None:
                renderer.GetRenderWindow().MakeCurrent()
            if self._resident_look != self.look and not self.research.raw:
                from style_session import under_pressure
                if self.performance or under_pressure(self.styles.session.usage(), self.look, w, h):
                    self.display.detach()
                    self.styles.pick_frame = None
                    # A switch from Standard can leave larger buffers even in the active style.
                    discard_all = self.performance and self._resident_look is None
                    self.styles.renderer.release_inactive("none" if discard_all else self.look)
                    if discard_all or {self._resident_look, self.look} != {"clear", "clean"}:
                        self.styles.session.trim()
                self._resident_look = self.look
            if self.research.raw:
                rgb,count=self.research.raw_image(camera,w,h)
                self.styles.pick_frame=None
            else:
                rgb, count = self.style_picture(camera, w, h, self.position, self.phase, remember_frame=True)
            if isinstance(rgb, np.ndarray):
                self._set_background(renderer, rgb)
            elif not self.display.present(renderer, rgb):
                self._set_background(renderer, rgb.pixels())
            renderer.TexturedBackgroundOn()
            self.heads.setText(f"{int(count):,}")
            self._show_device()
        except Exception as error:
            self.styles.pick_frame = None
            renderer.TexturedBackgroundOff()
            self.heads.setText("–")
            self.device.setText(f"{self.style_box.currentText()} unavailable")
            from .validation import explain
            self.device.setToolTip(explain(error) + " Try another style or a smaller window.")
            if self.playing:
                QTimer.singleShot(0, self, lambda: self.set_playing(False))

    def _set_background(self, renderer, rgb: np.ndarray, texture=None):
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkCommonDataModel import vtkImageData
        from vtkmodules.vtkRenderingCore import vtkTexture
        h, w = rgb.shape[:2]
        image = vtkImageData()
        image.SetDimensions(w, h, 1)
        # VTK retains the NumPy owner. Flip once on the transfer fallback and for film frames.
        import cv2
        scalars = numpy_to_vtk(cv2.flip(rgb, 0).reshape(-1, 3), deep=False)
        image.GetPointData().SetScalars(scalars)
        if texture is None:
            if self._texture is None:
                self._texture = vtkTexture()
            texture = self._texture
            texture.SetInterpolate((w, h) != tuple(renderer.GetSize()))
            if renderer.GetBackgroundTexture() is not texture:
                renderer.SetBackgroundTexture(texture)
        texture.SetInputData(image)
        texture.Modified()
        return texture

    # --- colour ---------------------------------------------------------------------------------
    def change_axis(self):
        from PySide6.QtWidgets import QApplication,QMessageBox
        old=self.styles.vector
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.styles.set_direction(self.axis_box.state())
        except Exception as e:
            self.axis_box.set_axis(old)
            QMessageBox.warning(self,"Cannot apply direction",str(e))
        finally:
            QApplication.restoreOverrideCursor()
        self._legends["direction"].setToolTip(self.axis_box.toolTip())
        self.change_colour()

    def change_colour(self):
        self.axis_box.setVisible(self.colour_picker.currentData()=="direction")
        mode = self.branch_box.mode()
        if mode == "branch":
            if self.styles.palette is None:
                running = self.timer.isActive()
                self.timer.stop()
                try:
                    if not self.branch_box.prepare(self, self.styles):
                        return self.change_colour()
                finally:
                    if running:
                        self.anchor()
                        self.timer.start()
            palette = self.styles.palette
            self.branch_method.setText(palette.method)
            self.branch_method.setToolTip(f"{palette.assigned:,} tracks assigned. " + TIP)
        elif self.look == "spectral":
            self._spectral_colour = mode
        else:
            self._standard_colour = mode
        self.color_mode = mode
        self.legend.setCurrentWidget(self._legends[mode])
        self._show_heading()
        self._style_key = None
        self.show_now()

    # --- vessels, maps, full screen --------------------------------------------------------
    def _make_vessel_actor(self, mesh, opacity):
        actor = self.plotter.add_mesh(
            mesh, color="#9fb3c8", opacity=opacity, smooth_shading=bool(mesh.n_cells),
            name="reconstructed_vessels", ambient=.35, diffuse=.75, specular=.1,
            reset_camera=False, render=False)
        actor.SetVisibility(False)
        # PyVista's three camera lights deliver about 3.9 times the headlight intensity.
        actor.prop.diffuse, actor.prop.specular = .75/3.9, .1/3.9
        return actor

    @property
    def vessel_mesh(self):
        """Comparison and export can request the surface before its first display."""
        if not self._surface_loaded:
            self._surface_loaded = True
            try:
                mesh, path = optional_surface(self, self.vessel_mesh_path)
                if path is None:
                    self.vessel_mesh_path = None
                    self.vessel_box.hide()
                    self._show_opacity(False)
                else:
                    self.vessel_actor = self._make_vessel_actor(mesh, self.vessel_actor.prop.opacity)
                    self._vessel_mesh = mesh
                    self.vessel_box.setToolTip(self.vessel_note + f" · {mesh.n_cells:,} triangles")
            except Exception:
                self._surface_loaded = False
                raise
        return self._vessel_mesh

    def _show_opacity(self, visible: bool):
        for widget in self.opacity_widgets:
            widget.setVisible(visible and self.vessel_mesh_path is not None)

    def set_vessels_visible(self, value: bool):
        if value and not self._surface_loaded:
            from .validation import explain
            self.setCursor(Qt.CursorShape.WaitCursor)
            try:
                value = bool(self.vessel_mesh.n_cells)
            except Exception as error:
                value = False
                QMessageBox.warning(self, "Cannot display vessels", explain(error))
            finally:
                self.unsetCursor()
        if value and not self._vessel_mesh.n_cells:
            value = False
        if not value and self.vessel_box.isChecked():
            self.vessel_box.setChecked(False)
            return
        self.vessel_actor.SetVisibility(value)
        self._show_opacity(value)
        self._render()

    def set_vessel_opacity(self, value: int):
        self.vessel_actor.prop.opacity = value/100
        self.vessel_label.setText(f"{value}%")
        self._render()

    def direction_map(self):
        from .direction_dialog import show_map
        folder = self.session.parent if self.session.name.startswith("viewer_") else self.session
        rows = self.data.data.rows
        playing = self.playing
        self.set_playing(False)
        try:
            if show_map(self, rows["p"], rows["uid"], "XYZ", folder / "direction_maps", self.run_name):
                playing=False
        finally:
            self.set_playing(playing)

    def _escape(self):
        # The canvas can regain keyboard focus while the guide is still open.
        tour = self.guide_button.tour
        if tour is not None and tour.isVisible():
            tour.finish()
            return
        if self.measure.active:
            self.measure.button.setChecked(False)
            return
        # Qt routes the tool window's Escape shortcut to its parent viewer.
        # Reject the inspector normally so its finished handler clears the path.
        track = self.research.track
        if track is not None and track.isVisible():
            track.reject()
            return
        if self._focus_point is not None or self.depth_slice:
            RunViewer.remember_view(self)
            # A close-up preset may also have enabled a slice. Restore the
            # entire depth range without reapplying a preset or moving the camera.
            self._stop_motion()
            self._press_at = self._click_frame = None
            self._focus_point = self._parallel_focus = None
            self.focus_notice.hide()
            self.slab.setChecked(False)
            self.depth_slice = False
            self._style_key = None
            self._show_selection()
            self._render()
            return
        if self.isFullScreen():
            self.showMaximized()

    def toggle_fullscreen(self):
        self.showMaximized() if self.isFullScreen() else self.showFullScreen()
        self.fullscreen_button.setText("Exit full screen" if self.isFullScreen() else "Full screen")

    def export_film(self):
        """Lend the editor the current recording and restore the exact playback instant."""
        if self._film_open or self.closed:
            return
        running = self.timer.isActive()
        self.timer.stop()
        self._stop_motion()
        self._press_at = self._click_frame = None
        self._film_open = True
        editor = scene = None
        try:
            from .film_editor import FilmEditor
            from .film_scene import Scene

            # The editor renders at several sizes. Keep a still background on the
            # viewer while the shared GPU renderer uses its other output sizes.
            if self.display.device is not None:
                renderer = self.plotter.renderer
                self.plotter.ren_win.MakeCurrent()
                w, h = renderer.GetSize()
                if w and h:
                    rgb, _ = self.style_picture(self.plotter.camera, w, h, self.position, self.phase, live=True)
                    self._set_background(renderer, rgb)
                self.display.release()
            scene = Scene(self)
            editor = FilmEditor(scene, self)
            editor.exec()
        except Exception as exc:
            QMessageBox.critical(self, "Export film", f"{type(exc).__name__}: {exc}")
        finally:
            if editor is not None:
                editor.stop_preview()
                editor.deleteLater()
            if scene is not None:
                scene.close()
            self._film_open = False
            if self.performance:
                self._resident_look = None  # Retire export-sized histories on the next live frame.
            if not self.closed:
                self.plotter.ren_win.MakeCurrent()
                self._style_key = None
                self._render()
                self.anchor()
                if running:
                    self.timer.start()

    # --- mouse focus and track inspection --------------------------------------------------------
    def set_folded(self, open_: bool):
        self.inspector.setVisible(open_)
        self.fold.setArrowType(Qt.ArrowType.DownArrow if open_ else Qt.ArrowType.RightArrow)

    def _queue_motion(self, **delta):
        RunViewer.remember_view(self,True)
        self._at_preset = False
        if not self.motion.active:
            if self.playing and self.rate <= .10 and not self.performance:
                self.anchor()
            self._update_refresh_rate()
            self.timer.setInterval(2)
        self.motion.add(perf_counter(), **delta)

    def _stop_motion(self):
        self.motion.stop()
        self._set_tick_period()

    def _toggle_measure(self, on):
        self._press_at = self._click_frame = None
        self._stop_motion()
        self.focus_notice.hide()
        if self.look == "spectral":
            # Round-trip the current framing, including user navigation made
            # with the ruler open. Both passes use the same vertical span.
            camera = self.plotter.camera
            shot = self.styles.camera(camera.position, camera.focal_point, camera.up,
                                      2 * half_height(camera), 0.)
            apply_view_camera(self, shot, self.look)
            self._style_key = None
        if on:
            if self.research.raw:
                self.research.raw_mode(False)
            self.set_playing(False)
            self.plotter.setCursor(Qt.CursorShape.CrossCursor)
            # The reading and its instructions are in the panel.
            self._panel_for_measure = self.side_panel.isHidden()
            if self._panel_for_measure:
                self.show_panel(True)
            self.side_scroll.verticalScrollBar().setValue(0)
        else:
            self.plotter.unsetCursor()
            if self._panel_for_measure:
                self.show_panel(False)
            self._panel_for_measure = False
        self.plotter.setFocus(Qt.FocusReason.OtherFocusReason)
        self._render()
        self.research.status()

    def _measurement_hit(self, point, pick):
        """Use the measured bubble sample for a 3D endpoint, even with the mesh visible."""
        scale = self.plotter.devicePixelRatioF()
        x, y = (point.x()+.5)*scale, (point.y()+.5)*scale
        if pick is not None:
            hit = pick(x, y, 6*scale, exact_position=True)
            if hit is not None:
                return hit[0], f"Bubble, frame {hit[1]}"
        self._show_focus_notice(point, "No bubble here. Click a bubble or a dot on its trail.")
        return None

    def _measure_click(self, button, point, pick):
        if self.measure.projected and button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            # Use the exact click, including gaps between vessel edges.
            renderer = self.plotter.renderer
            if not renderer.GetActiveCamera().GetParallelProjection():
                self._show_focus_notice(point, "A projected ruler needs an orthographic view. Reopen Measure distance.")
                return
            # Qt scales both axes by the same DPR. Window dimensions round
            # independently at e.g. 150 percent, so width/height ratios can
            # stretch a diagonal. VTK already uses the true framebuffer size.
            scale = self.plotter.devicePixelRatioF()
            plane = view_plane(renderer.GetActiveCamera())
            start = None
            try:
                world = point_on_view_plane(renderer, point.x()*scale, point.y()*scale)
                if len(self.measure.points) == 1 and not on_same_plane(self._plane_at_pick, plane):
                    # Preserve A's visible position when the user rotates before
                    # placing B. Both endpoints must use the same depth for a 2D length.
                    pixel = view_pixel(renderer, self.measure.points[0])
                    if pixel is None:
                        self._show_focus_notice(point, "A is behind the camera. Rotate back or clear the measurement.")
                        return
                    start = point_on_view_plane(renderer, *pixel)
                self._plane_at_pick = plane
                self.measure.add(world, projected_start=start)
            except ValueError as error:
                self._show_focus_notice(point, str(error))
            return
        if not self._can_pick(button):
            return
        try:
            hit = self._measurement_hit(point, pick)
        except Exception as error:
            self._show_focus_notice(point, f"Could not pick here ({error})")
            return
        if hit is None:
            return
        world, source = hit
        if button == Qt.MouseButton.LeftButton:
            self._focus_at(point, world)
        else:
            self.measure.add(world, source)

    def _can_pick(self, button):
        return (button == Qt.MouseButton.RightButton or
                (button == Qt.MouseButton.LeftButton and self.look != "spectral"))

    def _freeze_click(self):
        if self._click_frame is not None:
            try:
                self._click_frame = self.styles.capture_pick(self._click_frame)
            except (OSError, RuntimeError) as exc:
                self._click_frame = None
                if self._press_at is not None:
                    self._show_focus_notice(self._press_at[1], f"Cannot inspect this frame ({exc})")

    def _drag_to(self, point):
        button, start = self._press_at
        # Keep small hand movements inside the click threshold.
        if not self._dragged and (point-start).manhattanLength() <= 4:
            return
        self._dragged = True
        self._click_frame = None
        delta = point-self._drag_last
        self._drag_last = point
        if delta.isNull():
            return
        w, h = max(1, self.plotter.width()), max(1, self.plotter.height())
        if button == Qt.MouseButton.LeftButton:
            self._queue_motion(yaw=-200.*delta.x()/w, pitch=200.*delta.y()/h)
        elif button == Qt.MouseButton.RightButton:
            self._queue_motion(zoom=20.*math.log(1.1)*delta.y()/h)
        else:
            self._queue_motion(pan_x=delta.x()/h, pan_y=delta.y()/h)

    def eventFilter(self, watched, event):
        if watched is not getattr(self, "plotter", None):
            return super().eventFilter(watched, event)
        kind = event.type()
        if self.research.compass.viewport_event(event):
            return True
        records=self.research.records
        if kind in (QEvent.Type.UngrabMouse,QEvent.Type.Hide,QEvent.Type.Resize):
            records.drag=None
        if self.research.raw and kind in (QEvent.Type.MouseButtonPress,QEvent.Type.MouseMove,QEvent.Type.MouseButtonRelease):
            return True
        if (kind == QEvent.Type.MouseButtonPress and self.measure.active and not event.modifiers()
                and (event.button() == Qt.MouseButton.RightButton or
                     (self.measure.projected and event.button() == Qt.MouseButton.LeftButton))):
            scale = self.plotter.devicePixelRatioF()
            if records.start_drag(
                    event.position().toTuple(), [(x/scale, y/scale) for x, y in self.distance_overlay.pixels]):
                self._stop_motion()
                self._press_at = self._click_frame = None
                return True
        if records.drag is not None:
            if kind==QEvent.Type.MouseMove:return True
            if kind==QEvent.Type.MouseButtonRelease:
                pt=event.position()
                try:
                    if self.measure.projected:
                        if not on_same_plane(self._plane_at_pick,view_plane(self.plotter.camera)):
                            self._show_focus_notice(pt,"Use Measurements → Edit to return to the original plane.")
                            return True
                        scale = self.plotter.devicePixelRatioF()
                        records.finish_drag(point_on_view_plane(self.plotter.renderer, pt.x()*scale, pt.y()*scale))
                    elif (hit:=self._measurement_hit(pt,self.styles.capture_pick(self.styles.pick_frame))):
                        records.finish_drag(*hit)
                except ValueError as e:
                    self._show_focus_notice(pt,str(e))
                finally:
                    records.drag=None
                return True
        if kind == QEvent.Type.Wheel and not event.modifiers():
            steps = event.angleDelta().y()/120.
            if not steps:
                steps = event.pixelDelta().y()/120.
            if steps:
                self.focus_notice.hide()
                self._click_frame = None
                self._queue_motion(zoom=-2.*math.log(1.1)*steps)
                event.accept()
                return True
        elif kind == QEvent.Type.MouseButtonPress:
            self.focus_notice.hide()
            self._stop_motion()
            button = event.button()
            # Let VTK retain its modified gestures (e.g. Shift + left drag).
            if (button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton)
                    and event.buttons() == button and not event.modifiers()):
                self.plotter.setFocus(Qt.FocusReason.MouseFocusReason)
                self._press_at = (button, event.position())
                self._drag_last = event.position()
                self._dragged = False
                # Keep the press for rotation, but skip the GPU snapshot for
                # buttons that cannot pick anything in the active style.
                skip_image = self.measure.active and self.measure.projected
                wants_image = self._can_pick(button) and not skip_image
                self._click_frame = self.styles.pick_frame if wants_image else None
                return True
        elif kind == QEvent.Type.MouseMove and self._press_at is not None:
            self._drag_to(event.position())
            return True
        elif kind == QEvent.Type.MouseButtonRelease and self._press_at is not None:
            press = self._press_at
            if press[0] != event.button():
                return True
            self._drag_to(event.position())
            self._freeze_click()
            pick = self._click_frame
            self._press_at = self._click_frame = None
            if not self._dragged and not event.buttons() and not event.modifiers():
                if self.measure.active:
                    self._measure_click(press[0], press[1], pick)
                elif pick is not None:
                    self._click_view(press[0], press[1], pick)
            return True
        elif kind in (QEvent.Type.MouseButtonDblClick, QEvent.Type.UngrabMouse, QEvent.Type.Hide, QEvent.Type.Resize):
            self._press_at = self._click_frame = None
            if kind != QEvent.Type.UngrabMouse:
                self.focus_notice.hide()
                self._stop_motion()
        return super().eventFilter(watched, event)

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
        if not self._can_pick(button):
            return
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
                # Playback may have advanced between press and release.
                args = getattr(pick,"args",())
                frame = args[2] if len(args)>2 else self.data.locate(self.position,self.ordered)[1]
                self.research.inspect_pick(self.plotter, point.toPoint(), frame)
            return
        world = hit[0] if hit is not None else self._vessel_point(x, y)
        if world is None:
            self._show_focus_notice(point, "Left-click focus · No target here")
            return
        self._focus_at(point, world)

    def _focus_at(self, point, world):
        RunViewer.remember_view(self)
        # Keep a world anchor for the focal plane and the local macro cutaway. Do not pan.
        self._focus_point = tuple(world)
        hint = "Left-click focus"
        if self.measure.active:
            hint += "  ·  Right-click to measure"
        elif self.look == "macro":
            hint += "  ·  Esc to show all depths"
        self._show_focus_notice(point, hint)
        self._show_selection()
        self._render()

    def _vessel_point(self, x: float, y: float):
        """Use the visible surface as a focus fallback during normal navigation."""
        if not self.vessel_actor.GetVisibility() or not self.vessel_mesh.n_cells:
            return None
        from vtkmodules.vtkRenderingCore import vtkCellPicker
        if self._surface_picker is None:
            from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
            picker = vtkCellPicker()
            picker.PickFromListOn()
            picker.AddPickList(self.vessel_actor)
            locator = vtkStaticCellLocator()
            locator.SetDataSet(self.vessel_actor.GetMapper().GetInput())
            locator.BuildLocator()
            picker.AddLocator(locator)
            self._surface_picker = picker
        picker = self._surface_picker
        renderer = self.plotter.renderer
        ox, oy = renderer.GetOrigin()
        if picker.Pick(ox+x, oy+renderer.GetSize()[1]-y, 0., renderer):
            return np.asarray(picker.GetPickPosition())
        return None

    def select(self, track: int | None):
        if self.research.track is not None and self.research.track.track_key != track:
            self.research.dismiss_track()
        if track is not None and track != self.selected:
            _, frames, xyz = self.data.track_samples(track)
            if len(frames):
                block, number = self.data.track_file(track)
                self.track_path.set_track(block, frames, xyz)
                self.inspect_rows["Track"].setText(f"track {number:,} of its file")
                self.inspect_rows["File"].setText(self.data.file_label(block))
                unit = "position" if len(frames) == 1 else "positions"
                self.inspect_rows["Track length"].setText(f"{len(frames):,} {unit}")
            else:
                # An older project can refer to a track no longer in this run.
                track = None
        if track is None:
            self.track_path.clear()
            for value in self.inspect_rows.values():
                value.setText("–")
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
            if self.selected is not None:
                # Keep the identity and full length while the playhead is outside the track.
                for key in ("Frame", "Position (mm)", "Track speed", "Direction"):
                    rows[key].setText("–")
                rows["Shown"].setText("No current bubble in this frame or slice")
            self.marker.SetVisibility(False)
            self.clear_button.setEnabled(self.selected is not None)
            return
        i = int(hit[0])
        record, track = self._rows[i], int(self.selected)
        speed, hue = d.speed(track, self._source), int(record["hue"])
        if self.styles.axis_labels is not None:
            hue=int(self.styles.axis_labels[track])
        xyz = self._xyz[i]
        _, local = d.locate(self.position, self.ordered)
        rows["Frame"].setText(f"{local} of {d.file_frames(self.track_path.block)}")
        rows["Position (mm)"].setText(f"x {xyz[0]:.4f}   y {xyz[1]:.4f}   z {xyz[2]:.4f}")
        rows["Shown"].setText(f"straight-line step {self.phase*100:.0f}% of the way to frame {local+1}"
                              if self._moving[i] else "measured position")
        rows["Track speed"].setText("unknown (fewer than two samples)" if not np.isfinite(speed) else
                                    f"{speed:.2f} mm/s (median)")
        rows["Direction"].setText(DIRECTION_NAMES[min(hue, 2)])
        self.inspect_hint.setVisible(False)
        self.marker.position = xyz
        self.marker.SetVisibility(True)
        self.clear_button.setEnabled(True)

    def closeEvent(self, event):
        if not self.closed:
            if not self.research.closing():
                event.ignore()
                return
            self.closed = True
            self.timer.stop()
            if self._warmup:
                self._warmup.close()
                self._warmup = None
            if self.display.device is not None:
                self.plotter.ren_win.MakeCurrent()
                self.display.release()
            self.styles.pick_frame = None
            self.styles.renderer.release_inactive("none")
            self.styles.session.close()
            self.plotter.close()
        super().closeEvent(event)
