"""Viewer for a launcher run: controls on the left, 3D view in the middle, timeline below.

Same engine as ``ulm-viewer`` (DepthViewer: cache, player, depth modes); only the layout and
labels change, plus the reconstructed vessel surface. Cameras frame *this run's* data: the
saved Global / Close-up presets are tuned for the reference dataset and are not offered here.
The 3D widget is never re-parented (that can lose the OpenGL context on Windows).
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QDoubleSpinBox, QFileDialog, QGridLayout,
                               QHBoxLayout, QLabel, QPushButton, QRadioButton, QScrollArea, QSlider,
                               QVBoxLayout, QWidget)

from ulmvis.flow.amount import LEVELS, real_bubbles_at_once, slot_mask, thin_snapshot
from ulmvis.flow.observed import TRAIL_DETECTIONS, ObservedTracks
from ulmvis.flow.views import density_grid, direction_rgb, direction_values, robust_max
from ulmvis.spatial.geometry import roi_mask
from .viewer import DepthViewer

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
# Solid round dot with a thin anti-aliased rim, replacing the soft Gaussian falloff.
# offsetVCVSOutput is in splat-scale units (the engine sets the quad to 3x that scale).
CRISP_SPLAT = """//VTK::Color::Impl
float crispR2 = dot(offsetVCVSOutput.xy, offsetVCVSOutput.xy)/2.25;
if (crispR2 > 1.0) { discard; }
opacity = opacity*(1.0-smoothstep(0.82, 1.0, crispR2));
"""
MODES = (("A", "Original space", "Every point as recorded; no depth effect."),
         ("B", "Depth fade", "Points fade with distance from the camera."),
         ("C", "Depth slab", "Only a slab of chosen depth is solid; the rest is faint."),
         ("D", "Focus + context", "A box stays solid; everything outside is faint."))


def _section(text: str) -> QLabel:
    label = QLabel(text.upper())
    label.setProperty("role", "section")
    return label


def _hint(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "hint")
    label.setWordWrap(True)
    return label


def _spin(low, high, value, step, decimals=2, suffix=""):
    spin = QDoubleSpinBox()
    spin.setRange(low, high)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setValue(value)
    spin.setSuffix(suffix)
    return spin


class RunViewer(DepthViewer):
    def __init__(self, assets, *, session: Path, vessel_mesh: Path, initial_frame: int = 0, run_name: str = "",
                 path_sources: Path | None = None, guide_paths: Path | None = None, dataset: Path | None = None):
        self.run_ready = False  # the base class calls our overrides before the new panel exists
        self.show_history = False
        self.show_trails = True
        self.depth_blur = False  # the engine's lens-style defocus; off = sharp bubbles at every zoom
        self.crisp = True  # solid dots instead of soft Gaussian splats
        self.color_mode = "speed"  # speed | direction | density
        self.density_actor = None
        self.selected_id: int | None = None
        self.sources = {}
        self.bank = None  # guide paths: only used for the density map
        if guide_paths is not None and Path(guide_paths).is_file():
            from ulmvis.flow.paths import PathBank
            self.bank = PathBank.load(Path(guide_paths))
        self.observed = None  # every detection of the bubble MAT file, unprocessed
        if dataset is not None and (Path(dataset)/"manifest.json").is_file():
            from ulmvis.data.dataset import load_dataset
            self.observed = ObservedTracks(load_dataset(Path(dataset)))
        self.source_mode = "animation"  # opens like before; observed bubbles are one click away
        self.obs_offset = 0.
        self._obs = None
        self._obs_t = None
        if path_sources is not None and Path(path_sources).is_file():
            import json
            self.sources = {r["path_index"]: r for r in json.loads(Path(path_sources).read_text(encoding="utf-8"))}
        super().__init__(assets, session=session, initial_frame=initial_frame)
        import pyvista as pv
        self.setWindowTitle(f"ULMvis | {run_name or 'run'} | Vessels + bubbles")
        self.vessel_mesh = pv.read(vessel_mesh)
        if not self.plotter.renderer.lights:
            self.plotter.add_light(pv.Light(light_type="headlight", intensity=1.0))
        self.vessel_actor = self.plotter.add_mesh(
            self.vessel_mesh, color="#9fb3c8", opacity=.25, smooth_shading=True, name="reconstructed_vessels",
            ambient=.35, diffuse=.75, specular=.1, reset_camera=False)
        self.marker = self.plotter.add_mesh(pv.Sphere(radius=1., theta_resolution=24, phi_resolution=12),
                                            color="white", style="wireframe", line_width=1.5, lighting=False,
                                            name="selected_bubble", reset_camera=False)
        self.marker.SetVisibility(False)
        # Observed bubbles get their own actors: exact detections, screen-space round dots.
        pv.global_theme.allow_empty_mesh = True
        self.obs_meshes, self.obs_actors = {}, {}
        for key, size in (("heads", 9.), ("trails", 5.)):
            mesh = pv.PolyData(np.zeros((1, 3)))
            mesh["rgba"] = np.zeros((1, 4), np.uint8)
            self.obs_meshes[key] = mesh
            self.obs_actors[key] = self.plotter.add_points(
                mesh, scalars="rgba", rgba=True, point_size=size, render_points_as_spheres=True, lighting=False,
                name=f"observed_{key}", reset_camera=False, show_scalar_bar=False)
            self.obs_actors[key].SetVisibility(False)
        # Clicks are watched at the Qt level: VTK's rotate tool grabs the mouse on press, after
        # which VTK sends the release only to that tool, so a VTK release observer never fires.
        self._press_at = None
        self.plotter.installEventFilter(self)
        # Depth blur: the engine re-reads its defocus setting whenever it reconfigures; keep the choice.
        configure = self.scene._configure

        def keep_blur_choice():
            configure()
            self.engine_defocus = self.scene.defocus  # the engine's value for the current mode
            if not self.depth_blur:
                self.scene.defocus = 0.
        self.scene._configure = keep_blur_choice
        self.engine_defocus = self.scene.defocus
        if not self.depth_blur:
            self.scene.defocus = 0.
            self.scene.refresh_camera(force=True)
        # Bubble amount: every displayed snapshot passes through a stable slot subset.
        self.slot_count = len(self.current.frame.path_indices)
        self.real_at_once = real_bubbles_at_once(list(self.sources.values())) if self.sources else 0.
        self._amount_mask = None
        self._shown = None
        raw_display = self.scene.display

        clock0 = float(self.cache.data_times_s[0])

        def display(snapshot):
            if snapshot is not self._shown:  # the engine re-displays its last (already converted) snapshot
                self._shown = thin_snapshot(snapshot, self._amount_mask) if self._amount_mask is not None else snapshot
                if self.observed is not None:
                    self._obs_t = self.observed.time_for(snapshot.frame.t_sim_s-clock0, self.obs_offset)
            result = raw_display(self._shown)
            if self.color_mode == "direction":
                self._recolor_direction()
            if self.source_mode == "observed":
                self._update_observed()
            return result
        self.scene.display = display
        self.scene.display(self.current)  # first frame in the chosen source
        self._rebuild_layout(run_name)
        self.setStyleSheet(STYLE)  # after the property-tagged widgets exist
        self.run_ready = True
        if self.crisp:
            self.set_crisp(True)
        self.fit_view()
        self._sync_controls()

    # --- layout ------------------------------------------------------------------------
    def _rebuild_layout(self, run_name: str):
        layout = self.centralWidget().layout()
        items = [layout.takeAt(0) for _ in range(layout.count())]
        top_row, depth_group, aids_row, plot_item, controls, footer, meaning = items
        # Old top bar, depth box and guide row: hidden (still own the base class's handlers).
        for i in range(top_row.layout().count()):
            widget = top_row.layout().itemAt(i).widget()
            if widget is not None and widget not in (self.reset_button, self.fullscreen_button):
                widget.hide()
        depth_group.widget().hide()
        for i in range(aids_row.layout().count()):
            widget = aids_row.layout().itemAt(i).widget()
            if widget is not None:
                widget.hide()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QWidget()
        header.setObjectName("Header")
        header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        h = QHBoxLayout(header)
        h.setContentsMargins(18, 10, 18, 10)
        name = QLabel("ULMvis")
        name.setObjectName("AppName")
        self.run_label = QLabel(run_name)
        self.run_label.setProperty("role", "muted")
        h.addWidget(name)
        h.addWidget(self.run_label)
        h.addStretch()
        shot = QPushButton("Save screenshot")
        shot.clicked.connect(self.save_screenshot)
        self.fullscreen_button.setText("Full screen")
        self.reset_button.hide()
        h.addWidget(shot)
        h.addWidget(self.fullscreen_button)
        layout.addWidget(header)

        middle = QHBoxLayout()
        middle.setSpacing(0)
        layout.addLayout(middle, stretch=1)
        scroll = QScrollArea()
        scroll.setObjectName("LeftScroll")
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(310)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self._left_panel())
        middle.addWidget(scroll)
        viewport = QVBoxLayout()
        viewport.setContentsMargins(10, 10, 10, 10)
        middle.addLayout(viewport, stretch=1)
        viewport.addWidget(plot_item.widget())  # same parent: no native re-parenting
        middle.addWidget(self._inspector())

        timeline = QWidget()
        timeline.setObjectName("Timeline")
        timeline.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        t = QVBoxLayout(timeline)
        t.setContentsMargins(18, 8, 18, 8)
        self.play_button.setObjectName("PlayButton")
        self.play_button.setToolTip("Play / pause (Space)")
        self.restart_button.setText("Restart")
        t.addLayout(controls.layout())
        t.addLayout(footer.layout())
        self.meaning.setProperty("role", "hint")
        t.addWidget(meaning.widget())
        layout.addWidget(timeline)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.toggle_play)

    def _left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("LeftPanel")
        panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        v = QVBoxLayout(panel)
        v.setContentsMargins(14, 8, 14, 14)
        v.setSpacing(4)

        v.addWidget(_section("View mode"))
        self.mode_group = QButtonGroup(self)
        for key, title, _hint_text in MODES:
            button = QRadioButton(title)
            button.setProperty("role", "mode")
            button.setProperty("mode", key)
            button.setChecked(key == self.scene.depth_controller.parameters.mode)
            self.mode_group.addButton(button)
            v.addWidget(button)
        self.mode_group.buttonToggled.connect(self._mode_clicked)
        self.mode_hint = _hint()
        v.addWidget(self.mode_hint)

        # One list: what moves, and how many. Only one choice can be active, so nothing is "dead".
        v.addWidget(_section("Bubbles"))
        self.bubble_group = QButtonGroup(self)
        real = self.observed.mean_at_once() if self.observed is not None else self.real_at_once
        ratio = self.slot_count/real if real > 0 else 0
        options = [("observed", None, f"Observed bubbles (original data)  ·  avg {real:,.0f}", self.observed is not None)]
        if real > 0:
            for k in LEVELS[1:]:
                options.append(("animation", k*real, f"Animation ×{k:,}  ·  ≈{k*real:,.0f}", k*real <= self.slot_count))
        options.append(("animation", None, f"Animation, all generated  ·  {self.slot_count:,}"
                        + (f" (×{ratio:,.0f})" if ratio else ""), True))
        for source, target, title, available in options:
            button = QRadioButton(title if available else title+"  (needs a rebuild)")
            button.setProperty("role", "mode")
            button.setProperty("source", source)
            button.setProperty("target", -1. if target is None else float(target))
            button.setEnabled(available)
            button.setChecked(source == self.source_mode and target is None)
            self.bubble_group.addButton(button)
            v.addWidget(button)
        self.bubble_group.buttonToggled.connect(self._bubbles_clicked)
        self.source_hint = _hint()
        v.addWidget(self.source_hint)
        self.offset_row = QWidget()
        o = QVBoxLayout(self.offset_row)
        o.setContentsMargins(0, 0, 0, 0)
        self.offset_label = _hint()
        self.offset_slider = QSlider(Qt.Orientation.Horizontal)
        self.offset_slider.setRange(0, 1000)
        self.offset_slider.setToolTip("Which part of the recording the timeline starts from")
        self.offset_slider.valueChanged.connect(self._offset_changed)
        o.addWidget(self.offset_label)
        o.addWidget(self.offset_slider)
        v.addWidget(self.offset_row)
        self.max_ratio = ratio

        self._update_source_widgets()

        v.addWidget(_section("Colour and view"))
        self.color_group = QButtonGroup(self)
        for key, title in (("speed", "Speed"), ("direction", "Direction (towards / away from probe)"),
                           ("density", "Bubble density map")):
            button = QRadioButton(title)
            button.setProperty("role", "mode")
            button.setProperty("color", key)
            button.setChecked(key == self.color_mode)
            button.setEnabled(key != "density" or self.bank is not None)
            self.color_group.addButton(button)
            v.addWidget(button)
        self.color_group.buttonToggled.connect(self._color_clicked)
        self.color_hint = _hint()
        v.addWidget(self.color_hint)
        self._color_hint()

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
        v.addWidget(_hint(f"{self.vessel_mesh.n_cells:,} triangles · display surface, not a measured lumen"))
        self.crisp_box = QCheckBox("Crisp bubbles (solid dots)")
        self.crisp_box.setToolTip("Untick for the original soft, glowing Gaussian dots")
        self.crisp_box.setChecked(self.crisp)
        self.crisp_box.toggled.connect(self.set_crisp)
        v.addWidget(self.crisp_box)
        self.blur_box = QCheckBox("Depth blur (soft far bubbles)")
        self.blur_box.setToolTip("Lens-style blur: bubbles behind the focus depth are drawn larger and fainter")
        self.blur_box.setChecked(self.depth_blur)
        self.blur_box.toggled.connect(self.set_depth_blur)
        v.addWidget(self.blur_box)
        self.trails_box = QCheckBox("Trails (small dots behind each bubble)")
        self.trails_box.setChecked(True)
        self.trails_box.toggled.connect(lambda value: (setattr(self, "show_trails", value), self.draw()))
        v.addWidget(self.trails_box)
        self.history_box = QCheckBox("History points (still dots)")
        self.history_box.setToolTip("All recorded track positions, drawn as a static background")
        self.history_box.setChecked(self.show_history)
        self.history_box.toggled.connect(self.set_history_visible)
        v.addWidget(self.history_box)
        self.enabled_box = QCheckBox("Depth effect on")
        self.enabled_box.setChecked(self.scene.depth_controller.parameters.enabled)
        self.enabled_box.toggled.connect(lambda value: self.queue_parameters(enabled=value))
        v.addWidget(self.enabled_box)

        v.addWidget(_section("Depth settings"))
        self.depth_note = _hint()
        v.addWidget(self.depth_note)
        self.mode_boxes = {}
        # B: fade
        box, g = QWidget(), QGridLayout()
        box.setLayout(g)
        g.setContentsMargins(0, 0, 0, 0)
        self.near_spin = _spin(0, .99, .1, .05)
        self.far_spin = _spin(.01, 1, .9, .05)
        self.strength_spin = _spin(.01, 10, 1.5, .1)
        self.minimum_spin = _spin(0, 1, .12, .05)
        for i, (key, label, widget) in enumerate((("near", "Near", self.near_spin), ("far", "Far", self.far_spin),
                                                  ("strength", "Strength", self.strength_spin),
                                                  ("minimum_opacity", "Minimum opacity", self.minimum_spin))):
            g.addWidget(QLabel(label), i, 0)
            g.addWidget(widget, i, 1)
            widget.valueChanged.connect(lambda value, k=key: self.queue_parameters(**{k: value}))
        self.mode_boxes["B"] = box
        # C: slab
        box, g = QWidget(), QVBoxLayout()
        box.setLayout(g)
        g.setContentsMargins(0, 0, 0, 0)
        self.depth_widgets = {}
        for key, maximum in (("focus", 1000), ("thickness", 1000), ("feather", 250)):
            label = QLabel()
            spin = _spin(.001 if key == "thickness" else 0, 1000, 0, .1, 3, " mm")
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(10 if key == "thickness" else 0, maximum)
            slider.setValue(round(getattr(self.scene.depth_controller.parameters, key)*1000))
            slider.valueChanged.connect(lambda value, k=key: self.queue_parameters(**{k: value/1000}))
            spin.valueChanged.connect(lambda value, k=key: self.from_mm(k, value))
            row = QHBoxLayout()
            row.addWidget(label, stretch=1)
            row.addWidget(spin)
            g.addLayout(row)
            g.addWidget(slider)
            self.depth_widgets[key] = (slider, spin, label)
        self.background_label = QLabel()
        self.background_slider = QSlider(Qt.Orientation.Horizontal)
        self.background_slider.setRange(0, 100)
        self.background_slider.setValue(12)
        self.background_slider.valueChanged.connect(lambda value: self.queue_parameters(background_opacity=value/100))
        g.addWidget(self.background_label)
        g.addWidget(self.background_slider)
        self.mode_boxes["C"] = box
        # D: focus box
        box, g = QWidget(), QGridLayout()
        box.setLayout(g)
        g.setContentsMargins(0, 0, 0, 0)
        self.context_spin = _spin(0, 1, .15, .05)
        self.context_spin.valueChanged.connect(lambda value: self.queue_parameters(context_opacity=value))
        g.addWidget(QLabel("Outside opacity"), 0, 0)
        g.addWidget(self.context_spin, 0, 1, 1, 2)
        g.addWidget(_hint("Focus box (mm): min / max"), 1, 0, 1, 3)
        self.roi_spins = []
        roi = self.scene.depth_controller.parameters.focus_roi
        for axis in range(3):
            g.addWidget(QLabel("XYZ"[axis]), axis+2, 0)
            pair = []
            for edge in range(2):
                spin = _spin(-1000, 1000, roi[axis][edge], .1, 3)
                spin.editingFinished.connect(self.roi_changed)
                g.addWidget(spin, axis+2, edge+1)
                pair.append(spin)
            self.roi_spins.append(pair)
        zoom = QPushButton("Zoom to focus box")
        zoom.clicked.connect(self.focus_roi)
        g.addWidget(zoom, 5, 0, 1, 3)
        self.mode_boxes["D"] = box
        self.mode_boxes["A"] = _hint("No settings: this mode shows every point unchanged.")
        for widget in self.mode_boxes.values():
            v.addWidget(widget)

        v.addWidget(_section("Guides"))
        for key, title in (("axes", "XYZ axes"), ("box", "Data bounds"), ("roi", "Focus box"), ("marker", "Camera focus")):
            box = QCheckBox(title)
            box.toggled.connect(lambda value, k=key: self.toggle_aid(k, value))
            v.addWidget(box)
        v.addWidget(_hint("Data bounds are the point-cloud extent, not an organ outline."))
        v.addStretch(1)
        return panel

    # --- behaviour -----------------------------------------------------------------------
    def _mode_clicked(self, button, checked):
        if checked:
            self.mode_box.setCurrentIndex(self.mode_box.findData(button.property("mode")))  # base change_mode

    def fit_view(self):
        """Frame this run's points and vessels, keeping the current viewing direction."""
        xyz = np.asarray(self.scene.reference_xyz)
        low = np.minimum(xyz.min(axis=0), np.asarray(self.vessel_mesh.bounds[::2]))
        high = np.maximum(xyz.max(axis=0), np.asarray(self.vessel_mesh.bounds[1::2]))
        centre, size = (low+high)/2, float(np.linalg.norm(high-low)) or 1.
        camera = self.plotter.camera
        direction = np.asarray(camera.position)-np.asarray(camera.focal_point)
        direction = direction/np.linalg.norm(direction) if np.linalg.norm(direction) > 0 else np.array([0., -1., 0.])
        camera.focal_point = centre
        camera.position = centre+direction*2.5*size
        camera.parallel_scale = .5*size
        if not camera.parallel_projection:
            camera.view_angle = float(np.degrees(2*np.arctan(.5*size/(2.5*size))))
        self.aids.clipping()
        self.scene.refresh_camera(force=True)
        # Focus box for mode D: the middle 40% of this data (the preset box belongs to the reference data).
        half = .2*(high-low)
        self.queue_parameters(focus_roi=[[float(c-h), float(c+h)] for c, h in zip(centre, half)])
        self.aids.update()
        self.update_depth_labels()
        self.draw()

    def change_view(self, *_):
        self.fit_view()  # replaces the reference-data Global / Close-up presets

    def set_vessels_visible(self, value: bool):
        self.vessel_actor.SetVisibility(value)
        self.vessel_opacity.setEnabled(value)
        self.draw()

    def set_vessel_opacity(self, value: int):
        self.vessel_actor.prop.opacity = value/100
        self.vessel_label.setText(f"{value}%")
        self.draw()

    def save_screenshot(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save screenshot", str(self.session/"view.png"), "PNG image (*.png)")
        if path:
            self.plotter.screenshot(path)

    # --- bubbles: observed or animation, and how many -------------------------------------
    def _bubbles_clicked(self, button, checked):
        if not checked:
            return
        source, target = button.property("source"), button.property("target")
        if source != self.source_mode:
            self.selected_id = None  # identities differ between the two sources
        self.source_mode = source
        self._amount_mask = None if source == "observed" or target < 0 else slot_mask(self.slot_count, target)
        self._redisplay()

    def _offset_changed(self, value: int):
        if self.observed is not None:
            self.obs_offset = value/1000*self.observed.span
            self._redisplay()

    def _redisplay(self):
        self._shown = None
        self.scene.display(self.current)
        self._update_source_widgets()
        self._show_selection()
        self.draw()

    def _update_source_widgets(self):
        if not hasattr(self, "offset_row"):
            return
        observed = self.source_mode == "observed"
        self.offset_row.setVisible(observed)
        if observed:
            o = self.observed
            self.source_hint.setText(
                f"Every detection in the bubble file: {o.detections:,} detections in {len(o.tracks):,} tracks over "
                f"{o.span*1000:,.0f} ms. Each bubble is drawn exactly where and when it was detected and stays there "
                f"until its next detection; nothing is interpolated or added. Played "
                f"{1/self.cache.config['simulation_rate']:.0f}× slower than real time.")
            self._offset_text()
        elif self._amount_mask is not None:
            self.source_hint.setText("Synthetic particles moving along track segments at each track's average "
                                     "speed. This level shows a fixed share of them; their motion does not change.")
        else:
            self.source_hint.setText("Every synthetic particle the animation generated (flow.particle_budget). "
                                     f"Levels above ×{self.max_ratio:,.0f} need a larger budget and a new run.")

    def _offset_text(self):
        o = self.observed
        now = (self._obs_t-o.t0) if self._obs_t is not None else self.obs_offset
        live = len(self._obs.tracks) if self._obs is not None else 0
        self.offset_label.setText(f"Start point in the recording: {self.obs_offset*1000:,.0f} ms\n"
                                  f"Now showing {now*1000:,.1f} of {o.span*1000:,.0f} ms\n"
                                  f"Bubbles detected right now: {live:,} (average {o.mean_at_once():,.0f})")

    # --- observed bubbles ----------------------------------------------------------------
    def _obs_colors(self, tracks, rows) -> np.ndarray:
        if self.color_mode == "direction":
            return direction_rgb(direction_values(self.observed.local_direction(rows)))
        speed = self.observed.mean_speed_mm_s[tracks]
        rgb = self.scene.colors.rgba(np.nan_to_num(speed, nan=0.), np.ones(len(speed)))[:, :3].copy()
        rgb[np.isnan(speed)] = (170, 180, 195)  # seen once: no speed
        return rgb

    def _update_observed(self):
        if self.observed is None or self._obs_t is None or not hasattr(self, "obs_meshes"):
            return
        import pyvista as pv
        f = self._obs = self.observed.frame(self._obs_t)
        rgb = self._obs_colors(f.tracks, f.rows)
        heads = pv.PolyData(np.asarray(f.xyz, float))
        heads["rgba"] = np.c_[rgb, np.full(len(rgb), 255, np.uint8)].astype(np.uint8)
        self.obs_meshes["heads"].copy_from(heads)
        by_track = np.zeros((len(self.observed.tracks), 3), np.uint8)
        by_track[f.tracks] = rgb
        alpha = np.rint(255*(1-f.trail_age/(TRAIL_DETECTIONS+1))).astype(np.uint8)
        trails = pv.PolyData(np.asarray(f.trail_xyz, float))
        trails["rgba"] = np.c_[by_track[f.trail_tracks], alpha].astype(np.uint8)
        self.obs_meshes["trails"].copy_from(trails)

    def _display_frame(self):
        return (self._shown or self.current).frame

    # --- colour and view (direction / density from Lily's viewer) ---------------------
    def _color_clicked(self, button, checked):
        if not checked:
            return
        mode = button.property("color")
        if mode == "density" and self.density_actor is None:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self._build_density()
            finally:
                QApplication.restoreOverrideCursor()
        self.color_mode = mode
        self._color_hint()
        self._set_legend()
        self._redisplay()

    def _color_hint(self):
        self.color_hint.setText({
            "speed": "Colour = each track's average speed (fixed scale, legend below).",
            "direction": "Colour = flow along the depth axis: amber towards the probe, blue away from it "
                         "(deeper), violet/pink across. Stretched so slanted vessels still differ.",
            "density": "Glowing volume = how much track length passes through each spot (every millimetre of "
                       "track counts once). Moving bubbles are hidden in this view.",
        }[self.color_mode])

    def _recolor_direction(self):
        shot, scene = self._shown, self.scene
        if shot is None:
            return
        frame = shot.frame
        d = direction_values(frame.tangents)
        slots = scene.displayed_slot_indices
        heads = scene.heads.mesh
        if len(slots) and heads.n_points == len(slots):
            heads.point_data["display_rgba"][:, :3] = direction_rgb(d[slots])
            heads.GetPointData().GetArray("display_rgba").Modified()
        xyz, paths, _alpha = shot.tails
        if len(paths):
            keep = roi_mask(xyz, scene.bounds) & scene.allowed_paths[paths]
            tails = scene.tails.mesh
            if tails.n_points == int(keep.sum()):
                by_path = np.zeros(len(scene.allowed_paths))
                by_path[frame.path_indices] = d
                tails.point_data["display_rgba"][:, :3] = direction_rgb(by_path[paths[keep]])
                tails.GetPointData().GetArray("display_rgba").Modified()

    def _build_density(self):
        import pyvista as pv
        counts, origin, voxel = density_grid(self.bank)
        grid = pv.ImageData(dimensions=counts.shape, spacing=(voxel,)*3, origin=origin)
        grid["density"] = counts.ravel(order="F")
        camera = self.plotter.camera.copy()
        self.density_actor = self.plotter.add_volume(
            grid, scalars="density", cmap="magma", clim=(0, robust_max(counts)), opacity="sigmoid",
            shade=True, name="bubble_density", show_scalar_bar=False)
        self.plotter.camera = camera  # adding a volume must not move the view
        self.scene.refresh_camera(force=True)

    def _set_legend(self):
        low_label = self.r3_footer.itemAt(2).widget()
        high_label = self.r3_footer.itemAt(4).widget()
        if self.color_mode == "speed":
            self.refresh_legend()
            return
        x = np.linspace(0, 1, 300)
        if self.color_mode == "direction":
            rgb = direction_rgb(2*x-1)
            low, high = "away (deeper)", "towards probe"
        else:
            from matplotlib import colormaps
            rgb = np.rint(255*colormaps["magma"](x)[:, :3]).astype(np.uint8)
            low, high = "low", "high track density"
        image = np.ascontiguousarray(np.tile(rgb[None, :, :], (10, 1, 1)))
        self.legend.setPixmap(QPixmap.fromImage(QImage(image.data, 300, 10, 900, QImage.Format.Format_RGB888).copy()))
        low_label.setText(low)
        high_label.setText(high)
        self._meaning()

    def set_crisp(self, value: bool):
        self.crisp = value
        for batch in (self.scene.heads, self.scene.tails, self.scene.structure, self.scene.detail):
            batch.actor.mapper.SetSplatShaderCode(CRISP_SPLAT if value else None)
            batch.actor.mapper.Modified()
        self.draw()

    def set_depth_blur(self, value: bool):
        self.depth_blur = value
        self.scene.defocus = self.engine_defocus if value else 0.
        self.scene.refresh_camera(force=True)  # recomputes sizes/opacity of every layer
        self.draw()

    # --- history layer -------------------------------------------------------------------
    def set_history_visible(self, value: bool):
        self.show_history = value
        self.draw()

    def draw(self) -> bool:
        # Static layers are re-shown by the engine whenever their geometry updates; enforce the choice here.
        if getattr(self, "run_ready", False):
            for batch in (self.scene.structure, self.scene.detail):
                batch.actor.visibility = self.show_history and batch.mesh.n_points > 0
            density = self.color_mode == "density"
            observed = self.source_mode == "observed"
            self.scene.heads.actor.visibility = not density and not observed and self.scene.heads.mesh.n_points > 0
            self.scene.tails.actor.visibility = (not density and not observed and self.show_trails
                                                 and self.scene.tails.mesh.n_points > 0)
            self.obs_actors["heads"].SetVisibility(observed and not density)
            self.obs_actors["trails"].SetVisibility(observed and not density and self.show_trails)
            if self.density_actor is not None:
                self.density_actor.SetVisibility(density)
            if self.marker.GetVisibility():
                camera = self.plotter.camera
                if camera.parallel_projection:
                    scale = camera.parallel_scale
                else:
                    scale = np.linalg.norm(np.subtract(camera.position, camera.focal_point))*np.tan(np.radians(camera.view_angle/2))
                self.marker.scale = [.025*scale]*3
        return super().draw()

    # --- click a bubble ------------------------------------------------------------------
    def _inspector(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("RightPanel")
        panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        panel.setFixedWidth(280)
        v = QVBoxLayout(panel)
        v.setContentsMargins(16, 12, 16, 16)
        v.addWidget(_section("Bubble"))
        self.inspect_hint = _hint("Click a moving bubble to see its details. It stays marked while it moves.")
        v.addWidget(self.inspect_hint)
        self.inspect_rows, self.inspect_names = {}, {}
        for key in ("Particle", "Speed", "Direction", "Position (mm)", "Along path", "Age", "Guide path", "Source track",
                    "Track rows", "Track time", "Track speed"):
            name = QLabel(key)
            name.setProperty("role", "key")
            self.inspect_names[key] = name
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
        v.addWidget(_hint("Observed bubbles: each dot is a detection from the MAT file, exactly as recorded. "
                          "Flow animation: synthetic particles on track segments."))
        v.addStretch(1)
        self._show_selection()
        return panel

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
        if hit is None:
            self.select(None)
            self.inspect_hint.setText("No moving bubble under the cursor. Click directly on a bright dot "
                                      "(zooming in helps).")
        else:
            self.select(hit)

    def _bubble_at(self, x: int, y: int, tolerance_px: float = 14.) -> int | None:
        """Instance id of the visible moving bubble nearest the click (nearest to the camera on ties)."""
        if self.source_mode == "observed":
            if self._obs is None or len(self._obs.tracks) == 0:
                return None
            xyz, ids, visible = self._obs.xyz, self._obs.tracks, np.ones(len(self._obs.tracks), bool)
        else:
            frame = self._display_frame()
            slots = getattr(self.scene, "displayed_slot_indices", None)
            if slots is None or len(slots) == 0:
                return None
            xyz, ids = frame.positions_mm[slots], frame.instance_ids[slots]
            data = self.scene.heads.mesh.point_data
            rgba = data["display_rgba"] if "display_rgba" in data.keys() else None
            visible = np.asarray(rgba)[:, 3] > 0 if rgba is not None and len(rgba) == len(slots) else np.ones(len(slots), bool)
        renderer = self.plotter.renderer
        width, height = renderer.GetSize()
        ox, oy = renderer.GetOrigin()
        matrix = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), -1, 1)
        m = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        clip = np.c_[xyz, np.ones(len(xyz))]@m.T
        ndc = clip[:, :3]/clip[:, 3:4]
        px = np.c_[ox+(ndc[:, 0]+1)*width/2, oy+(ndc[:, 1]+1)*height/2]
        distance = np.hypot(px[:, 0]-x, px[:, 1]-y)
        near = np.flatnonzero(visible & (distance <= tolerance_px) & (np.abs(ndc[:, 2]) <= 1))
        if len(near) == 0:
            return None
        best = near[np.lexsort((ndc[near, 2], np.round(distance[near]/4)))[0]]
        return int(ids[best])

    def select(self, instance_id: int | None):
        self.selected_id = instance_id
        self._show_selection()
        self.draw()

    def _show_selection(self):
        if self.source_mode == "observed":
            return self._show_observed_selection()
        names = dict(zip(self.inspect_rows, ("Particle", "Speed", "Direction", "Position (mm)", "Along path", "Age",
                                             "Guide path", "Source track", "Track rows", "Track time", "Track speed")))
        for key, label in names.items():
            self.inspect_names[key].setText(label)
        rows = self.inspect_rows
        frame = self._display_frame()
        hit = np.flatnonzero(frame.instance_ids == self.selected_id) if self.selected_id is not None else []
        if len(hit) == 0:
            if self.selected_id is not None:
                if np.any(self.current.frame.instance_ids == self.selected_id):
                    text = "That bubble is hidden at this amount of bubbles."
                else:
                    text = "That bubble reached the end of its path. Click another one."
                self.inspect_hint.setText(text)
            else:
                self.inspect_hint.setText("Click a moving bubble to see its details. It stays marked while it moves.")
            for value in rows.values():
                value.setText("–")
            self.marker.SetVisibility(False)
            self.clear_button.setEnabled(False)
            return
        i = int(hit[0])
        path = int(frame.path_indices[i])
        xyz = frame.positions_mm[i]
        source = self.sources.get(path, {})
        rows["Particle"].setText(f"Synthetic particle #{self.selected_id}")
        rows["Speed"].setText(f"{float(frame.representative_speed_mm_s[i]):.2f} mm/s (track mean)")
        d = float(direction_values(frame.tangents[i:i+1])[0])
        rows["Direction"].setText(("towards the probe" if d > .05 else "away from the probe (deeper)" if d < -.05
                                   else "across the probe axis") + f"  ({d:+.2f})")
        rows["Position (mm)"].setText(f"x {xyz[0]:.3f}   y {xyz[1]:.3f}   z {xyz[2]:.3f}")
        length = source.get("length_mm")
        rows["Along path"].setText(f"{float(frame.arc_mm[i]):.3f} mm" + (f" of {length:.3f} mm" if length else ""))
        rows["Age"].setText(f"{float(frame.age_sim_s[i])*1000:.1f} ms (simulation time)")
        rows["Guide path"].setText(f"#{path}")
        if source:
            rows["Source track"].setText(f"{source.get('source_member', '')} · cell {source.get('cell_index_matlab')}")
            rows["Track rows"].setText(f"{source['row_first_zero_based']}–{source['row_last_zero_based']} ({source['samples']} samples)")
            rows["Track time"].setText(f"{source['t_data_start_s']:.4f}–{source['t_data_end_s']:.4f} s")
            rows["Track speed"].setText(f"{source['V_total_representative_mm_s']:.2f} mm/s (length / duration)")
        else:
            for key in ("Source track", "Track rows", "Track time", "Track speed"):
                rows[key].setText("not available")
        self.inspect_hint.setText("Selected. Drag to rotate; the ring follows the bubble.")
        self.marker.position = xyz
        self.marker.SetVisibility(True)
        self.clear_button.setEnabled(True)

    def _show_observed_selection(self):
        rows, names = self.inspect_rows, self.inspect_names
        labels = {"Particle": "Observed bubble", "Speed": "Speed", "Direction": "Direction (from previous detection)",
                  "Position (mm)": "Detected at (mm)", "Along path": "Detection", "Age": "Time",
                  "Guide path": "Processing", "Source track": "Source track", "Track rows": "MAT row",
                  "Track time": "Track time", "Track speed": "Track speed"}
        for key, label in labels.items():
            names[key].setText(label)
        f, o = self._obs, self.observed
        hit = np.flatnonzero(f.tracks == self.selected_id) if (f is not None and self.selected_id is not None) else []
        if len(hit) == 0:
            self.inspect_hint.setText("That bubble has no more detections (its track ended). Click another one."
                                      if self.selected_id is not None else
                                      "Click a bubble to see its details. It stays marked while it moves.")
            for value in rows.values():
                value.setText("–")
            self.marker.SetVisibility(False)
            self.clear_button.setEnabled(False)
            return
        i = int(hit[0])
        n, row = int(f.tracks[i]), int(f.rows[i])
        track = o.tracks[n]
        first, count = int(o.offsets[n]), int(o.offsets[n+1]-o.offsets[n])
        speed = o.mean_speed_mm_s[n]
        d = float(direction_values(o.local_direction(np.array([row])))[0])
        xyz = o.xyz[row]
        rows["Particle"].setText(f"track {track.track_id}")
        rows["Speed"].setText("seen once (no speed)" if np.isnan(speed) else f"{speed:.2f} mm/s (track length ÷ duration)")
        rows["Direction"].setText(("towards the probe" if d > .05 else "away from the probe (deeper)" if d < -.05
                                   else "across the probe axis") + f"  ({d:+.2f})")
        rows["Position (mm)"].setText(f"x {xyz[0]:.4f}   y {xyz[1]:.4f}   z {xyz[2]:.4f}")
        rows["Along path"].setText(f"{row-first+1} of {count}")
        rows["Age"].setText(f"detected at {o.time_s[row]*1000:.3f} ms · "
                            f"{(o.time_s[row]-o.first[n])*1000:.2f} ms after its first detection")
        rows["Guide path"].setText("none: original detection, unprocessed")
        rows["Source track"].setText(f"{Path(track.source_file).name} · cell {track.cell_index}")
        rows["Track rows"].setText(f"row {int(o.source_rows[row])} of this cell")
        rows["Track time"].setText(f"{o.first[n]*1000:.3f}–{o.last[n]*1000:.3f} ms")
        rows["Track speed"].setText("–" if np.isnan(speed) else f"{speed:.2f} mm/s")
        self.inspect_hint.setText("Selected. The ring jumps from detection to detection, as recorded.")
        self.marker.position = xyz
        self.marker.SetVisibility(True)
        self.clear_button.setEnabled(True)

    def _loaded(self, result):
        super()._loaded(result)
        if self.run_ready and self.selected_id is not None:
            self._show_selection()
            self.draw()

    def update_depth_labels(self):
        super().update_depth_labels()
        if not self.run_ready:
            return
        p = self.scene.depth_controller.parameters
        depth = self.scene.camera_depth
        window = self.scene.depth_controller.physical_window(depth)
        self.depth_note.setText(f"Data depth {depth.minimum_mm:.2f}–{depth.maximum_mm:.2f} mm · slab "
                                f"{window['slab_bounds_mm'][0]:.2f}–{window['slab_bounds_mm'][1]:.2f} mm · follows the camera")
        for key, (_slider, _spin, label) in self.depth_widgets.items():
            label.setText({"focus": "Slab centre", "thickness": "Thickness", "feather": "Soft edge"}[key]+f"  {100*getattr(p, key):.1f}%")
        self.background_label.setText(f"Outside the slab  {100*p.background_opacity:.0f}%")
        for key, widget in self.mode_boxes.items():
            widget.setVisible(key == p.mode)
        self.mode_hint.setText(next(h for k, _t, h in MODES if k == p.mode))
        for button in self.mode_group.buttons():
            if button.property("mode") == p.mode and not button.isChecked():
                button.blockSignals(True)
                button.setChecked(True)
                button.blockSignals(False)

    def refresh_legend(self):
        super().refresh_legend()
        self._meaning()

    def _meaning(self):
        colour = {"speed": "Colour: track-mean speed (fixed scale)",
                  "direction": "Colour: flow direction along depth (amber towards the probe, blue away)",
                  "density": "Volume: track density"}[self.color_mode]
        self.meaning.setText(colour+" · Observed = MAT detections as recorded; Flow animation = synthetic · "
                             "Drag to rotate, scroll to zoom, click a bubble to inspect")

    def _sync_controls(self):
        super()._sync_controls()
        if not self.run_ready:
            return
        if self.source_mode == "observed" and self.observed is not None:
            self._offset_text()
        playing = self.controller.status_snapshot().is_playing
        self.play_button.setText("❚❚" if playing else "▶")
        if not self.last_error:
            coverage = self.scene.coverage
            static = sum(coverage[k]["positive_byte_alpha"] for k in ("structure", "detail")) if coverage else 0
            heads = coverage["head"] if coverage else {"positive_byte_alpha": 0, "total": self.scene.heads.mesh.n_points}
            self.info.setText(f"Visible history points {static:,}/{len(self.scene.static_xyz):,} · "
                              f"moving particles {heads['positive_byte_alpha']:,}/{heads['total']:,}")
