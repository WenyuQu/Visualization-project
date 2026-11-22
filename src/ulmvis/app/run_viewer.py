"""Viewer for a launcher run: controls on the left, 3D view in the middle, timeline below.

Everything shown is the group's methods:
- vessels: Rongxi's reconstruction (``tubular_vessels.vtp``);
- moving bubbles: Jerry's fitted-flow model (``ulmvis.fittedflow``), generated inside the tubes;
- look, speed colours and film: Rongxi's Reference V1 (``rendering/refrence_v1``, run unchanged)
  on Jerry's release look; direction colours: Jerry's ``direction`` palette;
- observed bubbles: the MAT detections as recorded (no method applied).
The ULMvis playback window only provides the clock, timeline and window; its own track
animation is not shown. The 3D widget is never re-parented (that can lose the OpenGL context).
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QDoubleSpinBox, QFileDialog, QGridLayout,
                               QHBoxLayout, QLabel, QPushButton, QRadioButton, QScrollArea, QSlider,
                               QVBoxLayout, QWidget)

from ulmvis.flow.observed import ObservedTracks
from ulmvis.fittedflow import reference_style
from ulmvis.fittedflow.coloring import CONFIG as RELEASE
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
                 dataset: Path | None = None,
                 vessel_note: str = "", centrelines: Path | None = None, fitted_inputs: Path | None = None,
                 reference_inputs: Path | None = None):
        self.vessel_note = vessel_note
        self.run_ready = False  # the base class calls our overrides before the new panel exists
        self.show_history = False
        self.depth_blur = False  # the engine's lens-style defocus; off = sharp bubbles at every zoom
        self.crisp = True  # solid dots instead of soft Gaussian splats
        self.color_mode = "speed"  # speed (Rongxi) | direction (Jerry)
        self.selected_id: int | None = None
        self.observed = None  # every detection of the bubble MAT file, unprocessed
        if dataset is not None and (Path(dataset)/"manifest.json").is_file():
            from ulmvis.data.dataset import load_dataset
            self.observed = ObservedTracks(load_dataset(Path(dataset)))
        # Jerry's fitted-flow model: bubbles generated inside the tubes, with this run's own fit
        # (start-window stage *Fitted flow*) or his shared file for the reference set; built on first use.
        from ulmvis.fittedflow.live import matches
        self.fitted_inputs = Path(fitted_inputs) if fitted_inputs is not None else None
        self.fitted_ok = bool(self.fitted_inputs and centrelines and matches(self.fitted_inputs, Path(centrelines)))
        # Rongxi's film uses his fixed close-up camera, which belongs to the reference reconstruction.
        self.reference_data = bool(reference_inputs and centrelines and matches(Path(reference_inputs), Path(centrelines)))
        self.fitted = None
        self._fit_arrays = None
        self.source_mode = "fitted" if self.fitted_ok else "observed"
        self.obs_offset = 0.
        self._obs = None
        self._obs_t = None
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
        # Rongxi's Reference V1 method: native sphere bubbles, release lights and background,
        # blue/cyan/gold/orange speed colours, explicit focus with close-up-only blur.
        from ulmvis.rendering.reference_bubbles import ReferenceBubbles, apply_release_lights
        self.ref = ReferenceBubbles(self.plotter)
        apply_release_lights(self.plotter)
        # The vessel layer was tuned for one headlight (intensity 1). Rongxi's three camera
        # lights give a surface facing the camera about 3.9x that (key 4.0·0.71 + fill
        # 1.5·0.69; the rim light is behind), so scale its diffuse/specular down to match.
        prop = self.vessel_actor.prop
        prop.diffuse, prop.specular = .75/3.9, .1/3.9
        self.plotter.set_background(RELEASE["background"])
        self._dof_disk = None
        self._ref_ids = np.zeros(0, np.int64)
        pv.global_theme.allow_empty_mesh = True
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
        self._shown = None
        raw_display = self.scene.display

        clock0 = float(self.cache.data_times_s[0])

        def display(snapshot):
            # The engine's own frame only advances the clock; its track animation stays hidden.
            if snapshot is not self._shown:
                self._shown = snapshot
                if self.observed is not None:
                    self._obs_t = self.observed.time_for(snapshot.frame.t_sim_s-clock0, self.obs_offset)
            result = raw_display(self._shown)
            if self.source_mode == "observed":
                self._update_observed()
            elif self.source_mode == "fitted":
                self._update_fitted(snapshot.frame.t_sim_s-clock0)
            self._update_reference()
            return result
        self.scene.display = display
        self.scene.display(self.current)  # first frame in the chosen source
        self._rebuild_layout(run_name)
        self.setStyleSheet(STYLE)  # after the property-tagged widgets exist
        self.run_ready = True
        self.mode_box.setCurrentIndex(self.mode_box.findData("A"))  # Original space: no depth effect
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

        v.addWidget(_section("Bubbles"))
        self.bubble_group = QButtonGroup(self)
        from ulmvis.fittedflow.live import DENSITY
        fitted_title = f"Fitted flow inside the vessels (Jerry's model)  ·  ≈{DENSITY:,}"
        options = [("fitted", fitted_title if self.fitted_ok else fitted_title+"  (run the Fitted flow stage)",
                    self.fitted_ok),
                   ("observed", "Observed bubbles (original data)"
                    + (f"  ·  avg {self.observed.mean_at_once():,.0f}" if self.observed is not None else ""),
                    self.observed is not None)]
        for source, title, available in options:
            button = QRadioButton(title)
            button.setProperty("role", "mode")
            button.setProperty("source", source)
            button.setEnabled(available)
            button.setChecked(source == self.source_mode)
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

        v.addWidget(_section("Colour"))
        self.color_group = QButtonGroup(self)
        self.color_buttons = {}
        for key, title in (("speed", "Speed (Rongxi's Reference V1)"), ("direction", "Direction (Jerry's)")):
            button = QRadioButton(title)
            button.setProperty("role", "mode")
            button.setProperty("color", key)
            button.setChecked(key == self.color_mode)
            self.color_group.addButton(button)
            self.color_buttons[key] = button
            v.addWidget(button)
        self.color_group.buttonToggled.connect(self._color_clicked)
        self.color_hint = _hint()
        v.addWidget(self.color_hint)
        self._update_source_widgets()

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
        self.film_button = QPushButton("Export film (Rongxi's Reference V1)")
        self.film_button.setToolTip("His 8 s shot: overview → push-in → his close-up, 500,000 bubbles, 720p30. "
                                    "His camera belongs to the 15-file reference reconstruction.")
        self.film_button.clicked.connect(self.export_film)
        self.film_button.setEnabled(self.fitted_ok and self.reference_data)
        v.addWidget(self.film_button)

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
                          + f"{self.vessel_mesh.n_cells:,} triangles · display surface, not a measured lumen"))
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
        source = button.property("source")
        if source != self.source_mode:
            self.selected_id = None  # identities differ between the two sources
        self.source_mode = source
        if source == "observed" and self.color_mode == "direction":
            self.color_buttons["speed"].setChecked(True)  # Jerry's direction is per fitted vessel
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
        if not hasattr(self, "color_hint"):
            return
        observed = self.source_mode == "observed"
        self.offset_row.setVisible(observed)
        self.color_buttons["direction"].setEnabled(self.source_mode == "fitted")
        if self.source_mode == "fitted":
            self.source_hint.setText(
                "Jerry's fitted-flow model (the method in his FittedFlow release and Rongxi's Reference V1). "
                "Bubbles are generated inside each reconstructed tube and move at the Poiseuille speed of their "
                "place in the cross-section, using speeds fitted from this run's tracks with Jerry's fit. "
                f"{self._fit_text()}Synthetic display density, not a measured bubble count.")
        elif not self.fitted_ok:
            self.source_hint.setText(
                "Jerry's fitted speeds for this run are missing: open the run in the start window and "
                "continue it to run the *Fitted flow* stage. " + self._observed_text())
        else:
            self.source_hint.setText(self._observed_text())
        if observed:
            self._offset_text()
        self._color_hint()

    def _fit_text(self) -> str:
        try:
            with np.load(self.fitted_inputs/"fit_input.npz") as f:
                peak = f["fitted_peak"]
            return (f"{int(np.isfinite(peak).sum()):,} of {len(peak):,} vessel segments have a fitted speed "
                    "(at least 12 tracks); the others get no bubbles. ")
        except (OSError, KeyError, ValueError):
            return ""

    def _observed_text(self) -> str:
        o = self.observed
        if o is None:
            return ""
        return (f"Every detection in the bubble file: {o.detections:,} detections in {len(o.tracks):,} tracks over "
                f"{o.span*1000:,.0f} ms. Each bubble is drawn exactly where and when it was detected; nothing is "
                f"interpolated or added. Played {1/self.cache.config['simulation_rate']:.0f}× slower than real time.")

    def _offset_text(self):
        o = self.observed
        now = (self._obs_t-o.t0) if self._obs_t is not None else self.obs_offset
        live = len(self._obs.tracks) if self._obs is not None else 0
        self.offset_label.setText(f"Start point in the recording: {self.obs_offset*1000:,.0f} ms\n"
                                  f"Now showing {now*1000:,.1f} of {o.span*1000:,.0f} ms\n"
                                  f"Bubbles detected right now: {live:,} (average {o.mean_at_once():,.0f})")

    # --- observed bubbles ----------------------------------------------------------------
    def _update_observed(self):
        if self.observed is None or self._obs_t is None:
            return
        self._obs = self.observed.frame(self._obs_t)

    # --- colour --------------------------------------------------------------------------
    def _color_clicked(self, button, checked):
        if not checked:
            return
        self.color_mode = button.property("color")
        self._color_hint()
        self._set_legend()
        self._redisplay()

    def _color_hint(self):
        if self.color_mode == "direction":
            text = ("Jerry's direction palette: one colour per vessel from its fitted flow against his fixed world "
                    "reference (−Z; the probe pose is not registered): red towards, blue away, grey across.")
        elif self.source_mode == "fitted":
            text = "Rongxi's Reference V1 colours of Jerry's cross-section speed (fixed 0–60 mm/s)."
        else:
            text = "Rongxi's Reference V1 palette on each recorded track's average speed (fixed 0–60 mm/s)."
        self.color_hint.setText(text)

    def _set_legend(self):
        low_label = self.r3_footer.itemAt(2).widget()
        high_label = self.r3_footer.itemAt(4).widget()
        x = np.linspace(0, 1, 300)
        if self.color_mode == "speed":
            hi = float(reference_style.SETTINGS["speed_range_mm_s"][1])
            rgb = reference_style.speed_rgb8(x*hi)
            low, high = "0 mm/s", f"{hi:.0f}+ mm/s (Reference V1)"
        else:  # Jerry's three direction colours
            keys = np.where(x < 1/3, 0, np.where(x < 2/3, 1, 2))
            table = np.rint(255*np.array([RELEASE["blue_srgb"], RELEASE["neutral_srgb"], RELEASE["red_srgb"]])).astype(np.uint8)
            rgb = table[keys]
            low, high = "away (blue)", "towards −Z (red)"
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
            self.scene.heads.actor.visibility = False  # the engine's track animation is not shown
            self.scene.tails.actor.visibility = False
            self.ref.actor.SetVisibility(self.ref.cloud.n_points > 0 and len(self._ref_ids) > 0)
            self._apply_reference_focus()
            if self.marker.GetVisibility():
                camera = self.plotter.camera
                if camera.parallel_projection:
                    scale = camera.parallel_scale
                else:
                    scale = np.linalg.norm(np.subtract(camera.position, camera.focal_point))*np.tan(np.radians(camera.view_angle/2))
                self.marker.scale = [.025*scale]*3
        return super().draw()

    # --- Rongxi's Reference V1 rendering ---------------------------------------------------
    def _update_reference(self):
        """Draw the shown bubbles with Rongxi's Reference V1 spheres."""
        if not hasattr(self, "ref"):
            return
        from ulmvis.rendering.reference_bubbles import display_radii
        if self.source_mode == "fitted":
            a = self._fit_arrays
            if a is None:
                return
            self._ref_ids = np.asarray(a["ids"])
            # Rongxi's display_arrays (section-speed colour, release radii) or Jerry's direction palette
            self.ref.update(a["xyz"], a["direction_rgb"] if self.color_mode == "direction" else a["rgb"], a["radius"])
            return
        f = self._obs
        if f is None:
            self._ref_ids = np.zeros(0, np.int64)
            self.ref.update(np.zeros((0, 3)), np.zeros((0, 3), np.uint8), np.zeros(0))
            return
        self._ref_ids = np.asarray(f.tracks)
        self.ref.update(f.xyz, reference_style.speed_rgb8(self.observed.mean_speed_mm_s[f.tracks]), display_radii(f.tracks))

    def _apply_reference_focus(self, disk: float | None = None):
        """Live view sharp, as in Rongxi's scene (DOF off); the film uses his focus schedule."""
        from ulmvis.rendering.reference_bubbles import apply_focus
        if disk is None:
            disk = getattr(self, "_film_disk", None)
        if disk is None:
            disk = 0.
        if disk != self._dof_disk or disk > 0:
            apply_focus(self.plotter, disk)
            self._dof_disk = disk

    def export_film(self):
        """Rongxi's make_movie: 500,000 of Jerry's bubbles, his camera_path, 240 frames at 30 fps."""
        from PySide6.QtWidgets import QMessageBox, QProgressDialog
        if not (self.fitted_ok and self.reference_data):
            return
        try:
            import imageio.v2 as imageio
        except ImportError:
            QMessageBox.warning(self, "Export film", "Video export needs the video extra: pip install -e \".[video]\"")
            return
        from ulmvis.fittedflow.live import sampler
        was_playing = self.controller.status_snapshot().is_playing
        if was_playing:
            self.toggle_play()
        camera = self.plotter.camera
        saved = (camera.position, camera.focal_point, camera.up, camera.view_angle, camera.parallel_projection)
        camera.parallel_projection = False
        frames, fps = 240, 30  # his defaults
        out = self.session/"film_reference_v1"
        out.mkdir(parents=True, exist_ok=True)
        movie = out/"FittedFlow_Reference_V1_720p30.mp4"
        progress = QProgressDialog("Preparing 500,000 bubbles…", "Cancel", 0, frames, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.show()
        QApplication.processEvents()
        source = sampler(self.fitted_inputs, 500000)  # his make_movie: DenseSampler(500000)
        writer = imageio.get_writer(str(movie), fps=fps, codec="libx264", quality=None, macro_block_size=2,
                                    ffmpeg_params=["-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        rongxi = reference_style.rongxi
        try:
            for i in range(frames):
                if progress.wasCanceled():
                    break
                t = .04+i/fps*reference_style.SETTINGS["model_seconds_per_video_second"]  # as in make_movie
                state = source.sample(t)
                xyz = state.frame()[0]
                rgb, radii, _section = rongxi.display_arrays(state, "reference")
                self._ref_ids = np.asarray(state.ids)
                self.ref.update(xyz, rgb, radii)
                pose = reference_style.camera_path(camera, i/max(1, frames-1), state.source_xyz)
                self._film_disk = pose["focal_disk"]
                self.scene.refresh_camera(force=True)
                self.draw()
                self.plotter.render()
                image = self.plotter.screenshot(return_img=True)
                h, w = image.shape[:2]
                writer.append_data(np.ascontiguousarray(image[:h-h % 2, :w-w % 2]))
                progress.setLabelText(f"Rendering film… frame {i+1} of {frames}")
                progress.setValue(i+1)
                QApplication.processEvents()
        finally:
            writer.close()
            progress.close()
            self._film_disk = None
            camera.position, camera.focal_point, camera.up, camera.view_angle = saved[:4]
            camera.parallel_projection = saved[4]
            self.scene.refresh_camera(force=True)
            self._shown = None
            self.scene.display(self.current)
            self.draw()
            if was_playing:
                self.toggle_play()
        QMessageBox.information(self, "Export film", f"Saved {movie}")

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
        v.addWidget(_hint("Fitted flow: Jerry's synthetic bubbles inside the vessels. "
                          "Observed bubbles: each dot is a detection from the MAT file, exactly as recorded."))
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
        if self.source_mode == "fitted":
            if self._fit_arrays is None or len(self._fit_arrays["ids"]) == 0:
                return None
            xyz, ids = self._fit_arrays["xyz"], self._fit_arrays["ids"]
            visible = np.ones(len(ids), bool)
        else:
            if self._obs is None or len(self._obs.tracks) == 0:
                return None
            xyz, ids, visible = self._obs.xyz, self._obs.tracks, np.ones(len(self._obs.tracks), bool)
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
        if self.source_mode == "fitted":
            return self._show_fitted_selection()
        return self._show_observed_selection()

    def _update_fitted(self, time_s: float):
        if self.fitted is None:
            from ulmvis.fittedflow.live import LiveFittedFlow
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self.fitted = LiveFittedFlow(self.fitted_inputs)
            finally:
                QApplication.restoreOverrideCursor()
        if self.fitted.state is not None and abs(self.fitted.state.t-max(0., time_s)) < 1e-12 and self._fit_arrays is not None:
            return  # same moment redrawn
        self.fitted.at(time_s)
        self._fit_arrays = self.fitted.arrays()

    def _show_fitted_selection(self):
        rows, names = self.inspect_rows, self.inspect_names
        labels = {"Particle": "Fitted-flow bubble", "Speed": "Speed (Poiseuille, its own)", "Direction": "Section speed",
                  "Position (mm)": "Position (mm)", "Along path": "Vessel segment", "Age": "Place in cross-section",
                  "Guide path": "Tube radius here", "Source track": "Model", "Track rows": "Geometry",
                  "Track time": "Model time", "Track speed": "Colour"}
        for key, label in labels.items():
            names[key].setText(label)
        a = self._fit_arrays
        hit = np.flatnonzero(a["ids"] == self.selected_id) if (a is not None and self.selected_id is not None) else []
        if len(hit) == 0:
            self.inspect_hint.setText("That bubble left its vessel segment. Click another one."
                                      if self.selected_id is not None else
                                      "Click a bubble to see its details. It stays marked while it moves.")
            for value in rows.values():
                value.setText("–")
            self.marker.SetVisibility(False)
            self.clear_button.setEnabled(False)
            return
        i = int(hit[0])
        state = self.fitted.state
        r = float(a["tube_radius"][i])
        speed = float(2*state.absq[a["edge"][i]]/(np.pi*r*r)*(1-a["rho"][i]**2))
        xyz = a["xyz"][i]
        rows["Particle"].setText(f"id {int(a['ids'][i])}")
        rows["Speed"].setText(f"{speed:.2f} mm/s")
        rows["Direction"].setText(f"{a['section'][i]:.2f} mm/s (cross-section centre)")
        rows["Position (mm)"].setText(f"x {xyz[0]:.4f}   y {xyz[1]:.4f}   z {xyz[2]:.4f}")
        rows["Along path"].setText(f"{int(a['edge'][i])}")
        rows["Age"].setText(f"{a['rho'][i]*100:.0f} % of the way from centre to wall")
        rows["Guide path"].setText(f"{r*1000:.1f} µm")
        rows["Source track"].setText("Jerry's fitted flow (R1, 30k density)")
        rows["Track rows"].setText("Rongxi's tubes of this run (identical)")
        rows["Track time"].setText(f"{state.t*1000:.2f} ms")
        rows["Track speed"].setText("Jerry's direction palette" if self.color_mode == "direction"
                                    else "Rongxi's Reference V1 palette")
        self.inspect_hint.setText("Selected. It stays inside its tube.")
        self.marker.position = xyz
        self.marker.SetVisibility(True)
        self.clear_button.setEnabled(True)

    def _show_observed_selection(self):
        rows, names = self.inspect_rows, self.inspect_names
        labels = {"Particle": "Observed bubble", "Speed": "Speed", "Direction": "Direction",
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
        xyz = o.xyz[row]
        rows["Particle"].setText(f"track {track.track_id}")
        rows["Speed"].setText("seen once (no speed)" if np.isnan(speed) else f"{speed:.2f} mm/s (track length ÷ duration)")
        rows["Direction"].setText("–")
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
        super().update_depth_labels()  # depth controls are hidden; the viewer stays in Original space

    def refresh_legend(self):
        super().refresh_legend()
        if getattr(self, "run_ready", False):
            self._set_legend()  # Rongxi's speed / Jerry's direction legend replaces the engine's
        else:
            self._meaning()

    def _meaning(self):
        colour = {"speed": "Colour: speed, Rongxi's Reference V1 palette (0–60 mm/s)",
                  "direction": "Colour: Jerry's vessel flow direction (red towards −Z, blue away)"}[self.color_mode]
        self.meaning.setText(colour+" · Fitted flow = Jerry's model; Observed = MAT detections as recorded · "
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
            self.info.setText(f"Bubbles shown {len(self._ref_ids):,}")
