"""Main window: puts the panels around the 3D view and wires them together."""

from __future__ import annotations

import numpy as np
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QVBoxLayout, QWidget)

from viewer.data import (Dataset, DatasetError, bubble_info, load_dataset,
                         nearest_bubble)
from viewer.render import SceneRenderer, ViewSettings

from .control_panel import ControlPanel
from .inspector_panel import InspectorPanel
from .timeline import TimelineBar


class MainWindow(QMainWindow):
    def __init__(self, dataset: Dataset):
        super().__init__()
        self.resize(1440, 900)

        self.controls = ControlPanel()
        self.inspector = InspectorPanel()
        self.timeline = TimelineBar()
        self.plotter = QtInteractor(self)
        self.scene = SceneRenderer(self.plotter)
        self.view = ViewSettings(mode=self.controls.mode(),
                                 speed_range=self.controls.speed_range(),
                                 layers=self.controls.layers(),
                                 persistence=self.controls.persistence())

        for panel in (self.controls, self.inspector):
            panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        viewport = QWidget()
        viewport_layout = QVBoxLayout(viewport)
        viewport_layout.setContentsMargins(12, 12, 12, 12)
        viewport_layout.addWidget(self.plotter.interactor)

        middle = QHBoxLayout()
        middle.setSpacing(0)
        middle.addWidget(self.controls)
        middle.addWidget(viewport, stretch=1)
        middle.addWidget(self.inspector)

        root = QVBoxLayout()
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_header())
        root.addLayout(middle, stretch=1)
        root.addWidget(self.timeline)
        container = QWidget()
        container.setObjectName("Root")
        container.setLayout(root)
        self.setCentralWidget(container)

        self.controls.mode_changed.connect(self._on_mode)
        self.controls.level_changed.connect(self.inspector.set_level)
        self.controls.layers_changed.connect(self._on_layers)
        self.controls.speed_range_changed.connect(self._on_speed_range)
        self.controls.persistence_changed.connect(self._on_persistence)
        self.timeline.frame_changed.connect(lambda _f: self._redraw())
        self.plotter.enable_point_picking(callback=self._on_pick, left_clicking=True,
                                          show_message=False, show_point=False)

        self.set_dataset(dataset)

    # ------------------------------------------------------------ setup
    def _build_header(self) -> QWidget:
        header = QWidget()
        header.setObjectName("Header")
        header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QHBoxLayout(header)
        layout.setContentsMargins(20, 10, 20, 10)
        layout.setSpacing(14)

        name = QLabel("Bubble Flow Viewer")
        name.setObjectName("AppName")
        self._dataset_label = QLabel()
        self._dataset_label.setObjectName("DatasetName")
        self._demo_pill = QLabel("Demo data")
        self._demo_pill.setObjectName("Pill")

        open_button = QPushButton("Open data")
        open_button.clicked.connect(self.open_file)
        shot_button = QPushButton("Save screenshot")
        shot_button.clicked.connect(self.save_screenshot)

        for w in (name, self._dataset_label, self._demo_pill):
            layout.addWidget(w)
        layout.addStretch(1)
        layout.addWidget(open_button)
        layout.addWidget(shot_button)

        # keyboard shortcuts work without a menu bar
        open_action = QAction(self, shortcut=QKeySequence.StandardKey.Open, triggered=self.open_file)
        self.addAction(open_action)
        return header

    def set_dataset(self, ds: Dataset) -> None:
        self.dataset = ds
        self.setWindowTitle(f"Bubble Flow Viewer · {ds.name}")
        duration = ds.n_frames / ds.frame_rate
        n_tracks = len(np.unique(ds.track_ids))
        self._dataset_label.setText(f"{ds.name} · {n_tracks:,} tracks · "
                                    f"{ds.n_bubbles:,} detections · {duration:.2f} s")
        self._demo_pill.setVisible(ds.name == "Demo data")
        # colour range: 0 to the 98th percentile, so a few fast outliers don't wash it out
        top = float(np.percentile(ds.speed, 98)) or 1.0
        self.controls.set_speed_range(0.0, round(top, 3))
        self.view.speed_range = (0.0, round(top, 3))
        self.scene.set_dataset(ds)
        self.inspector.show_bubble(None)
        self.timeline.set_range(ds.n_frames, ds.frame_rate)
        self._redraw(reset_camera=True)

    # ------------------------------------------------------------ actions
    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open bubble data", "",
                                              "Bubble data (*.npz *.mat)")
        if not path:
            return
        try:
            self.set_dataset(load_dataset(path))
        except DatasetError as exc:
            QMessageBox.warning(self, "Could not open file", str(exc))

    def save_screenshot(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save screenshot", "view.png",
                                              "PNG image (*.png)")
        if path:
            self.plotter.screenshot(path)

    # ------------------------------------------------------------ handlers
    def _on_mode(self, mode: str) -> None:
        self.view.mode = mode
        self._redraw()

    def _on_layers(self, layers) -> None:
        self.view.layers = layers
        self._redraw()

    def _on_speed_range(self, lo: float, hi: float) -> None:
        self.view.speed_range = (lo, hi)
        self._redraw()

    def _on_persistence(self, fraction: float) -> None:
        self.view.persistence = fraction
        self._redraw()

    def _on_pick(self, point) -> None:
        if point is None:
            return
        index = nearest_bubble(self.dataset, point, self.scene.shown_indices)
        if index is None:
            return
        self.inspector.show_bubble(bubble_info(self.dataset, index))
        self.scene.highlight(self.dataset.positions[index])

    def _redraw(self, reset_camera: bool = False) -> None:
        self.scene.update(self.timeline.frame(), self.view, reset_camera=reset_camera)
