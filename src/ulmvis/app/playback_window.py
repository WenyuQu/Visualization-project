"""Playback shell with injected scene assets; numerical processing stays offline."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import json
import numpy as np

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                              QPushButton, QComboBox, QSlider, QLabel)

from .playback import PlaybackController
from .frame_loader import FrameLoader
from ulmvis.common.io import frame_hash
from ulmvis.common.io import write_json
from ulmvis.data.display import Snapshot
from ulmvis.data.scene_assets import SceneAssets
from ulmvis.rendering.scene import DepthScene


class PlaybackWindow(QMainWindow):
    """Four persistent point actors, bounded cache worker, frozen pause/seek."""

    def __init__(self, assets: SceneAssets, *, mode: str = "A", session: Path, initial_frame: int = 225):
        super().__init__()
        self.closed = False
        self.cache = assets.cache
        initial = min(initial_frame, len(self.cache.data_times_s)-1)
        # Validate the initial payload before starting a worker or OpenGL scene.
        self.current_index = initial
        self.current: Snapshot = self.cache.get_frame(initial)
        self.session = session
        self.session.mkdir(exist_ok=False)
        self.started, self.render_events, self.commits = perf_counter(), 0, 0
        self.last_error: str | None = None
        self.setWindowTitle("3D/4D ULM Viewer | D8-R B / C | Full quality")
        self.resize(1800, 1120)
        self.setStyleSheet("QWidget { background:#111721; color:#dfe8f4; font-size:14px; } "
                           "QPushButton,QComboBox { padding:6px 13px; background:#243247; border:1px solid #40536e; border-radius:4px; } "
                           "QPushButton:hover { background:#344860; } QSlider { min-height:23px; }")
        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(12, 9, 12, 8)
        row = QHBoxLayout()
        title = QLabel("D8-R  ·  全清晰度对照")
        title.setStyleSheet("font-size:18px; font-weight:600;")
        row.addWidget(title)
        row.addStretch()
        self.mode_box = QComboBox()
        self.mode_box.addItem("B · Gaussian", "B")
        self.mode_box.addItem("C · 深度增强", "C")
        self.mode_box.setCurrentIndex(0 if mode == "B" else 1)
        self.view_box = QComboBox()
        self.view_box.addItem("全局", "global")
        self.view_box.addItem("局部特写", "closeup")
        self.reset_button, self.fullscreen_button = QPushButton("重置视角"), QPushButton("全屏")
        for widget in (self.mode_box, self.view_box, self.reset_button, self.fullscreen_button):
            row.addWidget(widget)
        layout.addLayout(row)
        from pyvista.plotting.themes import Theme
        from pyvistaqt import QtInteractor
        theme = Theme()
        theme.background, theme.font.color = "black", "white"
        self.plotter = QtInteractor(central, auto_update=False, off_screen=False, theme=theme, lighting="none")
        self.plotter.window_size = self.cache.config["resolution"]
        self.plotter.set_background("black")
        self.plotter.setAcceptDrops(False)
        self.plotter.enable_trackball_style()
        self.plotter.iren.clear_key_event_callbacks()
        self.plotter.iren.interactor.RemoveObservers("CharEvent")
        layout.addWidget(self.plotter, stretch=1)
        self.scene = DepthScene(self.plotter, assets)
        self.plotter.ren_win.AddObserver("EndEvent", self._render_event)
        self.controls = QHBoxLayout()
        self.play_button, self.restart_button = QPushButton("播放"), QPushButton("从头播放")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, self.cache.config["frame_count"]-1)
        self.time_label = QLabel()
        self.time_label.setMinimumWidth(185)
        self.speed_box = QComboBox()
        for speed in (.25, .5, 1., 2., 4.):
            self.speed_box.addItem(f"{speed:g}×", speed)
        self.speed_box.setCurrentIndex(2)
        for widget in (self.play_button, self.restart_button, self.slider, self.time_label, self.speed_box):
            self.controls.addWidget(widget, stretch=1 if widget is self.slider else 0)
        layout.addLayout(self.controls)
        footer = QHBoxLayout()
        self.info = QLabel("50万历史位置 · 4.5万合成粒子 · 拖动旋转 / 滚轮缩放")
        footer.addWidget(self.info)
        footer.addStretch()
        self.legend = QLabel()
        self._legend()
        low, high = self.scene.colors.limits
        footer.addWidget(QLabel(f"{low:.1f}"))
        footer.addWidget(self.legend)
        footer.addWidget(QLabel(f"{high:.1f} mm/s"))
        layout.addLayout(footer)
        self.meaning = QLabel("Track-mean V_total (mm/s) · Synthetic particle animation · t_sim / t_display = 0.02 · 原始轨迹间同步未验证")
        self.meaning.setStyleSheet("font-size:12px; color:#93a5bb;")
        layout.addWidget(self.meaning)
        self.controller = PlaybackController(self.cache.data_times_s, base_data_rate=self.cache.config["simulation_rate"])
        self.controller.seek(float(self.cache.data_times_s[initial]))
        self.controller.mark_displayed(initial, self.controller.status_snapshot().request_generation)
        self.scene.display(self.current)
        self.loader = FrameLoader(self.cache, self)
        self.loader.ready.connect(self._loaded)
        self.actor_ids = [b.ids for b in self.scene.batches]
        self.play_button.clicked.connect(self.toggle_play)
        self.restart_button.clicked.connect(self.restart)
        self.mode_box.currentIndexChanged.connect(self.change_mode)
        self.view_box.currentIndexChanged.connect(self.change_view)
        self.reset_button.clicked.connect(lambda: self.change_view())
        self.fullscreen_button.clicked.connect(self.toggle_fullscreen)
        self.slider.sliderPressed.connect(self.pause)
        self.slider.sliderMoved.connect(self.seek_index)
        self.slider.valueChanged.connect(self._slider_changed)
        self.speed_box.currentIndexChanged.connect(lambda: self.controller.set_multiplier(self.speed_box.currentData()))
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.telemetry_timer = QTimer(self)
        self.telemetry_timer.setInterval(1000)
        self.telemetry_timer.timeout.connect(self.save_state)
        self.telemetry_timer.start()
        self._sync_controls()
        self.save_state()

    def _legend(self) -> None:
        colors = self.scene.colors
        low, high = colors.limits
        rgb = np.tile(colors.rgb(np.linspace(low, high, 300))[None, :, :], (10, 1, 1)).astype(np.uint8)
        image = QImage(rgb.data, 300, 10, 900, QImage.Format.Format_RGB888).copy()
        self.legend.setPixmap(QPixmap.fromImage(image))
        self.legend.setToolTip(f"V_total representative: {low:.3f}–{high:.3f} mm/s; fixed physical scale")

    def _render_event(self, *_args) -> None:
        self.render_events += 1

    def draw(self) -> bool:
        if self.closed:
            return False
        if not self.plotter.isVisible() or not self.plotter.isValid():
            self.plotter.update()
            return False
        self.scene.draw()
        return True

    def _sync_controls(self) -> None:
        status = self.controller.status_snapshot()
        self.play_button.setText("暂停" if status.is_playing else "播放")
        if not self.slider.isSliderDown():
            self.slider.blockSignals(True)
            self.slider.setValue(self.current_index)
            self.slider.blockSignals(False)
        self.time_label.setText(f"{self.current_index/self.cache.config['fps']:.2f} / {self.cache.config['duration_display_s']:.2f} s  ·  {self.current_index+1}/{self.cache.config['frame_count']}")
        if self.last_error is None:
            self.info.setText(f"历史点 {len(self.scene.static_xyz):,} · 合成粒子 {self.scene.heads.mesh.n_points:,} · 拖动旋转 / 滚轮缩放")

    def pause(self) -> None:
        self.controller.pause()
        self.controller.seek(float(self.cache.data_times_s[self.current_index]))
        self.controller.mark_displayed(self.current_index, self.controller.status_snapshot().request_generation)
        self.loader.cancel_pending()
        self._sync_controls()

    def toggle_play(self) -> None:
        if self.controller.status_snapshot().is_playing:
            self.pause()
        else:
            if self.current_index == len(self.cache.data_times_s)-1:
                self.seek_index(0)
            self.controller.play()
            self._sync_controls()

    def restart(self) -> None:
        self.pause()
        self.seek_index(0)
        self.controller.play()

    def _slider_changed(self, index: int) -> None:
        if not self.slider.isSliderDown():
            self.pause()
            self.seek_index(index)

    def seek_index(self, index: int) -> None:
        status = self.controller.seek(float(self.cache.data_times_s[index]))
        self.loader.cancel_pending()
        self.loader.request(status.request_generation, status.requested_frame_index)

    def _loaded(self, result) -> None:
        if self.closed:
            return
        status = self.controller.status_snapshot()
        if result.generation != status.request_generation or result.frame_index != status.requested_frame_index:
            return
        if result.error:
            self.pause()
            self.last_error = result.error
            self.info.setText(f"缓存读取失败：{result.error}")
            self.save_state()
            return
        if self.controller.mark_displayed(result.frame_index, result.generation):
            self.current, self.current_index = result.frame, result.frame_index
            self.scene.display(self.current)
            self.draw()
            self.commits += 1
            self._sync_controls()

    def tick(self) -> None:
        if self.closed:
            return
        changed = self.scene.refresh_camera()
        status = self.controller.tick()
        if status.requested_frame_index != self.current_index:
            self.loader.request(status.request_generation, status.requested_frame_index)
        elif changed:
            self.draw()
        self._sync_controls()

    def change_mode(self, *_args) -> None:
        self.scene.set_mode(self.mode_box.currentData())
        self.draw()
        self.save_state()

    def change_view(self, *_args) -> None:
        self.scene.restore_camera(self.view_box.currentData())
        self.draw()
        self.save_state()

    def toggle_fullscreen(self) -> None:
        self.showMaximized() if self.isFullScreen() else self.showFullScreen()

    def save_state(self) -> dict:
        state = {"title": self.windowTitle(), "mode": self.scene.mode, "view": self.scene.view,
                 "frame_index": self.current_index, "t_sim_s": self.current.frame.t_sim_s,
                 "science": frame_hash(self.current.frame), "closed": self.closed,
                 "playing": self.controller.status_snapshot().is_playing,
                 "render_events": self.render_events, "commits": self.commits,
                 "wall_s": perf_counter()-self.started, "viewport_size": list(self.plotter.window_size),
                 "visible": self.isVisible(), "context_valid": bool(self.plotter.isValid()),
                 "cache": self.cache.statistics(), "loader": self.loader.statistics(),
                 "actor_identity_stable": [b.ids for b in self.scene.batches] == self.actor_ids,
                 "static_count": len(self.scene.static_xyz), "dynamic_count": self.scene.heads.mesh.n_points,
                 "error": self.last_error}
        temp = self.session / "state.tmp"
        temp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(self.session / "state.json")
        return state

    def closeEvent(self, event) -> None:
        if not self.closed:
            self.timer.stop()
            self.telemetry_timer.stop()
            self.pause()
            self.loader.close()
            self.cache.close()
            self.closed = True
            self.save_state()
            self.plotter.close()
        event.accept()

