"""Bottom bar: play/pause, frame slider and time label."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QWidget


class TimelineBar(QWidget):
    frame_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Timeline")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 10, 20, 10)
        layout.setSpacing(14)
        self._play = QPushButton("▶")
        self._play.setObjectName("PlayButton")
        self._play.setAccessibleName("Play")
        self._play.setToolTip("Play / pause (space)")
        self._play.setShortcut(Qt.Key.Key_Space)
        self._play.setCheckable(True)
        self._play.toggled.connect(self._on_play)
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setAccessibleName("Time")
        self._slider.valueChanged.connect(self._on_slider)
        self._label = QLabel()
        self._label.setMinimumWidth(150)
        from .theme import mono_font
        self._label.setFont(mono_font(13))
        self._rate = QComboBox()
        self._rate.addItems(["0.25×", "0.5×", "1×", "2×"])
        self._rate.setCurrentText("1×")
        self._rate.currentTextChanged.connect(self._update_interval)
        for w in (self._play, self._slider, self._label, QLabel("Speed"), self._rate):
            layout.addWidget(w)
        layout.setStretch(1, 1)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._step)
        self._frame_rate = 1.0
        self.set_range(1, 1.0)

    def set_range(self, n_frames: int, frame_rate: float) -> None:
        self._frame_rate = frame_rate
        self._slider.setRange(0, max(n_frames - 1, 0))
        self._slider.setValue(0)
        self._update_interval()
        self._update_label()

    def frame(self) -> int:
        return self._slider.value()

    def _on_play(self, playing: bool) -> None:
        self._play.setText("❚❚" if playing else "▶")
        self._play.setAccessibleName("Pause" if playing else "Play")
        if playing:
            self._timer.start()
        else:
            self._timer.stop()

    def _update_interval(self, *_):
        speed = float(self._rate.currentText().rstrip("×"))
        self._timer.setInterval(max(int(1000 / (self._frame_rate * speed)), 15))

    def _step(self) -> None:
        nxt = self._slider.value() + 1
        self._slider.setValue(0 if nxt > self._slider.maximum() else nxt)   # loop

    def _on_slider(self, value: int) -> None:
        self._update_label()
        self.frame_changed.emit(value)

    def _update_label(self) -> None:
        t = self._slider.value() / self._frame_rate
        total = self._slider.maximum() / self._frame_rate
        self._label.setText(f"t = {t:.2f} s / {total:.2f} s")
