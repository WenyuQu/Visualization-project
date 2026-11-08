"""Left panel: view mode, detail level, layers and colour range."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDoubleSpinBox, QHBoxLayout,
                               QLabel, QPushButton, QRadioButton, QSlider, QVBoxLayout,
                               QWidget)

from viewer.render import Layers

MODE_LABELS = {
    "original": "Original data",
    "vessels": "Vessels (high quality)",
    "speed": "Speed map",
    "direction": "Direction map",
    "cloud": "Flow cloud (ULM style)",
    "density": "Bubble density",
}
LEVELS = ("Standard", "Detailed", "Expert")
LEVEL_HINTS = {
    "Standard": "Key values only: speed and direction.",
    "Detailed": "Adds position, track and timing.",
    "Expert": "Adds raw velocity components.",
}


def section(text: str) -> QLabel:
    label = QLabel(text.upper())
    label.setProperty("role", "section")
    return label


class ControlPanel(QWidget):
    mode_changed = Signal(str)
    level_changed = Signal(str)
    layers_changed = Signal(object)            # Layers
    speed_range_changed = Signal(float, float)
    persistence_changed = Signal(float)        # share of recording, 0.02 to 1

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("LeftPanel")
        self.setFixedWidth(260)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(6)

        # View mode: radio buttons styled as selectable rows (see theme.py)
        layout.addWidget(section("View mode"))
        self._modes = QButtonGroup(self)
        for key, label in MODE_LABELS.items():
            button = QRadioButton(label)
            button.setProperty("role", "mode")
            button.setProperty("mode", key)
            button.setChecked(key == "speed")
            self._modes.addButton(button)
            layout.addWidget(button)
        self._modes.buttonToggled.connect(self._on_mode)
        layout.addSpacing(14)

        # Detail level: segmented control
        layout.addWidget(section("Detail level"))
        segmented = QWidget()
        segmented.setObjectName("Segmented")
        seg_layout = QHBoxLayout(segmented)
        seg_layout.setContentsMargins(4, 4, 4, 4)
        seg_layout.setSpacing(4)
        self._levels = QButtonGroup(self)
        self._levels.setExclusive(True)
        for name in LEVELS:
            button = QPushButton(name)
            button.setCheckable(True)
            button.setProperty("role", "segment")
            button.setChecked(name == "Standard")
            self._levels.addButton(button)
            seg_layout.addWidget(button)
        self._levels.buttonToggled.connect(self._on_level)
        layout.addWidget(segmented)
        self._level_hint = QLabel(LEVEL_HINTS["Standard"])
        self._level_hint.setProperty("role", "hint")
        self._level_hint.setWordWrap(True)
        layout.addWidget(self._level_hint)
        layout.addSpacing(14)

        # Layers
        layout.addWidget(section("Layers"))
        self._surface = QCheckBox("Vessel surface")
        self._surface.setChecked(True)
        self._bubbles = QCheckBox("Individual bubbles")
        self._bubbles.setChecked(True)
        self._context = QCheckBox("All detections (faint)")
        self._trails = QCheckBox("Track trails")
        self._trails.setChecked(True)
        for box in (self._surface, self._bubbles, self._trails, self._context):
            box.toggled.connect(self._on_layers)
            layout.addWidget(box)
        layout.addSpacing(14)

        # Colour range
        layout.addWidget(section("Speed colour range (mm/s)"))
        row = QHBoxLayout()
        self._min = QDoubleSpinBox()
        self._max = QDoubleSpinBox()
        for spin, value, name in ((self._min, 0.0, "Minimum speed"), (self._max, 80.0, "Maximum speed")):
            spin.setRange(0.0, 100000.0)
            spin.setDecimals(3)
            spin.setValue(value)
            spin.setAccessibleName(name)
            spin.valueChanged.connect(self._on_range)
            row.addWidget(spin)
        layout.addLayout(row)
        layout.addSpacing(14)

        # Flow cloud persistence
        layout.addWidget(section("Flow cloud persistence"))
        self._persist = QSlider(Qt.Orientation.Horizontal)
        self._persist.setRange(2, 100)
        self._persist.setValue(30)
        self._persist.setAccessibleName("Flow cloud persistence")
        self._persist.valueChanged.connect(self._on_persist)
        layout.addWidget(self._persist)
        self._persist_hint = QLabel()
        self._persist_hint.setProperty("role", "hint")
        layout.addWidget(self._persist_hint)
        self._on_persist(self._persist.value(), emit=False)
        layout.addStretch(1)

    # current values ---------------------------------------------------
    def mode(self) -> str:
        return self._modes.checkedButton().property("mode")

    def level(self) -> str:
        return self._levels.checkedButton().text()

    def layers(self) -> Layers:
        return Layers(self._surface.isChecked(), self._bubbles.isChecked(),
                      self._context.isChecked(), self._trails.isChecked())

    def speed_range(self) -> tuple[float, float]:
        return self._min.value(), self._max.value()

    def set_speed_range(self, lo: float, hi: float) -> None:
        """Set the range without emitting a change signal (used when data loads)."""
        for spin, value in ((self._min, lo), (self._max, hi)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    # signal handlers --------------------------------------------------
    def _on_mode(self, button, checked):
        if checked:
            self.mode_changed.emit(button.property("mode"))

    def _on_level(self, button, checked):
        if checked:
            self._level_hint.setText(LEVEL_HINTS[button.text()])
            self.level_changed.emit(button.text())

    def _on_layers(self, _checked):
        self.layers_changed.emit(self.layers())

    def persistence(self) -> float:
        return self._persist.value() / 100.0

    def _on_persist(self, value: int, emit: bool = True) -> None:
        text = "Whole recording (builds the full network)" if value >= 100 else \
            f"Last {value}% of the recording stays visible"
        self._persist_hint.setText(text)
        if emit:
            self.persistence_changed.emit(value / 100.0)

    def _on_range(self, _value):
        lo, hi = self.speed_range()
        if lo < hi:                       # ignore an invalid range while typing
            self.speed_range_changed.emit(lo, hi)
