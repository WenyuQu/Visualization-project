"""Right panel: details of the clicked bubble (and, later, region averages)."""

from __future__ import annotations

from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from viewer.data import BubbleInfo

from .control_panel import section
from .theme import mono_font


def _label(text: str, role: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", role)
    label.setWordWrap(True)
    return label


class InspectorPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("RightPanel")
        self.setFixedWidth(300)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(8)

        layout.addWidget(section("Selected bubble"))
        self._title = _label("", "title")
        layout.addWidget(self._title)
        self._grid_host = QWidget()
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 4, 0, 0)
        self._grid.setHorizontalSpacing(12)
        self._grid.setVerticalSpacing(12)
        layout.addWidget(self._grid_host)

        layout.addSpacing(18)
        layout.addWidget(section("Region average"))
        layout.addWidget(_label("Coming next: drag a box with the region tool to see "
                                "the average speed and direction inside it.", "hint"))
        layout.addStretch(1)

        self._level = "Standard"
        self._info: BubbleInfo | None = None
        self._render()

    def set_level(self, level: str) -> None:
        self._level = level
        self._render()

    def show_bubble(self, info: BubbleInfo | None) -> None:
        self._info = info
        self._render()

    def _clear(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            widget = item.widget()
            if widget:
                widget.setParent(None)        # remove from screen immediately
                widget.deleteLater()

    def _add(self, key: str, value: str, row: int, col: int, span: int = 1, size: int = 18) -> None:
        cell = QWidget()
        box = QVBoxLayout(cell)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addWidget(_label(key, "key"))
        value_label = _label(value, "value")
        value_label.setFont(mono_font(size))
        box.addWidget(value_label)
        self._grid.addWidget(cell, row, col, 1, span)

    def _render(self) -> None:
        self._clear()
        info = self._info
        if info is None:
            self._title.setText("None")
            self._grid.addWidget(_label("Click a bubble in the 3D view to see its details.", "hint"), 0, 0, 1, 2)
            return
        self._title.setText(f"#{info.index:,}".replace(",", " "))
        self._add("Speed", f"{info.speed:.1f} mm/s", 0, 0)
        self._add("Direction", f"{info.azimuth_deg:.0f}° / {info.elevation_deg:.0f}°", 0, 1)
        row = 1
        if self._level in ("Detailed", "Expert"):
            x, y, z = info.position
            self._add("Position (x, y, z)", f"{x:.1f}, {y:.1f}, {z:.1f} mm", row, 0, span=2, size=14)
            self._add("Track length", f"{info.track_length_mm:.1f} mm", row + 1, 0, size=14)
            self._add("Seen for", f"{info.track_duration_s * 1000:.0f} ms", row + 1, 1, size=14)
            self._add("Track", f"#{info.track_id}", row + 2, 0, size=14)
            row += 3
        if self._level == "Expert":
            vx, vy, vz = info.velocity
            self._add("Velocity (vx, vy, vz)", f"{vx:.1f}, {vy:.1f}, {vz:.1f} mm/s", row, 0, span=2, size=14)
