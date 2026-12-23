"""Calibrated distances in a native plane, a projected view or 3D space."""
from __future__ import annotations

import math

from PySide6 import QtCore as C, QtGui as G, QtWidgets as W


def distance_label(mm):
    """Keep the measurement in millimetres until the final display conversion."""
    return f"{mm:.4g} mm" if mm >= 1 else f"{1000*mm:.4g} µm"


class DistanceTool(W.QWidget):
    """The toolbar owns the toggle. The side panel holds instructions and the readout."""

    changed = C.Signal()

    def __init__(self, dimensions, has_surface=False):
        super().__init__()
        self.dimensions = dimensions
        self.records = None
        self.points = ()
        self.sources = ()
        self.button = W.QPushButton("Measure distance")
        self.button.setCheckable(True)
        self.focus_available = dimensions == 3
        self._flow = False
        self.button.setStyleSheet("QPushButton:checked { background:#164441; color:#a0ffea; border-color:#54d9bd; }")
        self.button.setFocusPolicy(C.Qt.FocusPolicy.NoFocus)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.setSpacing(7)
        self.target = W.QComboBox()
        self.projected = dimensions == 3
        if dimensions == 3:
            self.target.addItem("2D · Projected distance", "plane")
            self.target.addItem("3D · Bubbles only", "bubble")
        self.target.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.target.setMinimumContentsLength(10)
        self.target.setVisible(dimensions == 3)
        self.target.setToolTip(
            "2D measures the projected distance between two clicks. 3D uses bubble positions only."
            + (" Showing vessels does not change the 3D target." if has_surface else "")
        )
        self.target.currentIndexChanged.connect(self._change_target)
        layout.addWidget(self.target)
        self.value = W.QLabel()
        self.value.setStyleSheet("color:#83f8dc; font-weight:600; font-size:16px;")
        self.value.setTextInteractionFlags(C.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.note = W.QLabel()
        for label in (self.value, self.note):
            label.setWordWrap(True)
            label.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
            layout.addWidget(label)
        self.clear_button = W.QPushButton("Clear all measurements")
        self.clear_button.setToolTip(
            "Remove all lines and pending points in this viewer, including hidden lines. Ctrl+Z restores them."
        )
        self.clear_button.clicked.connect(self.clear_all)
        self.clear_button.setEnabled(False)
        layout.addWidget(self.clear_button)
        self.button.toggled.connect(self._toggle)
        self.hide()
        self._update_hint()

    @property
    def active(self):
        return self.button.isChecked()

    @property
    def length(self):
        return math.dist(*self.points) if len(self.points) == 2 else None

    @property
    def label(self):
        return distance_label(self.length) if self.length is not None else ""

    @property
    def overlay_label(self):
        if self.projected and self.label:
            return f"2D   {self.label}"
        return self.label

    def shows_method(self, method):
        """A saved plane line belongs to its original orthographic view."""
        return not (self._flow and not self.active and method == "plane")

    def set_flow_mode(self, enabled):
        if self.dimensions != 3 or self._flow == enabled:
            return
        self._flow = enabled
        if self.records:
            self.records.drag = None
        self.set_focus_available(not enabled)

    def restore_target(self, index):
        """Restore an undo snapshot without archiving the line it replaces."""
        with C.QSignalBlocker(self.target):
            self.target.setCurrentIndex(index)
        self.projected = self.target.currentData() == "plane"

    def _change_target(self):
        projected = self.target.currentData() == "plane"
        if self.projected != projected or (self.records and self.points):
            if self.records:
                self.records.archive()
                self.records.drag = None
            self.projected = projected
            self.clear()

    def _toggle(self, on):
        if not on:
            if self.records:
                self.records.archive()
                self.records.drag = None
            if self.dimensions == 3:
                # Start the next ordinary measurement with the free ruler.
                self.restore_target(self.target.findData("plane"))
        self.setVisible(on)
        self.clear()

    def clear_all(self):
        """Only the explicit clear button discards the stored lines, in one undo step."""
        if self.records is not None:
            if not self.points and not self.records.saved:
                return
            self.records.remember()
            self.records.saved.clear()
            self.records.drag = None
            self.records.active_method = None
            if self.records.owner.spatial:
                self.records.owner.v._plane_at_pick = None
        self.clear()

    def clear(self):
        self.points = self.sources = ()
        self._refresh()

    def _position(self, point):
        position = tuple(float(x) for x in point)
        if len(position) != self.dimensions or not all(map(math.isfinite, position)):
            raise ValueError("Expected a finite position in the current coordinate system.")
        return position

    def add(self, point, source="", *, projected_start=None):
        position = self._position(point)
        if projected_start is not None:
            if not self.projected or len(self.points) != 1:
                raise ValueError("Only a pending 2D start point can change planes.")
            # Commit the pair together so rendering never sees a half-updated ruler.
            self.points = (self._position(projected_start),)
        if self.records:
            self.records.remember()
            if len(self.points)==2:
                self.records.archive()
        if len(self.points) == 2:
            self.points = self.sources = ()
        self.points += (position,)
        self.sources += (source,)
        self._refresh()

    def _refresh(self):
        n = len(self.points)
        kind = "2D in-plane" if self.dimensions == 2 else ("2D projected" if self.projected else "3D straight line")
        self.value.setText(f"{kind}   {self.label}" if n == 2 else f"{kind}   ·   Pick {'AB'[n]}")
        if self.projected:
            self.value.setToolTip("Projected separation at the scale used when B was marked. The reading stays fixed as you rotate.")
        else:
            self.value.setToolTip("\n".join(
                f"{letter}   ({', '.join(f'{x:.6g}' for x in point)}) mm"
                for letter, point in zip("AB", self.points)))
        self.clear_button.setEnabled(bool(n or (self.records and self.records.saved)))
        self._update_hint()
        self.changed.emit()

    def set_focus_available(self, on):
        self.focus_available = on
        self._update_hint()

    def _update_hint(self):
        n = len(self.points)
        if self.dimensions == 2:
            navigation = "Left-drag to pan. Use the wheel to zoom."
        elif self.projected:
            mode = "Flow is orthographic. Esc restores perspective." if self._flow else "Depth is excluded. Esc exits."
            self.button.setToolTip("Pause and click two points anywhere. Flow measures in orthographic view. Esc exits.")
            action = ("Drag an endpoint to adjust it. Click elsewhere for a new line." if n == 2
                      else f"Click anywhere to mark {'AB'[n]}.")
            self.note.setText(f"{action} {mode}")
            self._fit_labels()
            return
        elif self._flow:
            navigation = "Pick a visible bubble. Flow is orthographic until you exit."
        elif self.focus_available:
            navigation = "Left-click to focus. Drag to rotate."
        else:
            navigation = "The Flow style keeps all depths sharp. Drag to rotate."
        self.button.setToolTip(f"Pause and right-click A and B to measure. {navigation} Esc exits.")
        action = ("Right-drag an endpoint to edit. Right-click elsewhere to start a new line." if n == 2 else
                  f"Right-click to mark {'AB'[n]}.")
        origin = "\n".join(f"{letter} · {s}" for letter, s in zip("AB", self.sources) if s)
        self.note.setText((origin + "\n" if origin else "") + action + " " + navigation + " Esc exits.")
        self._fit_labels()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_labels()

    def _fit_labels(self):
        # The scroll area can otherwise shrink wrapped readouts below their text.
        width = max(100, self.contentsRect().width())
        for label in (self.value, self.note):
            label.setMinimumHeight(label.heightForWidth(width))


def label_positions(points, size):
    """Place A and B beyond the ends, with the length beside the midpoint."""
    x, y = points[0]
    if len(points) == 1:
        return [(x + 17*size, y - 18*size)]
    u, v = points[1]
    length = math.hypot(u-x, v-y)
    dx, dy = ((u-x)/length, (v-y)/length) if length else (1., 0.)
    sign = 1 if dx >= 0 else -1
    offset = (32 + 30*abs(dy)) * size
    return [(x - 23*size*dx, y - 23*size*dy),
            (u + 23*size*dx, v + 23*size*dy),
            ((x+u)/2 + sign*dy*offset, (y+v)/2 - sign*dx*offset)]


def clear_caption(x,y,mx,my,height,boxes):
    """Keep nearby readouts on separate rows, preferring the original annotation side."""
    for step in [0]+[sign*i for i in range(1,16) for sign in (-1,1)]:
        row=y+step*(2*my+4)
        if not my<=row<=height-my:continue
        if all(abs(x-u)>=mx+w+2 or abs(row-v)>=my+h+2 for u,v,w,h in boxes):
            y=row
            break
    boxes.append((x,y,mx,my))
    return x,y


def paint_distance(painter, points, label, width, height, size, occupied=None):
    """Draw the planar overlay after mapping physical coordinates to this output size."""
    if not len(points):
        return
    p = painter
    p.save()
    dark = G.QColor("#07171c")
    mint = G.QColor("#75ffdc")
    ends = [C.QPointF(float(x), float(y)) for x, y in points]
    p.setBrush(C.Qt.BrushStyle.NoBrush)
    for colour, weight in ((dark, 4.6), (mint, 2.)):
        p.setPen(G.QPen(colour, weight*size))
        if len(ends) == 2:
            p.drawLine(*ends)
        for at in ends:
            p.drawEllipse(at, 6*size, 6*size)
            p.drawPoint(at)
    font = G.QFont("Segoe UI")
    font.setPixelSize(round(15*size))
    font.setBold(True)
    p.setFont(font)
    metrics = G.QFontMetricsF(font)
    for i, ((x, y), text) in enumerate(zip(label_positions(points, size), ("A", "B", label))):
        if i < len(points) and not (0 <= points[i][0] <= width and 0 <= points[i][1] <= height):
            continue
        w, h = metrics.horizontalAdvance(text)+14*size, metrics.height()+6*size
        rect = C.QRectF(max(0., min(width-w, x-w/2)), max(0., min(height-h, y-h/2)), w, h)
        if i==2 and occupied is not None:
            u,v=clear_caption(rect.center().x(),rect.center().y(),w/2,h/2,height,occupied)
            rect.moveCenter(C.QPointF(u,v))
        p.setPen(C.Qt.PenStyle.NoPen)
        p.setBrush(dark)
        p.drawRoundedRect(rect, 4*size, 4*size)
        p.setPen(mint)
        p.drawText(rect, C.Qt.AlignmentFlag.AlignCenter, text)
    p.restore()
