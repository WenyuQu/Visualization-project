"""A screen-space orientation triad projected from the recording's XYZ basis."""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, atan2, degrees, hypot, sqrt

from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from ulmvis.measured.styles import camera_axes

Q = C.Qt
P = C.QPointF
ORIGIN = P(74, 74)
LENGTH = 49.0
HEAD = 14.5
RADIUS = 5.7
COLOURS = ("#ff484c", "#32d578", "#428dff")
LETTERS = ("#ff7677", "#69ee9c", "#75b3ff")
EDGE = G.QColor(4, 8, 20, 210)


@dataclass(frozen=True)
class Arm:
    index: int
    depth: float
    tip: P
    label: P

    @property
    def axial(self) -> bool:
        return length(self.tip) < 8.0


def length(v: P) -> float:
    return hypot(v.x(), v.y())


def segment_distance(pt: P, tip: P) -> float:
    t = P.dotProduct(pt, tip) / max(1e-12, P.dotProduct(tip, tip))
    return length(pt - tip * max(0.0, min(t, 1.0)))


def project(basis) -> tuple[Arm, ...]:
    """Place the labels independently of the true projections, even at a pole."""
    tips = [P(float(x), -float(y)) * LENGTH for x, y, _ in basis.T]
    arms = []
    for i in sorted(range(3), key=lambda i: basis[2, i], reverse=True):
        tip = tips[i]
        size = length(tip)
        others = [p for j, p in enumerate(tips) if i != j]
        if size < 8:
            # An end-on axis has no reliable screen azimuth. Use the empty quadrant.
            free = -(others[0] + others[1])
            unit = free / length(free)
            base = unit * 21.0
        else:
            unit = tip / size
            base = tip + unit * 13.5
        tangent = P(-unit.y(), unit.x())
        # Moving text sideways leaves the physical arrows undistorted. The depth
        # order gives each label a stable side when two axes share a projection.
        for shift in (0, 9, -9, 15, -15, 21, -21, 26, -26):
            label = base + tangent * shift
            if any(segment_distance(label, p) < 12.5 for p in others):
                continue
            if all(length(label - arm.label) >= 21 for arm in arms):
                break
        arms.append(Arm(int(i), float(basis[2, i]), tip, label))
    return tuple(reversed(arms))


def hit(arms: tuple[Arm, ...], pt: P) -> int | None:
    """Test letters first, then the visible arrows from front to back."""
    for arm in reversed(arms):
        if length(pt - arm.label) <= 10:
            return arm.index
    for arm in arms:
        if arm.axial and length(pt) <= 9:
            return arm.index
    if length(pt) >= 8:
        for arm in reversed(arms):
            if not arm.axial and segment_distance(pt, arm.tip) <= 7:
                return arm.index
    return None


def relief(gradient, colour, reverse, start=0.0, end=1.0):
    for t, light in ((0, 80), (0.16, 105), (0.32, 143), (0.55, 102), (0.86, 62), (1, 84)):
        if reverse:
            t = 1 - t
        gradient.setColorAt(start + (end - start) * t, colour.lighter(light))
    return G.QBrush(gradient)


def draw_arrow(p, arm, active):
    """The cone's circular base projects to an ellipse with minor radius r |z|."""
    p.save()
    x, y = arm.tip.x(), arm.tip.y()
    size = length(arm.tip)
    p.rotate(degrees(atan2(y, x)))
    colour = G.QColor(COLOURS[arm.index]).lighter(123 if active else 100)
    base = size * (1 - HEAD / LENGTH)
    r = RADIUS + (0.8 if active else 0)
    minor = max(0.05, r * abs(arm.depth))
    reverse = y * 0.58 > x
    shaft = 2.25 if not active else 2.85
    p.setPen(G.QPen(EDGE, 1.25))
    p.setBrush(relief(G.QLinearGradient(0, -shaft, 0, shaft), colour, reverse))
    p.drawRoundedRect(C.QRectF(0, -shaft, base + 0.7, 2 * shaft), 1, 1)
    ellipse = C.QRectF(base - minor, -r, 2 * minor, 2 * r)
    distance = size - base
    cone = G.QPainterPath()
    if distance > minor:
        theta = degrees(acos(minor / distance))
        cone.arcMoveTo(ellipse, theta)
        cone.arcTo(ellipse, theta, 360 - 2 * theta)
        cone.lineTo(size, 0)
        cone.closeSubpath()
        spread = degrees(atan2(r, sqrt(distance**2 - minor**2))) / 360
        brush = relief(G.QConicalGradient(size, 0, 0), colour, reverse, 0.5 - spread, 0.5 + spread)
    else:
        cone.addEllipse(ellipse)
        glow = G.QRadialGradient(P(size, 0), 2 * r)
        glow.setColorAt(0, colour.lighter(150))
        glow.setColorAt(0.5, colour)
        glow.setColorAt(1, colour.darker(185))
        brush = G.QBrush(glow)
    p.setBrush(brush)
    p.drawPath(cone)
    if arm.depth < -0.04:
        # The viewer can see the underside of a receding arrowhead.
        p.setBrush(colour.darker(155))
        p.setPen(G.QPen(colour.lighter(121), 0.7))
        p.drawEllipse(ellipse)
        p.setPen(Q.PenStyle.NoPen)
        p.setBrush(relief(G.QLinearGradient(0, -shaft, 0, shaft), colour, reverse))
        p.drawRect(C.QRectF(0, -shaft, base, 2 * shaft))
        p.drawEllipse(P(base, 0), abs(arm.depth) * shaft, shaft)
    p.restore()


def draw_hub(p, pole, active):
    colour = G.QColor(COLOURS[pole.index] if pole else "#a5bbcf")
    radius = 7.7 if pole else 5.8
    light = G.QRadialGradient(P(-0.32 * radius, -0.4 * radius), radius * 1.45)
    light.setColorAt(0, G.QColor("#fcfdff") if not pole else colour.lighter(136))
    light.setColorAt(0.45, colour.lighter(115 if active else 100))
    light.setColorAt(0.9, colour.darker(225))
    light.setColorAt(1, colour)
    p.setPen(G.QPen(EDGE, 1.5))
    p.setBrush(G.QBrush(light))
    p.drawEllipse(P(), radius, radius)
    if pole:
        p.setPen(G.QPen(G.QColor("white"), 1.75, Q.PenStyle.SolidLine, Q.PenCapStyle.RoundCap))
        if pole.depth > 0:
            p.setBrush(G.QColor("white"))
            p.drawEllipse(P(), 1.45, 1.45)
        else:
            p.drawLine(P(-2.3, -2.3), P(2.3, 2.3))
            p.drawLine(P(2.3, -2.3), P(-2.3, 2.3))


def glyphs():
    font = G.QFont("Segoe UI")
    font.setWeight(G.QFont.Weight.Bold)
    font.setPixelSize(16)
    paths = []
    for ch in "XYZ":
        path = G.QPainterPath()
        path.addText(P(), font, ch)
        paths.append(path.translated(-path.boundingRect().center()))
    return paths


def draw_symbol(p, arms, paths, hovered):
    p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
    shade = G.QRadialGradient(P(), 73)
    shade.setColorAt(0, G.QColor(5, 9, 22, 151))
    shade.setColorAt(0.63, G.QColor(5, 9, 22, 99))
    shade.setColorAt(1, G.QColor(5, 9, 22, 0))
    p.setPen(Q.PenStyle.NoPen)
    p.setBrush(G.QBrush(shade))
    p.drawEllipse(P(), 73, 73)
    pole = None
    for arm in arms:
        if arm.axial:
            pole = arm
        else:
            draw_arrow(p, arm, arm.index == hovered)
    draw_hub(p, pole, pole is not None and pole.index == hovered)
    for arm in arms:
        colour = G.QColor(LETTERS[arm.index])
        pt = arm.label
        # Only separated labels need a leader.
        if not arm.axial and length(pt - arm.tip) > 16:
            off = pt - arm.tip
            p.setPen(G.QPen(colour, 1.05))
            p.drawLine(arm.tip + off * 0.1, pt - off * (9 / length(off)))
        if arm.index == hovered:
            p.setPen(G.QPen(colour, 1.25))
            p.setBrush(G.QColor(11, 20, 36, 235))
            p.drawRoundedRect(C.QRectF(pt.x() - 10, pt.y() - 10, 20, 20), 5, 5)
            colour = G.QColor("white")
        path = paths[arm.index].translated(pt)
        p.strokePath(
            path,
            G.QPen(EDGE, 3, Q.PenStyle.SolidLine, Q.PenCapStyle.RoundCap, Q.PenJoinStyle.RoundJoin),
        )
        p.fillPath(path, colour)


class Compass(W.QWidget):
    """A transparent viewport overlay. Empty space still belongs to the viewer."""

    def __init__(self, owner):
        canvas = owner.v.plotter
        super().__init__(canvas)
        self.owner = owner
        self.setAttribute(Q.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Q.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedSize(148, 148)
        canvas.setMouseTracking(True)
        self.paths = glyphs()
        self.arms = ()
        self.last = None
        self.hovered = None
        self.press = None

    def refresh(self):
        canvas = self.owner.v.plotter
        cam = canvas.camera
        # Mirror the ruler's VTK font scale in Qt logical pixels.
        w, h = canvas.width(), canvas.height()
        k = max(0.75 / canvas.devicePixelRatioF(), min(w / 1250, h / 780))
        bottom = round(57 * k) + 16 if self.owner.v.scale_box.isChecked() else 8
        pos = P(8, max(0, h - self.height() - bottom)).toPoint()
        if pos != self.pos():
            self.move(pos)
        sig = tuple(cam.GetDirectionOfProjection()) + tuple(cam.GetViewUp())
        if sig != self.last:
            self.arms = project(camera_axes(cam.position, cam.focal_point, cam.up))
            self.last = sig
            self.update()

    def paintEvent(self, event):
        if self.arms:
            with G.QPainter(self) as p:
                p.translate(ORIGIN)
                draw_symbol(p, self.arms, self.paths, self.hovered)

    def set_hover(self, index):
        if index == self.hovered:
            return
        self.hovered = index
        canvas = self.owner.v.plotter
        if index is not None:
            canvas.setCursor(Q.CursorShape.PointingHandCursor)
        elif self.owner.v.measure.active:
            canvas.setCursor(Q.CursorShape.CrossCursor)
        else:
            canvas.unsetCursor()
        self.update()

    def hideEvent(self, event):
        self.press = None
        self.set_hover(None)
        super().hideEvent(event)

    def pick(self, at):
        local = at - P(self.pos()) - ORIGIN
        if abs(local.x()) > 74 or abs(local.y()) > 74:
            return None
        return hit(self.arms, local)

    def viewport_event(self, event) -> bool:
        """Consume only gestures started on a visible arrow, letter or pole."""
        typ = event.type()
        E = C.QEvent.Type
        if typ in (E.Hide, E.UngrabMouse, E.Resize):
            self.press = None
            self.set_hover(None)
        if typ == E.Leave:
            self.set_hover(None)
        if not self.isVisible():
            return False
        if typ == E.ToolTip:
            index = self.pick(P(event.pos()))
            if index is not None:
                name = "XYZ"[index]
                W.QToolTip.showText(
                    event.globalPos(),
                    f"Click for +{name} view. Right-click for −{name} view.",
                    self.owner.v.plotter,
                )
                return True
        if typ == E.MouseMove:
            if not event.buttons() or self.press:
                self.set_hover(self.pick(event.position()))
            elif self.hovered is not None:
                self.set_hover(None)
            return self.press is not None
        if typ in (E.MouseButtonPress, E.MouseButtonDblClick):
            if self.press:
                return True
            if (
                event.button() not in (Q.MouseButton.LeftButton, Q.MouseButton.RightButton)
                or event.buttons() != event.button()
                or event.modifiers()
            ):
                return False
            index = self.pick(event.position())
            if index is None:
                return False
            self.owner.v._stop_motion()
            self.press = (index, event.button(), event.position())
            self.set_hover(index)
            return True
        if typ == E.MouseButtonRelease and self.press:
            index, button, start = self.press
            if button == event.button():
                self.press = None
                self.set_hover(None)
                if (
                    length(event.position() - start) < W.QApplication.startDragDistance()
                    and self.pick(event.position()) == index
                ):
                    self.owner.align(index, -1 if button == Q.MouseButton.RightButton else 1)
            return True
        return False
