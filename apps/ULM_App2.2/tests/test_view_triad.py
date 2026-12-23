"""Exercise 3D view controls in Qt logical pixels and in the camera's actual basis."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtCore as C
from PySide6 import QtWidgets as W
from PySide6.QtTest import QTest

from ulmvis.app.view_triad import LENGTH, ORIGIN, Compass, hit, length, project
from ulmvis.measured.styles import camera_axes


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("sign", [-1, 1])
def test_on_axis_basis(index, sign):
    up = (0, 0, 1) if index < 2 else (0, 1, 0)
    arms = project(camera_axes(sign * np.eye(3)[index], np.zeros(3), up))
    (pole,) = [arm for arm in arms if arm.axial]
    assert pole.index == index and pole.depth == sign
    assert hit(arms, C.QPointF()) == index
    assert hit(arms, C.QPointF(-65, 65)) is None
    for arm in arms:
        assert hit(arms, arm.label) == arm.index
        assert hit(arms, arm.tip) == arm.index


def test_same_projected_tip_keeps_both_labels_selectable():
    arms = project(camera_axes((1, -1, 0), (0, 0, 0), (0, 0, 1)))
    x, y, z = sorted(arms, key=lambda a: a.index)
    assert x.tip == y.tip and x.depth > y.depth
    assert hit(arms, x.tip) == x.index
    assert length(x.label - y.label) >= 21
    assert all(hit(arms, arm.label) == arm.index for arm in arms)


def test_oblique_projections_and_clicks():
    rng = np.random.default_rng(201)
    for _ in range(300):
        basis = camera_axes(rng.normal(size=3), np.zeros(3), rng.normal(size=3))
        arms = project(basis)
        for arm in arms:
            assert math.isclose(arm.tip.x(), LENGTH * basis[0, arm.index])
            assert math.isclose(arm.tip.y(), -LENGTH * basis[1, arm.index])
            assert hit(arms, arm.label) == arm.index
            assert max(abs(arm.label.x()), abs(arm.label.y())) <= 64
            assert all(
                length(other.label - arm.label) >= 20.9
                for other in arms
                if other.index != arm.index
            )


class Canvas(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.resize(700, 500)
        self.camera = SimpleNamespace(
            position=(1, 1, 1),
            focal_point=(0, 0, 0),
            up=(0, 0, 1),
            GetDirectionOfProjection=lambda: (-1, -1, -1),
            GetViewUp=lambda: (0, 0, 1),
        )
        self.measure = SimpleNamespace(active=False)
        self.scale_box = W.QCheckBox()
        self.scale_box.setChecked(True)
        self.hits = []
        self.presses = []
        self.plotter = self
        self.compass = Compass(SimpleNamespace(v=self, align=lambda i, s: self.hits.append((i, s))))
        self.installEventFilter(self)

    def _stop_motion(self):
        pass

    def eventFilter(self, obj, event):
        if self.compass.viewport_event(event):
            return True
        if event.type() == C.QEvent.Type.MouseButtonPress:
            self.presses.append(event.position())
        return False


def test_overlay_routes_only_its_own_presses():
    app = W.QApplication.instance() or W.QApplication([])
    canvas = Canvas()
    try:
        canvas.show()
        app.processEvents()
        tri = canvas.compass
        tri.refresh()
        origin = C.QPointF(tri.pos()) + ORIGIN
        left, right = C.Qt.MouseButton.LeftButton, C.Qt.MouseButton.RightButton
        arm = tri.arms[0]
        at = (origin + arm.label).toPoint()
        QTest.mouseClick(canvas, left, pos=at)
        QTest.mouseClick(canvas, right, pos=(origin + arm.tip * 0.7).toPoint())
        QTest.mousePress(canvas, left, pos=at)
        QTest.mouseRelease(canvas, left, pos=at + C.QPoint(32, 20))
        assert canvas.hits == [(arm.index, 1), (arm.index, -1)]
        assert not canvas.presses
        QTest.mouseClick(canvas, right, pos=tri.pos() + C.QPoint(8, 8))
        QTest.mouseClick(canvas, C.Qt.MouseButton.MiddleButton, pos=at)
        tri.hide()
        QTest.mouseClick(canvas, left, pos=at)
        assert len(canvas.presses) == 3
        assert tri.hovered is None
        tri.show()
        canvas.scale_box.setChecked(False)
        y = tri.y()
        tri.refresh()
        assert tri.y() > y and tri.geometry().bottom() < canvas.height()
    finally:
        canvas.close()
        app.processEvents()
