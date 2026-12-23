"""Regression checks for calibrated two-point distances and viewer interaction."""
import math

import numpy as np
import pytest
from PySide6 import QtCore as C, QtTest, QtWidgets as W

from ulmvis.app.distance_tool import DistanceTool, distance_label, label_positions
from ulmvis.app.planar_canvas import Plane

Q = C.Qt


@pytest.fixture(scope="module")
def app():
    return W.QApplication.instance() or W.QApplication([])


@pytest.mark.parametrize("mm, text", [(0., "0 µm"), (.125, "125 µm"), (1., "1 mm"), (5., "5 mm")])
def test_units(mm, text):
    assert distance_label(mm) == text


def test_three_dimensional_distance_and_reset(app):
    tool = DistanceTool(3, has_surface=True)
    tool.target.setCurrentIndex(tool.target.findData("bubble"))
    tool.button.click()
    a = np.array([1., 2., 3.])
    tool.add(a, "Bubble")
    a[:] = 100
    tool.add([4., 6., 15.], "Bubble")
    assert tool.length == 13. and tool.label == "13 mm"
    tool.add([0., 0., 0.])
    assert len(tool.points) == 1 and tool.length is None
    with pytest.raises(ValueError):
        tool.add([0., np.nan, 1.])
    tool.clear_button.click()
    assert not tool.points and tool.active
    tool.add([0., 0., 1.])
    tool.button.click()
    assert not tool.active and not tool.points


def test_coincident_points_have_separate_labels():
    positions = label_positions([(50., 50.), (50., 50.)], 1)
    assert len(set(positions)) == 3


def test_planar_mouse_coordinates_and_export(app):
    plane = Plane()
    plane.resize(600, 400)
    plane.measure = tool = DistanceTool(2)
    tool.changed.connect(plane.measure_cursor)
    plane.layer = "off"
    plane.show_live = False
    plane.load(dict(xy=np.array([[0., 0.], [1., 1.]]), frame=np.array([1, 2]),
                    velocity=np.array([[1., 1.]])), dict(first=1, last=2, axis="Z", fps=50))
    plane.centre = np.array([12., -3.])
    plane.span = np.array([6., 4.])
    plane.zoom = 2.
    plane.flip = True
    plane.setAttribute(Q.WidgetAttribute.WA_DontShowOnScreen)
    plane.show()
    app.processEvents()
    tool.button.click()
    click = QtTest.QTest.mouseClick
    left = Q.MouseButton.LeftButton
    right = Q.MouseButton.RightButton
    click(plane, left, pos=C.QPoint(300, 200))
    assert not tool.points
    click(plane, right, pos=C.QPoint(300, 200))
    click(plane, right, pos=C.QPoint(360, 280))
    np.testing.assert_allclose(tool.points, [(12., -3.), (12.3, -2.6)])
    assert math.isclose(tool.length, .5) and tool.label == "500 µm"
    plane.flip = False
    plane.zoom = 1.
    assert plane.image(600, 400) != plane.image(600, 400, measurement=False)
    before = tool.points
    QtTest.QTest.mousePress(plane, left, pos=C.QPoint(160, 180))
    QtTest.QTest.mouseMove(plane, C.QPoint(220, 180))
    QtTest.QTest.mouseRelease(plane, left, pos=C.QPoint(220, 180))
    assert tool.points == before
    QtTest.QTest.mousePress(plane, right, pos=C.QPoint(160, 180))
    QtTest.QTest.mouseMove(plane, C.QPoint(220, 180))
    QtTest.QTest.mouseRelease(plane, right, pos=C.QPoint(160, 180))
    assert tool.points == before
    tool.button.click()
    inspected = []
    plane.inspect = inspected.append
    click(plane, right, pos=C.QPoint(310, 210))
    assert len(inspected) == 1 and not tool.points
    click(plane, left, pos=C.QPoint(310, 210))
    assert not tool.points
    plane.close()


def test_overlay_tracks_camera_and_disappears_on_clear(app):
    from vtkmodules.vtkRenderingCore import vtkRenderer, vtkRenderWindow
    from ulmvis.app.measurement_overlays import DistanceOverlay

    window = vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.SetSize(600, 400)
    renderer = vtkRenderer()
    window.AddRenderer(renderer)
    camera = renderer.GetActiveCamera()
    camera.SetPosition(0, 0, 10)
    camera.SetFocalPoint(0, 0, 0)
    camera.SetViewUp(0, 1, 0)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(2)
    overlay = DistanceOverlay(renderer)
    points = ((0., 0., 0.), (1., 1., 3.))
    overlay.update(camera, 600, 400, points, "test")
    np.testing.assert_allclose(overlay.pixels, [(300., 200.), (400., 100.)])
    camera.ParallelProjectionOff()
    camera.SetViewAngle(50)
    overlay.update(camera, 600, 400, points, "test")
    offset = 200 / (7 * math.tan(math.radians(25)))
    np.testing.assert_allclose(overlay.pixels[1], [300+offset, 200-offset])
    assert overlay.line.GetVisibility()
    overlay.update(camera, 600, 400, (), "")
    assert not any(actor.GetVisibility() for actor in overlay.actors)
    window.Finalize()


@pytest.mark.parametrize("look", ["studio", "beads", "clear", "clean", "soft", "spectral"])
def test_focus_and_endpoint_clicks_have_separate_effects(app, look):
    from types import SimpleNamespace
    from ulmvis.app.run_viewer import RunViewer

    tool = DistanceTool(3, has_surface=True)
    tool.target.setCurrentIndex(tool.target.findData("bubble"))
    tool.set_focus_available(look != "spectral")
    tool.button.click()
    tool.add([1., 2., 3.])
    tool.add([4., 6., 3.])
    prior = tool.points
    calls = []
    focus = []
    world = (2., 3., 4.)
    viewer = SimpleNamespace(look=look, measure=tool)
    viewer._can_pick = lambda b: RunViewer._can_pick(viewer, b)

    def hit(point, pick):
        calls.append(point)
        return world, "Bubble"

    viewer._measurement_hit = hit
    viewer._focus_at = lambda point, xyz: focus.append(xyz)
    RunViewer._measure_click(viewer, Q.MouseButton.LeftButton, 1, None)
    assert tool.points == prior and tool.length == 5.
    assert focus == ([] if look == "spectral" else [world])
    assert ("Left-click to focus" in tool.note.text()) == (look != "spectral")
    RunViewer._measure_click(viewer, Q.MouseButton.MiddleButton, 2, None)
    RunViewer._measure_click(viewer, Q.MouseButton.RightButton, 3, None)
    assert calls == ([3] if look == "spectral" else [1, 3])
    assert tool.points == (world,) and tool.sources == ("Bubble",)
    assert focus == ([] if look == "spectral" else [world])
    assert "Right-click to mark B" in tool.note.text()
    tool.set_focus_available(look == "spectral")
    assert ("Left-click to focus" in tool.note.text()) == (look == "spectral")
    assert tool.points == (world,)
    tool.button.click()


@pytest.mark.parametrize("surface", [True, False])
def test_view_plane_is_default_and_switching_dimensions_clears_points(app, surface):
    tool = DistanceTool(3, has_surface=surface)
    tool.button.click()
    assert tool.projected and tool.target.currentData() == "plane"
    assert not tool.target.isHidden()
    assert [(tool.target.itemData(i), tool.target.itemText(i)) for i in range(tool.target.count())] == [
        ("plane", "2D · Projected distance"), ("bubble", "3D · Bubbles only")
    ]
    tool.add((1., 2., 5.))
    tool.add((1., 3., 5.))
    assert tool.overlay_label == "2D   1 mm"
    tool.set_focus_available(False)
    assert tool.overlay_label == "2D   1 mm"
    tool.target.setCurrentIndex(tool.target.findData("bubble"))
    assert not tool.points and not tool.projected
    tool.add((0., 0., 8.), "Bubble")
    assert len(tool.points) == 1
    tool.target.setCurrentIndex(0)
    assert not tool.points and tool.projected
    tool.button.click()


@pytest.mark.parametrize("parallel", [True, False])
def test_view_plane_matches_scale_and_exact_clicks_after_navigation(app, parallel):
    from vtkmodules.vtkRenderingCore import vtkRenderer, vtkRenderWindow
    from ulmvis.app.measurement_overlays import (
        DistanceOverlay, ScaleBar, on_same_plane, point_on_view_plane, view_plane,
    )
    window = vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.SetSize(1400, 900)
    renderer = vtkRenderer()
    window.AddRenderer(renderer)
    renderer.SetViewport(.1, .1, .9, .9)
    camera = renderer.GetActiveCamera()
    camera.SetParallelProjection(parallel)
    camera.SetPosition(4., 6., 15.)
    camera.SetFocalPoint(1., -2., 7.)
    camera.OrthogonalizeViewUp()
    camera.SetViewAngle(50)
    camera.SetParallelScale(2.4)
    camera.SetClippingRange(.5, 80.)
    w, h = renderer.GetSize()
    ruler = ScaleBar(renderer)
    ruler.update(camera, w, h, True)
    overlay = DistanceOverlay(renderer)
    plane = view_plane(camera)
    a = (87.25, 105.5)
    b = (a[0]+.6*ruler.pixels, a[1]+.8*ruler.pixels)
    points = tuple(point_on_view_plane(renderer, *p) for p in (a,b))
    assert math.isclose(math.dist(*points), ruler.length, rel_tol=1.e-9)
    for point in points:
        assert np.isclose(np.dot(plane[:3], point), plane[3])
    overlay.update(camera, w, h, points, "2D")
    np.testing.assert_allclose(overlay.pixels, [a, b], atol=1.e-8)

    # A dolly or pan preserves the physical plane. A new view direction does not.
    if parallel:
        camera.SetParallelScale(1.2)
    else:
        camera.Dolly(2.)
    shift = np.cross(plane[:3], camera.GetViewUp()) * .1
    eye, target = camera.GetPosition(), camera.GetFocalPoint()
    camera.SetPosition(*(eye+shift))
    camera.SetFocalPoint(*(target+shift))
    assert on_same_plane(plane, view_plane(camera))
    overlay.update(camera, w, h, points, "2D")
    assert np.isclose(math.dist(*overlay.pixels), 2.*ruler.pixels)
    for pixel, point in zip(overlay.pixels, points):
        np.testing.assert_allclose(point_on_view_plane(renderer, *pixel), point, atol=1.e-8)
    camera.Azimuth(3.)
    assert not on_same_plane(plane, view_plane(camera))
    window.Finalize()


def test_long_caption_clears_both_endpoints_and_flips_at_the_edge():
    from ulmvis.app.measurement_overlays import distance_caption

    x, y = distance_caption([(300, 300), (400, 400)], (380, 320), 120, 14, 800, 600, 14)
    assert (x-y-120-14)/math.sqrt(2) >= 13.999
    _, y = distance_caption([(100, 8), (200, 8)], (150, -25), 110, 14, 800, 600, 14)
    assert y >= 8+14+14


@pytest.mark.parametrize("button", [Q.MouseButton.LeftButton, Q.MouseButton.RightButton])
def test_rotate_between_and_after_plane_clicks(app, button):
    from types import SimpleNamespace
    from vtkmodules.vtkRenderingCore import vtkRenderer, vtkRenderWindow
    from ulmvis.app.measurement_overlays import DistanceOverlay, ScaleBar
    from ulmvis.app.run_viewer import RunViewer

    window = vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.SetSize(900, 600)
    renderer = vtkRenderer()
    window.AddRenderer(renderer)
    camera = renderer.GetActiveCamera()
    camera.SetPosition(0., 0., 10.)
    camera.SetFocalPoint(0., 0., 0.)
    camera.SetViewUp(0., 1., 0.)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(3.)
    camera.SetViewAngle(50.)
    camera.SetClippingRange(.1, 100.)
    tool = DistanceTool(3)
    tool.set_flow_mode(True)
    tool.button.click()
    overlay = DistanceOverlay(renderer)
    notices = []
    viewer = SimpleNamespace(
        plotter=SimpleNamespace(renderer=renderer, devicePixelRatioF=lambda: 1.5),
        measure=tool, distance_overlay=overlay, _plane_at_pick=None,
        _can_pick=lambda button: True,
        _show_focus_notice=lambda point, message: notices.append(message),
    )

    def draw():
        RunViewer._update_distance(viewer, camera, *renderer.GetSize())

    def mark(x, y):
        RunViewer._measure_click(viewer, button, C.QPointF(x, y), None)
        draw()

    mark(225, 135)
    first = tool.points
    camera.Azimuth(28.)
    draw()
    assert tool.points == first and overlay.labels[0].GetVisibility()
    a = overlay.pixels[0]
    mark(390, 252)
    np.testing.assert_allclose(overlay.pixels, [a, (585., 378.)], atol=1.e-8)
    ruler = ScaleBar(renderer)
    ruler.update(camera, *renderer.GetSize(), True)
    assert math.isclose(tool.length, math.dist(*overlay.pixels)*ruler.length/ruler.pixels, rel_tol=1.e-9)
    saved, length = tool.points, tool.length
    original = overlay.pixels
    camera.Azimuth(35.)
    draw()
    assert tool.points == saved and tool.length == length
    assert overlay.pixels != original and overlay.line.GetVisibility()
    assert "original view" in overlay.labels[2].GetInput()
    assert tool.label in overlay.labels[2].GetInput()
    camera.Azimuth(-35.)
    draw()
    np.testing.assert_allclose(overlay.pixels, original, atol=1.e-8)
    assert "original view" not in overlay.labels[2].GetInput()
    mark(71, 82)
    assert len(tool.points) == 1 and not tool.label
    assert not notices
    # Refuse a stale perspective camera rather than reporting a target-plane estimate.
    pending = tool.points
    camera.ParallelProjectionOff()
    camera.SetPosition(0., 0., 20.)
    camera.SetFocalPoint(0., 0., 30.)
    draw()
    assert not overlay.pixels and tool.points == pending
    mark(90, 100)
    assert notices and tool.points == pending
    camera.SetPosition(0., 0., 10.)
    camera.SetFocalPoint(0., 0., 0.)
    camera.ParallelProjectionOn()
    draw()
    assert overlay.pixels
    tool.clear()
    draw()
    assert not any(actor.GetVisibility() for actor in overlay.actors)
    tool.button.click()
    window.Finalize()
