"""Single-view ruler, optional 3D picks and recorded measurements."""
import csv
from types import SimpleNamespace

import numpy as np
import pytest
from ulmvis.measured.styles import LOOKS
from PySide6 import QtCore as C, QtWidgets as W

from ulmvis.app.distance_tool import DistanceTool
from ulmvis.app.measurements import Measurements
from ulmvis.app.run_viewer import RunViewer


@pytest.fixture(scope="module")
def qt():
    return W.QApplication.instance() or W.QApplication([])


@pytest.fixture
def session(qt):
    view = W.QWidget()
    tool = view.measure = DistanceTool(3, has_surface=True)
    view._plane_at_pick = (0, 0, 1, 0)
    owner = SimpleNamespace(
        v=view, spatial=True, name="test", pause=lambda: None,
        location=lambda: {"frame": 2, "file": "f", "plane": [0, 0, 1, 0]},
    )
    records = Measurements(owner)
    tool.button.click()
    yield tool, records
    tool.close()
    tool.button.close()
    view.close()


@pytest.mark.parametrize("mesh", [True, False])
@pytest.mark.parametrize("active", [True, False])
def test_flow_keeps_free_ruler_and_pending_point(qt, mesh, active):
    t = DistanceTool(3, has_surface=mesh)
    t.button.setChecked(active)
    if active:
        t.add((1, 2, 3))
    pending = t.points
    for enabled in (True, True, False, True):
        t.set_flow_mode(enabled)
        assert t.active == active and t.points == pending and t.projected
        assert t.target.currentData() == "plane" and t.target.model().item(0).isEnabled()
        assert ("orthographic" in t.note.text()) == enabled
        assert "target plane" not in t.overlay_label
    t.button.setChecked(False)
    assert not t.points


def test_existing_3d_pair_survives_projection_change(session):
    t, m = session
    t.target.setCurrentIndex(t.target.findData("bubble"))
    t.add((0, 0, 0), "A")
    t.add((3, 4, 12), "B")
    pair = m.all()
    m.drag = 1
    t.set_flow_mode(True)
    assert m.drag is None and t.length == 13 and m.visible(pair[0])
    t.set_flow_mode(False)
    assert m.all() == pair and t.target.currentData() == "bubble" and t.length == 13
    t.target.setCurrentIndex(t.target.findData("plane"))
    assert m.saved == pair and not t.points and t.projected


def test_advanced_flow_uses_hits_only_and_keeps_focus_off(session):
    t, m = session
    t.set_flow_mode(True)
    t.target.setCurrentIndex(t.target.findData("bubble"))
    v = SimpleNamespace(look="spectral", measure=t)
    v._can_pick = lambda b: RunViewer._can_pick(v, b)
    v._measurement_hit = lambda p, pick: None if p is None else (p, "Bubble")
    RunViewer._measure_click(v, C.Qt.MouseButton.RightButton, None, None)
    RunViewer._measure_click(v, C.Qt.MouseButton.LeftButton, (5, 6, 2), None)
    assert not t.points
    for p in ((0, 0, 0), (0, 0, 2)):
        RunViewer._measure_click(v, C.Qt.MouseButton.RightButton, p, None)
    assert t.length == 2 and m.active()["method"] == "bubble"
    m.drag = 1
    m.finish_drag((3, 4, 12), "Bubble")
    assert t.length == 13
    m.undo()
    assert t.length == 2 and not t.projected


def test_plane_records_survive_switch_export_and_undo(session, tmp_path):
    t, m = session
    t.add((0, 0, 0))
    t.add((3, 4, 0))
    original = m.all()
    t.set_flow_mode(True)
    assert t.length == 5 and m.visible(m.active())
    t.target.setCurrentIndex(t.target.findData("bubble"))
    assert not t.points and m.saved == original
    assert m.visible(m.saved[0]) and m.saved[0]["visible"]
    t.add((1, 2, 3), "Bubble")
    t.add((1, 2, 5), "Bubble")
    out = tmp_path / "measurements.csv"
    m.export(out)
    with out.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["method"], float(r["distance_mm"])) for r in rows] == [("plane", 5), ("bubble", 2)]
    t.clear_button.click()
    assert not m.all()
    m.undo()
    assert m.saved == original and t.length == 2 and not t.projected
    assert m.visible(m.saved[0]) and m.visible(m.active())
    t.button.click()
    assert not m.visible(m.saved[0]) and m.visible(m.saved[1])
    t.button.click()
    assert all(map(m.visible, m.saved)) and t.projected and not t.points


@pytest.mark.parametrize("completed", [False, True])
def test_undo_on_a_flow_ruler_preserves_projected_points(session, completed):
    t, m = session
    t.add((0, 0, 0))
    if completed:
        t.add((3, 4, 0))
    expected = m.all()
    t.clear_button.click()
    t.set_flow_mode(True)
    m.undo()
    assert t.projected and len(t.points) == 1 + completed and m.all() == expected
    assert m.owner.v._plane_at_pick == (0, 0, 1, 0)
    assert all(map(m.visible, m.all()))
    t.button.click()
    assert not t.points and m.saved == expected and not any(map(m.visible, m.saved))
    t.set_flow_mode(False)
    assert all(map(m.visible, m.saved))


def test_edit_respects_method_when_switching_rows(session, monkeypatch):
    t, m = session
    t.add((0, 0, 0))
    t.add((3, 4, 0))
    t.set_flow_mode(True)
    t.target.setCurrentIndex(t.target.findData("bubble"))
    t.add((2, 2, 3), "Bubble")
    t.add((2, 2, 5), "Bubble")
    expected = m.all()
    t.button.click()
    m.owner.goto = lambda context: None

    def inspect(dialog):
        edit = next(b for b in dialog.findChildren(W.QPushButton) if b.text() == "Edit")
        listing = dialog.findChild(W.QListWidget)
        assert listing.count() == 2 and edit.isEnabled()
        listing.setCurrentRow(1)
        assert edit.isEnabled()
        listing.setCurrentRow(0)
        edit.click()

    monkeypatch.setattr(W.QDialog, "exec", inspect)
    m.dialog()
    assert t.active and t.projected and t.length == 5
    assert m.active() == expected[0] and m.saved == expected[1:]


def test_bubble_hit_never_snaps_to_a_vessel(session):
    tool, _ = session
    tool.target.setCurrentIndex(tool.target.findData("bubble"))
    notices = []
    viewer = SimpleNamespace(
        measure=tool, plotter=SimpleNamespace(devicePixelRatioF=lambda: 1.5),
        _vessel_point=lambda *args, **kwargs: pytest.fail("Unexpected surface pick"),
        _show_focus_notice=lambda point, text: notices.append(text),
    )
    pos = C.QPointF(20, 25)
    assert RunViewer._measurement_hit(viewer, pos, lambda *a, **kw: None) is None
    assert len(notices) == 1 and "bubble" in notices[0]
    xyz = (1., 2., 3.)

    def pick(x, y, radius, *, exact_position):
        assert exact_position and radius == 9
        return xyz, 93

    assert RunViewer._measurement_hit(viewer, pos, pick) == (xyz, "Bubble, frame 93")


@pytest.mark.parametrize("method", ["auto", "surface"])
def test_legacy_3d_lines_can_be_read_but_never_edited_as_plane(session, method, monkeypatch, tmp_path):
    from ulmvis.app.projects import _measurement_index

    t, m = session
    assert t.target.findData(method) == -1
    assert t.target.itemData(_measurement_index(t, method)) == "plane"
    assert _measurement_index(t, "bubble") == t.target.findData("bubble")
    assert _measurement_index(t, "unknown") == -1
    old = dict(name="Historical", points=[[0, 0, 0], [3, 4, 12]], sources=["Surface", "Surface"],
               context=m.owner.location(), visible=True, method=method)
    m.load([old])
    m.owner.goto = lambda context: pytest.fail("A retired measurement cannot become editable")

    def inspect(dialog):
        edit = next(b for b in dialog.findChildren(W.QPushButton) if b.text() == "Edit")
        assert not edit.isEnabled()
        edit.click()

    monkeypatch.setattr(W.QDialog, "exec", inspect)
    m.dialog()
    assert m.all() == [old] and not t.points and t.projected
    out = tmp_path / "historical.csv"
    m.export(out)
    with out.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["method"] == method and float(row["distance_mm"]) == 13
    assert row["source_a"] == row["source_b"] == "Surface"


def test_native_2d_is_independent_of_flow(qt):
    t = DistanceTool(2)
    t.button.click()
    t.add((0, 0))
    t.set_flow_mode(True)
    t.add((3, 4))
    assert t.length == 5 and "2D in-plane" in t.value.text()
    assert t.target.isHidden() and t.shows_method("planar")


@pytest.mark.parametrize("look", [key for _, key in LOOKS])
@pytest.mark.parametrize("field,logical,device", [
    (10., (1000, 800), (1000, 800)),
    (2., (1057, 721), (1321, 901)),
    (.25, (2560, 1440), (3840, 2160)),
])
def test_two_clicks_use_calibrated_projection_at_multiple_depths(
        qt, look, field, logical, device):
    import pyvista as pv
    from vtkmodules.vtkRenderingCore import vtkRenderer, vtkRenderWindow
    from ulmvis.app.camera_motion import half_height
    from ulmvis.app.measurement_overlays import view_pixel, scale_length
    from ulmvis.app.run_viewer import apply_view_camera

    window = vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.SetSize(*device)
    renderer = vtkRenderer()
    window.AddRenderer(renderer)
    camera = pv.Camera()
    renderer.SetActiveCamera(camera)
    center = np.array([4., -2., 17.])
    right, up, toward = axes = np.array([[.8, .6, 0], [-.48, .64, .6], [.36, -.48, .8]])
    shot = SimpleNamespace(axes=axes, height=field, center=center)
    tool = DistanceTool(3)
    tool.set_flow_mode(look == "spectral")
    dpr = round(device[0] / logical[0], 2)
    assert tuple(round(axis*dpr) for axis in logical) == device
    viewer = SimpleNamespace(
        plotter=SimpleNamespace(renderer=renderer, camera=camera, devicePixelRatioF=lambda: dpr),
        data=SimpleNamespace(data=SimpleNamespace(corners=np.array([[-5]*3, [25]*3]))),
        measure=tool, _plane_at_pick=None, look=look,
    )
    try:
        apply_view_camera(viewer, shot, look)
        eye = camera.GetPosition()
        assert bool(camera.GetParallelProjection()) == (look != "spectral")
        tool.button.click()
        apply_view_camera(viewer, shot, look)
        assert camera.GetParallelProjection()
        assert 2 * half_height(camera) == pytest.approx(field)
        assert camera.GetFocalPoint() == pytest.approx(center)
        camera.SetClippingRange(.01, 200.)
        # The two points are 13 units apart in space and 5 in projection.
        # Also translate both along the view axis to check depth invariance.
        unit = field / 10.
        for z in (-3., 0., 3.):
            tool.clear()
            a = center + z * toward - unit * (1.5 * right + 2. * up + 6. * toward)
            b = center + z * toward + unit * (1.5 * right + 2. * up + 6. * toward)
            assert np.linalg.norm(a-b) == pytest.approx(13*unit)
            for point in (a, b):
                xy = np.asarray(view_pixel(renderer, point)) / dpr
                RunViewer._measure_click(viewer, C.Qt.MouseButton.LeftButton, C.QPointF(*xy), None)
            assert tool.length == pytest.approx(5*unit, abs=1e-10, rel=0)
            mm, px = scale_length(field, *device)
            assert tool.length == pytest.approx(.5 * device[1] * mm / px, abs=1e-10, rel=0)
        tool.button.click()
        apply_view_camera(viewer, shot, look)
        assert bool(camera.GetParallelProjection()) == (look != "spectral")
        assert camera.GetPosition() == pytest.approx(eye)
    finally:
        tool.close()
        tool.button.close()
        window.Finalize()


def test_undo_outside_ruler_keeps_flow_lines_in_list(session):
    t, m = session
    t.set_flow_mode(True)
    t.add((0, 0, 0))
    t.add((3, 4, 0))
    t.clear_button.click()
    t.button.click()
    m.undo()
    assert not t.active and not t.points and len(m.saved) == 1
    assert not m.visible(m.saved[0])
    t.button.click()
    assert t.projected and m.visible(m.saved[0])
