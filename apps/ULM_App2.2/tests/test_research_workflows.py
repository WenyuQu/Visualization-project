"""Contract checks for the research tools. Use small recordings with explicit truth."""

import json

import numpy as np
import pytest
from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from ulmvis.app import direction_maps, directions, inspector, projects, workbench
from ulmvis.app.distance_tool import clear_caption
from ulmvis.app.measurements import csv_text
from ulmvis.app.planar_canvas import BLUE, GOLD, palette


@pytest.mark.parametrize("axis", [[0, 0, 0], [0, 1], [2, 3, np.nan], [0, np.inf, 0]])
def test_invalid_unit(axis):
    with pytest.raises(ValueError):
        directions.unit_vector(axis, 3)


def sample():
    rows = np.zeros(6, dtype=[("uid", "i4"), ("p", "f8", 3), ("hue", "u1")])
    rows["p"] = [[0, 0, 0], [0.3, 0, 0], [0.1, 0.2, 0], [0.2, 0, 0], [0, 0, 0], [0.1, 0.3, 0]]
    rows["uid"] = [1, 2, 3, 1, 2, 3]
    rows["hue"] = [0, 1, 2] * 2
    return rows


def test_sign_follows_world_axis():
    rows = sample()
    before = rows.copy()
    signs = directions.directional_labels(rows, [-3, 0, 0])
    assert signs.tolist() == [2, 1, 0, 2]
    assert np.array_equal(rows, before)
    c, _ = palette(np.array([[1.0, -2.0], [-2.0, 4.0]]), "direction", [1, 0])
    assert np.array_equal(c, [GOLD, BLUE])


@pytest.mark.parametrize("metric", ["Net", "Total", "Positive", "Negative", "Balanced"])
def test_all_views_elect_same_individual_tracks(metric):
    r = sample()
    opts = dict(
        direction_maps.defaults(r["p"], "XYZ"),
        bin_um=1000,
        metric=metric,
        x=[0],
        y=[0],
        z=[0],
        thickness=2,
        direction_axis=[1, 0, 0],
    )
    meta, g = direction_maps.compute(r["p"], r["uid"], "XYZ", opts, hues=r["hue"])
    assert meta["counts"]["uncertain"] == 1
    assert [p["normal"] for p in meta["panels"]] == ["Y", "X", "Z"]
    for p in meta["panels"]:
        hits = directions.contributors(r["p"], r["uid"], meta, p, 0, 0, hues=r["hue"])
        assert sorted(hits) == [(0, 1), (1, -1)]
        assert int(g[p["key"] + "_positive"].sum()) == int(g[p["key"] + "_negative"].sum()) == 1


def test_lattice_selection_uses_vertical_flip():
    p = dict(
        key="A",
        extent_mm=[0.0, 2.0, 0.0, 2.0],
        preview_box=[0.2, 0.2, 0.8, 0.8],
        preview_limits=[0.0, 2.0, 2.0, 0.0],
    )
    g = dict(A_positive=np.array([[2, 3], [1, 0]]), A_negative=np.zeros((2, 2), int))
    assert directions.map_bin(dict(panels=[p]), g, 0.6, 0.3)[1:] == (1, 0, 3, 0)
    assert directions.map_bin(dict(panels=[p]), g, 0.1, 0.3) is None


def test_gaps_never_contribute_to_speed():
    data = inspector.analyse([7, 8, 11, 12], [[0, 0], [3, 4], [30, 40], [30, 41]], 100, 7)
    assert data["path"] == 6
    assert data["gaps"].tolist() == [0, 0, 2, 0]
    np.testing.assert_allclose(data["speed"], [np.nan, 500, np.nan, 100], equal_nan=True)
    np.testing.assert_allclose(data["time"], [0, 0.01, 0.04, 0.05])


def test_missing_speed():
    assert np.isnan(inspector.analyse([3], [[1, 2, 3]], 20)["speed"][0])


@pytest.mark.parametrize("name", ["../a", "C:/remote", "..", "a/b", ""])
def test_project_does_not_select_arbitrary_path(name, tmp_path):
    path = tmp_path / "project.json"
    projects.write(path, dict(schema=projects.SCHEMA, run=name))
    with pytest.raises(ValueError):
        projects.read(path)


def test_project_digest_checks_file_contents(tmp_path):
    (tmp_path / "bubbles.json").write_text(json.dumps({"files": [{"cache": "sample", "fps": 33}]}))
    p = tmp_path / "sample"
    p.write_bytes(b"0123")
    a = projects.identity(tmp_path, False)
    p.write_bytes(b"0213")
    assert projects.identity(tmp_path, False) != a


def test_source_inspection_and_install_do_not_execute(monkeypatch, tmp_path):
    p = tmp_path / "method.py"
    p.write_text(
        'raise AssertionError("Never import when browsing")\ndef reconstruct(job): return job\n'
    )
    content, digest = workbench.inspect_code(p)
    monkeypatch.setattr(workbench.plugins, "directory", lambda: tmp_path / "plugins")
    workbench.install(p, content)
    assert workbench.plugins.identify("method")["sha256"] == digest
    with pytest.raises(FileExistsError):
        workbench.install(p, content)
    p.write_text("def wrong(job): pass")
    with pytest.raises(ValueError):
        workbench.inspect_code(p)


def test_csv_and_crowded_captions():
    assert csv_text("=1+2") == "'=1+2"
    boxes = []
    a = clear_caption(55, 55, 20, 8, 200, boxes)
    b = clear_caption(57, 56, 20, 8, 200, boxes)
    assert abs(a[1] - b[1]) > 16


def test_known_parallel_surfaces():
    import pyvista as pv

    from ulmvis.app.comparison import geometry

    one = pv.Plane(center=(0, 0, 0), i_resolution=2, j_resolution=2)
    two = pv.Plane(center=(0, 0, 0.2), i_resolution=3, j_resolution=3)
    for a, b in ((one, two), (two, one)):
        data = geometry(a, b)
        assert data["area_mm2"] == pytest.approx(1.0)
        assert data["median_mm"] == pytest.approx(0.2, abs=2e-6)
        assert data["p95_mm"] == pytest.approx(0.2, abs=2e-6)


def test_unreadable_choices_do_not_enable_plugins(tmp_path, monkeypatch):
    monkeypatch.setattr(workbench.plugins, "directory", lambda: tmp_path)
    monkeypatch.setattr(workbench.plugins, "installed", lambda: {"demo": tmp_path / "demo.py"})
    prefs = tmp_path / ".disabled.json"
    assert "demo" in workbench.enabled()
    for broken in ("[", "null", "{}", "[1]"):
        prefs.write_text(broken)
        assert not workbench.enabled()
    prefs.write_text('["demo"]')
    assert not workbench.enabled()


def test_planar_session_roundtrip(tmp_path, monkeypatch):
    from ulmvis.app import quick_guide

    monkeypatch.setattr(
        quick_guide,
        "guide_settings",
        lambda: C.QSettings(str(tmp_path / "tour.ini"), C.QSettings.Format.IniFormat),
    )
    from ulmvis.app.planar_viewer import PlanarViewer

    app = W.QApplication.instance() or W.QApplication([])
    info = dict(
        cache="a.npz",
        first=1,
        last=3,
        name="small",
        axis="Y",
        tracks=2,
        positions=4,
        fps=400.0,
        raw_columns=False,
    )
    (tmp_path / "bubbles.json").write_text(
        json.dumps(dict(files=[info, dict(info, name="second", cache="b.npz", first=10, last=12)]))
    )
    np.savez(
        tmp_path / "a.npz",
        xy=np.array([[0, 0], [1, 1], [1, 2], [0, 0]], float),
        frame=np.array([1, 1, 2, 3]),
        group=np.array([0, 1, 0, 1]),
        ids=np.array([10, 22]),
        velocity=np.array([[1, 2], [-1, -1]], float),
    )
    with np.load(tmp_path / "a.npz") as stored:
        second = dict(stored)
    second["frame"] = second["frame"] + 9
    np.savez(tmp_path / "b.npz", **second)
    v = PlanarViewer(tmp_path, "trial", tmp_path)
    v.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
    v.show()
    app.processEvents()
    try:
        v.playing(False)
        v.measure.button.click()
        for p in ((1, 1), (3, 1), (2, 1), (2, 2)):
            v.measure.add(p)
        v.measure.button.click()
        v.axis_box.choose(1)
        v.seek(2)
        c = v.research
        state = projects.snapshot(c)
        c.records.load([])
        v.seek(1)
        projects.apply(c, state)
        assert v.canvas.frame == 2 and len(c.records.all()) == 2 and v.axis_box.index == 1
        assert not v.timer.isActive()
        wrong = dict(state, signatures={})
        with pytest.raises(ValueError):
            projects.apply(c, wrong)
        assert projects.snapshot(c) == state
        v.file.setCurrentIndex(1)
        assert c.past[-1]["file"] == 1 and c.past[-1]["frame"] == 2
        assert c.location()["frame"] == 10 and c.location()["file"] == 2
        projects.validate(c, projects.snapshot(c))
        c.history(-1)
        assert v.file.currentIndex() == 0
        c.history(1)
        assert v.file.currentIndex() == 1
        projects.validate(c, projects.snapshot(c))
    finally:
        v.close()


def test_measurement_sync_keeps_a_previous_value():
    from types import SimpleNamespace

    from ulmvis.app.comparison import Pair

    line = {"name": "test", "visible": True}
    owner = SimpleNamespace(
        location=lambda: dict(file=1, frame=10),
        spatial=True,
        v=SimpleNamespace(playing=False),
        records=SimpleNamespace(all=lambda: [line]),
    )
    previous = Pair.snapshot(owner)
    line["visible"] = False
    assert previous != Pair.snapshot(owner)


def test_map_direction_survives_reopening(tmp_path):
    from types import SimpleNamespace

    from ulmvis.app.direction_dialog import DirectionDialog

    app = W.QApplication.instance() or W.QApplication([])
    parent = W.QWidget()
    parent.axis_box = directions.DirectionBox("XZ")
    parent.research = SimpleNamespace(maps={})

    def create():
        return DirectionDialog(
            parent, np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([0, 0]), "XZ", tmp_path, "test"
        )

    first = create()
    first.axis.choose(1)
    first.legacy.setChecked(True)
    parent.research.maps["test"] = first.options()
    second = create()
    assert second.axis.index == 1 and second.legacy.isChecked()
    parent.axis_box.set_axis([-1.0, 0.0])
    third = create()
    assert third.axis.state() == [-1.0, 0.0] and not third.legacy.isChecked()
    app.processEvents()
    parent.deleteLater()
