"""Check the image dialog, the frame lock and the files written by each route."""

from types import SimpleNamespace

import pytest
from PIL import Image
from PySide6 import QtCore as C, QtWidgets as W

from ulmvis.app import image_dialog as ui, publication


@pytest.mark.parametrize(
    "name", ["", "..", "../data.png", "a/b", "a\\b", "C:\\a.tif", "a:b", "a?b", "a."]
)
def test_reject_unsafe_name(name):
    with pytest.raises(ValueError):
        ui.output_name(name, ".png")


def test_extension_follows_format():
    assert ui.output_name("sample.4.TIFF", ".png") == "sample.4.png"
    assert ui.output_name("vessel 2.png", ".tif") == "vessel 2.tif"


@pytest.mark.parametrize("size", [(1724, 1161), (1920, 1080), (520, 980), (5120, 1000)])
def test_figure_dimensions(size):
    options = ui.sizes_for(*size)
    assert len(set(options)) == len(options)
    w, h = options[0]
    assert w / h == pytest.approx(size[0] / size[1], rel=0.001)
    for w, h in options:
        assert 320 <= w <= 8192 and 240 <= h <= 8192 and w * h <= 34_000_000


def test_quick_image_has_no_project_and_never_overwrites(tmp_path):
    path = tmp_path / "scene.png"
    first = Image.new("RGB", (8, 8), "red")
    publication.store_image(first, path)
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(FileExistsError):
        publication.store_image(Image.new("RGB", (8, 8), "blue"), path)
    with Image.open(path) as result:
        assert result.getpixel((0, 0)) == (255, 0, 0)


def test_protect_existing_companion(tmp_path):
    path = tmp_path / "scene.tif"
    side = path.with_suffix(".ulm.json")
    side.write_text("previous", encoding="utf8")
    with pytest.raises(FileExistsError):
        publication.store_image(Image.new("RGB", (8, 8)), path, {"sample": 1})
    assert not path.exists() and side.read_text(encoding="utf8") == "previous"


def test_broken_project_cannot_leave_partial_output(tmp_path, monkeypatch):
    def fail(path, record):
        path.write_bytes(b"partial")
        raise OSError("full")

    monkeypatch.setattr(publication, "write", fail)
    with pytest.raises(OSError, match="full"):
        publication.store_image(Image.new("RGB", (8, 8)), tmp_path / "a.tif", {"a": 2})
    assert not list(tmp_path.iterdir())


def test_pause_and_restore_both_viewers_on_exception():
    app = W.QApplication.instance() or W.QApplication([])
    events = []

    def view(spatial):
        v = SimpleNamespace(
            timer=C.QTimer(),
            _stop_motion=lambda: events.append("stop"),
            anchor=lambda: events.append("3D"),
            reset_clock=lambda: events.append("2D"),
        )
        return SimpleNamespace(v=v, spatial=spatial, held=False)

    a, b = view(True), view(False)
    a.peer = SimpleNamespace(a=a, b=b, clock=C.QTimer(), stopped=False)
    a.v.timer.start(20)
    b.v.timer.start(40)
    a.peer.clock.start(10)
    timers = [a.v.timer, b.v.timer, a.peer.clock]
    with pytest.raises(ValueError):
        with ui.frozen_frame(a):
            assert not any(t.isActive() for t in timers)
            raise ValueError("cancel")
    assert app and all(t.isActive() for t in timers)
    assert [t.interval() for t in timers] == [20, 40, 10]
    assert events == ["stop", "3D", "2D"]
    for t in timers:
        t.stop()


def test_advanced_options_only_for_figure_presets(tmp_path):
    app = W.QApplication.instance() or W.QApplication([])
    v = W.QWidget()
    v.canvas = W.QWidget(v)
    v.canvas.resize(800, 600)
    c = SimpleNamespace(
        v=v, folder=tmp_path, spatial=False, raw=False, location=lambda: dict(frame=51)
    )
    dlg = ui.ImageDialog(c)
    dlg.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
    dlg.show()
    app.processEvents()
    assert dlg.save.isDefault() and dlg.save.text() == "Save PNG"
    assert dlg.preset.currentText() == "Current view" and not dlg.advanced.isVisible()
    assert dlg.resolution.text() == "1600 × 1200 px"
    small = dlg.height()
    for name in ("Scientific", "Presentation", "Clean"):
        dlg.preset.setCurrentText(name)
        assert dlg.advanced.isVisible() and dlg.height() > small
    dlg.format.setCurrentText("TIFF")
    assert dlg.save.text() == "Save TIFF"
    dlg.preset.setCurrentIndex(0)
    app.processEvents()
    assert not dlg.advanced.isVisible() and dlg.height() == small
    dlg.reject()
    v.close()
