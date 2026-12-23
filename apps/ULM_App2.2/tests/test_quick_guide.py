"""Regression checks for the shared in-window guide."""
import pytest

from PySide6 import QtCore as C, QtTest, QtWidgets as W

from ulmvis.app import quick_guide as guide


@pytest.fixture(scope="module")
def app():
    return W.QApplication.instance() or W.QApplication([])


def check_card(tour):
    assert tour.isVisible()
    assert tour.rect().contains(tour.card.geometry())
    for item in (tour.title, tour.body, tour.skip, tour.next, tour.pdf):
        assert item.isVisible() and tour.card.rect().contains(item.geometry())
    for label in (tour.title, tour.body):
        assert label.height() >= label.heightForWidth(label.width())
    assert not tour.arrow.isEmpty()


@pytest.mark.parametrize("page", ["viewer", "launcher", "film"])
def test_repeated_guide_layout_and_navigation(app, tmp_path, monkeypatch, page):
    settings = C.QSettings(str(tmp_path/"guide.ini"), C.QSettings.Format.IniFormat)
    monkeypatch.setattr(guide, "guide_settings", lambda: settings)
    window = W.QWidget()
    window.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(1200, 740)
    button = guide.GuideButton(page, window)
    button.move(20, 10)
    target = W.QPushButton("Target", window)
    target.setGeometry(520, 310, 140, 40)
    button.set_steps((
        guide.Step(target, "Move around the recording",
                   "<b>Left-drag</b> to rotate. Scroll to zoom. Press F1 to replay the guide."),
        guide.Step(target, "Measure a straight line in the current view",
                   "Right-click to mark a point. " * 12),
    ))
    window.show()
    app.processEvents()
    app.processEvents()
    tour = button.tour
    check_card(tour)
    original = tour.card.size()
    # The viewer requests layout repeatedly while updating its playback labels.
    for _ in range(350):
        tour.place()
    app.processEvents()
    assert tour.card.size() == original
    check_card(tour)
    tour.next.click()
    app.processEvents()
    check_card(tour)
    assert tour.card.height() > original.height()
    assert tour.back.isVisible() and tour.next.text() == "Done"
    tour.back.click()
    window.resize(920, 610)
    app.processEvents()
    app.processEvents()
    assert tour.card.size() == original
    check_card(tour)
    tour.skip.click()
    assert not tour.isVisible()
    button.click()
    app.processEvents()
    check_card(tour)
    QtTest.QTest.keyClick(tour.next, C.Qt.Key.Key_Escape)
    assert not tour.isVisible()
    window.close()
    window.deleteLater()
