"""Branch grouping belongs to Flow direction in both 3D colour menus."""
from types import SimpleNamespace

import pytest
from PySide6 import QtCore as C, QtWidgets as W

from ulmvis.app import palette_progress
from ulmvis.app.film_widgets import Combo
from ulmvis.measured.styles import COLOURS


@pytest.fixture(scope="module")
def app():
    return W.QApplication.instance() or W.QApplication([])


@pytest.mark.parametrize("initial", ["direction", "branch", "speed"])
def test_direction_switch_and_speed_are_independent(app, initial):
    panel = W.QWidget()
    panel.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
    layout = W.QVBoxLayout(panel)
    picker = Combo(COLOURS)
    layout.addWidget(picker)
    box = palette_progress.BranchColours(picker, initial)
    layout.addWidget(box)
    panel.show()
    try:
        assert picker.count() == 2 and picker.findData("branch") == -1
        assert box.isVisible() == (initial != "speed")
        assert box.isChecked() == (initial == "branch")
        assert box.mode() == initial
        picker.setCurrentIndex(picker.findData("direction"))
        box.setChecked(True)
        assert box.mode() == "branch" and picker.currentData() == "direction"
        picker.setCurrentIndex(picker.findData("speed"))
        assert not box.isVisible() and box.mode() == "speed"
        picker.setCurrentIndex(picker.findData("direction"))
        assert box.isVisible() and box.mode() == "branch"
        box.click()
        assert box.mode() == "direction"
    finally:
        panel.close()


def test_cancel_returns_to_individual_directions_without_a_second_signal(app, monkeypatch):
    picker = W.QComboBox()
    for name, key in COLOURS:
        picker.addItem(name, key)
    box = palette_progress.BranchColours(picker, "direction")
    calls = []
    box.toggled.connect(calls.append)
    monkeypatch.setattr(palette_progress, "prepare_palette", lambda *_: False)
    box.click()
    assert not box.prepare(None, SimpleNamespace(palette=None))
    assert not box.isChecked() and box.mode() == "direction"
    assert calls == [True]
