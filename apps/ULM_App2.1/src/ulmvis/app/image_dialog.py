"""One image command for both viewers. Show print controls only for a figure."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import os

from PySide6 import QtCore as C, QtWidgets as W

from . import publication

Q = C.Qt

CURRENT = "Current view"
PRESETS = {
    CURRENT: "Keep the visible overlays and framing.",
    "Scientific": "Include the frame, colour key, scale bar and visible measurements.",
    "Presentation": "Show the scale bar only.",
    "Clean": "Omit the scale bar, legend and measurements.",
}

STYLE = """
QDialog { background:#151723; color:#f4f5fa; }
QLabel, QCheckBox, QWidget#options { background:transparent; color:#c0c6d8; font:10pt 'Segoe UI'; }
QLabel#hint { color:#9eaac2; font-size:13px; }
QLabel#context { color:#88e3d4; font-weight:600; }
QFrame#rule { background:#34394a; border:none; }
QLineEdit, QComboBox, QPushButton {
    border:1px solid #40475c; background:#222637; color:#f2f5fc;
    border-radius:5px; padding:6px 9px; min-height:20px; font:10pt 'Segoe UI';
}
QLineEdit:focus, QComboBox:focus, QPushButton:hover { border-color:#91cabd; }
QLineEdit:read-only { background:#191d2b; color:#afbbd1; }
QPushButton#save { background:#f3ce84; color:#191722; font-weight:600; border-color:#f3ce84; }
QPushButton#save:hover { background:#ffdfa0; }
QPushButton#save:disabled { background:#403d3b; color:#aaa9a5; border-color:#545456; }
QComboBox QAbstractItemView { background:#212638; color:#f3f5ff; selection-background-color:#385066; }
"""


def sizes_for(width: int, height: int) -> list[tuple[int, int]]:
    """Preserve aspect where the figure renderer supports it, even on wide screens."""
    aspect = width / max(1, height)
    choices = []
    for target in (2160, 1080):
        w = round(target * aspect)
        h = target
        if w > 8192:
            w, h = 8192, round(8192 / aspect)
        if w >= 320 and h >= 240 and (w, h) not in choices:
            choices.append((w, h))
    for size in ((3840, 2160), (1920, 1080), (2400, 2400)):
        if size not in choices:
            choices.append(size)
    return choices


def output_name(text: str, extension: str) -> str:
    name = text.strip()
    if Path(name).suffix.lower() in {".png", ".tif", ".tiff"}:
        name = name[: -len(Path(name).suffix)]
    if (
        not name
        or name in {".", ".."}
        or name.endswith((" ", "."))
        or any(ch in '<>:"/\\|?*' or ord(ch) < 32 for ch in name)
        or (hasattr(os, "isreserved") and os.isreserved(name))
    ):
        raise ValueError("Enter a valid file name. Use Browse to change the folder.")
    return name + extension


def combo(items):
    box = W.QComboBox()
    box.addItems(list(items))
    box.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Fixed)
    return box


def button(text):
    b = W.QPushButton(text)
    b.setAutoDefault(False)
    return b


class FolderField(W.QLineEdit):
    """Keep the drive and final folder visible on narrow displays."""

    def show_path(self, directory):
        self.setToolTip(str(directory))
        self.setText(
            self.fontMetrics().elidedText(
                self.toolTip(), Q.TextElideMode.ElideMiddle, max(self.width() - 32, 1)
            )
        )
        self.setCursorPosition(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.show_path(self.toolTip())


class ImageDialog(W.QDialog):
    def __init__(self, owner):
        super().__init__(owner.v)
        self.owner = owner
        self.setWindowTitle("Save image")
        self.setStyleSheet(STYLE)
        self.setWindowFlag(Q.WindowType.WindowContextHelpButtonHint, False)
        self.setMinimumWidth(480)
        self.setSizeGripEnabled(False)
        v = owner.v
        canvas = v.plotter if owner.spatial else v.canvas
        self.directory = Path(getattr(owner, "image_folder", owner.folder))
        if not self.directory.is_dir():
            self.directory = owner.folder

        body = W.QVBoxLayout(self)
        body.setContentsMargins(20, 18, 20, 18)
        body.setSpacing(13)
        top = W.QHBoxLayout()
        body.addLayout(top)
        mark = owner.location()
        frame = mark["frame"] + mark.get("phase", 0)
        dim = "3D" if owner.spatial else "2D"
        self.context = W.QLabel(f"{dim}   ·   Frame {frame:g}")
        self.context.setObjectName("context")
        top.addWidget(self.context)
        top.addStretch()
        self.resolution = W.QLabel()
        self.resolution.setObjectName("hint")
        top.addWidget(self.resolution)
        if owner.spatial:
            self.original = tuple(canvas.renderer.GetSize())
        else:
            self.original = (2 * canvas.width(), 2 * canvas.height())
        self.preset = combo([CURRENT] if owner.raw else PRESETS)
        self.description = W.QLabel()
        self.description.setObjectName("hint")
        self.description.setWordWrap(True)
        self.description.setMinimumWidth(320)

        def row(layout, title, field, extra=None):
            line = W.QHBoxLayout()
            line.setSpacing(9)
            lab = W.QLabel(title)
            lab.setFixedWidth(83)
            lab.setBuddy(field)
            line.addWidget(lab)
            line.addWidget(field, 1)
            if extra:
                extra.setFixedWidth(102)
                line.addWidget(extra)
            layout.addLayout(line)

        row(body, "Preset", self.preset)
        self.description.setContentsMargins(92, 0, 0, 0)
        body.addWidget(self.description)
        self.advanced = W.QWidget()
        self.advanced.setObjectName("options")
        options = W.QVBoxLayout(self.advanced)
        options.setContentsMargins(0, 0, 0, 0)
        options.setSpacing(12)
        self.pixels = combo([])
        w, h = canvas.width(), canvas.height()
        for x, y in sizes_for(w, h):
            ratio = (
                "   ·   current aspect"
                if abs(x - y * w / max(1, h)) <= max(1, w / max(1, h))
                else ""
            )
            self.pixels.addItem(f"{x} × {y}" + ratio, (x, y))
        self.dpi = combo(["300 dpi", "600 dpi", "150 dpi"])
        self.dpi.setToolTip("Print density changes the print size. Pixels control image detail.")
        row(options, "Size", self.pixels, self.dpi)
        self.background = combo(
            ["Native", "White · flat colour key", "Transparent · flat colour key"]
        )
        self.background.setToolTip(
            "White and transparent replace a uniform dark background. Keep Native for blended edges."
        )
        row(options, "Background", self.background)
        self.project = W.QCheckBox("Save project beside the image (.ulm.json)")
        self.project.setToolTip("Reopen the scene with Ctrl+O and the same local run cache.")
        self.project.setChecked(True)
        check = W.QHBoxLayout()
        check.addSpacing(92)
        check.addWidget(self.project, 1)
        options.addLayout(check)
        body.addWidget(self.advanced)
        line = W.QFrame()
        line.setObjectName("rule")
        line.setFixedHeight(1)
        body.addWidget(line)
        stem = f"{'view' if owner.spatial else 'plane'}_{datetime.now():%Y%m%d_%H%M%S}"
        name = stem
        count = 1
        while any((self.directory / (name + s)).exists() for s in (".png", ".tif", ".ulm.json")):
            count += 1
            name = f"{stem}_{count}"
        self.name = W.QLineEdit(name)
        self.format = combo(["PNG", "TIFF"])
        row(body, "File name", self.name, self.format)
        self.folder = FolderField()
        self.folder.setReadOnly(True)
        self.browse = button("Browse…")
        self.browse.clicked.connect(self.pick_folder)
        row(body, "Folder", self.folder, self.browse)
        self.show_folder()
        buttons = W.QHBoxLayout()
        buttons.setContentsMargins(0, 5, 0, 0)
        buttons.addStretch()
        cancel = button("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.save = button("")
        self.save.setObjectName("save")
        self.save.setDefault(True)
        self.save.setMinimumWidth(108)
        self.save.clicked.connect(self.save_file)
        buttons.addWidget(self.save)
        body.addLayout(buttons)
        self.preset.currentIndexChanged.connect(self.refresh)
        self.pixels.currentIndexChanged.connect(self.refresh)
        self.format.currentIndexChanged.connect(self.refresh)
        self.name.textChanged.connect(lambda text: self.save.setEnabled(bool(text.strip())))
        self.refresh()
        self.name.setFocus()
        self.name.selectAll()

    def show_folder(self):
        self.folder.show_path(self.directory)

    def pick_folder(self):
        path = W.QFileDialog.getExistingDirectory(self, "Choose image folder", str(self.directory))
        if path:
            self.directory = Path(path)
            self.show_folder()

    def refresh(self):
        mode = self.preset.currentText()
        custom = mode != CURRENT
        self.advanced.setVisible(custom)
        self.description.setText(
            PRESETS[mode]
            if not self.owner.raw
            else "Measured points only. Leave this view to use figure presets."
        )
        x, y = self.pixels.currentData() if custom else self.original
        self.resolution.setText(f"{x} × {y} px")
        self.save.setText("Save " + self.format.currentText())
        self.layout().activate()
        self.adjustSize()

    def save_file(self):
        try:
            suffix = ".png" if self.format.currentText() == "PNG" else ".tif"
            path = self.directory / output_name(self.name.text(), suffix)
            mode = self.preset.currentText()
            if path.exists():
                raise FileExistsError("This file already exists. Choose another name.")
            W.QApplication.setOverrideCursor(Q.CursorShape.WaitCursor)
            try:
                if mode == CURRENT:
                    publication.current_view(self.owner, path)
                else:
                    publication.figure(
                        self.owner,
                        path,
                        self.pixels.currentData(),
                        mode,
                        self.background.currentText(),
                        int(self.dpi.currentText().split()[0]),
                        save_project=self.project.isChecked(),
                    )
            finally:
                W.QApplication.restoreOverrideCursor()
        except Exception as exc:
            from .validation import explain
            W.QMessageBox.warning(self, "Cannot save image", explain(exc))
            return
        self.owner.image_folder = self.directory
        self.accept()


@contextmanager
def frozen_frame(owner):
    """Hold the exact displayed phase, including a linked pair, without seeking."""
    pair = owner.peer
    views = (pair.a, pair.b) if pair else (owner,)
    ticking = bool(pair and pair.clock.isActive())
    active = [c for c in views if c.v.timer.isActive()]
    held = owner.held
    owner.held = False
    if ticking:
        pair.clock.stop()
    for c in active:
        if c.spatial:
            c.v._stop_motion()
        c.v.timer.stop()
    try:
        yield
    finally:
        for c in active:
            if c.spatial:
                c.v.anchor()
            else:
                c.v.reset_clock()
            c.v.timer.start()
        if ticking and not pair.stopped:
            pair.clock.start()
        if held:
            owner.raw_mode(False)


def save_image(owner):
    with frozen_frame(owner):
        dlg = ImageDialog(owner)
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()
