"""Save a camera once and revisit it in any rendering style."""
from __future__ import annotations

from PySide6.QtCore import QPoint, QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QInputDialog, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QSizePolicy, QToolButton,
    QVBoxLayout, QWidget,
)

from .bookmark_store import BookmarkStore, camera_view, recording_key
from .camera_motion import half_height


def capture(v):
    cam = v.plotter.camera
    return camera_view(dict(
        position=cam.GetPosition(), target=cam.GetFocalPoint(), up=cam.GetViewUp(),
        height_mm=2. * half_height(cam),
        focus=None if v._focus_point is None else list(map(float, v._focus_point)),
        viewport=v.plotter.renderer.GetSize(),
    ))


def restore(v, state):
    view = camera_view(state)
    v.restore_camera(view)
    return view


def note(text=""):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setObjectName("help")
    label.setWordWrap(True)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return label


class Bookmarks:
    def __init__(self, viewer, side, path):
        self.v = viewer
        self.store = BookmarkStore(path, recording_key(viewer.data.data.meta))
        self.fold = QToolButton()
        self.fold.setObjectName("fold")
        self.fold.setCheckable(True)
        self.fold.setText("View bookmarks")
        self.fold.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.fold.setToolTip("Return to the same view in any style.")
        side.addWidget(self.fold)
        self.body = QWidget()
        self.body.setObjectName("clear")
        side.addWidget(self.body)
        layout = QVBoxLayout(self.body)
        layout.setContentsMargins(0, 0, 0, 3)
        layout.setSpacing(7)
        layout.addWidget(note("Save a camera angle, zoom and focus. Restore it in any style without changing playback."))
        self.save = QPushButton("Save current view…")
        self.save.clicked.connect(lambda: self.edit("add"))
        layout.addWidget(self.save)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list.setFixedHeight(116)
        self.list.setStyleSheet("""
            QListWidget { background:#12111c; border:1px solid #443e51; border-radius:6px; padding:3px; }
            QListWidget::item { padding:5px 7px; border-radius:4px; }
            QListWidget::item:selected { background:#493c28; color:#ffe197; }
        """)
        self.list.currentRowChanged.connect(self.describe)
        self.list.itemActivated.connect(lambda _: self.recall())
        self.list.setToolTip("Double-click to restore. Close and reopen this section to refresh the list.")
        layout.addWidget(self.list)
        self.details = note()
        layout.addWidget(self.details)
        self.open = QPushButton("Restore view")
        self.open.setStyleSheet("QPushButton:enabled { color:#ffe197; border-color:#947644; }")
        self.open.clicked.connect(self.recall)
        layout.addWidget(self.open)
        row = QHBoxLayout()
        row.setSpacing(5)
        self.modify = []
        for title, action in (("Update", "update"), ("Rename", "rename"), ("Delete", "delete")):
            button = QPushButton(title)
            button.setStyleSheet("QPushButton { padding:5px 3px; }")
            button.clicked.connect(lambda _=False, op=action: self.edit(op))
            row.addWidget(button, 1)
            self.modify.append(button)
        self.modify[0].setToolTip("Save the current camera and focus over this bookmark.")
        layout.addLayout(row)
        self.status = note()
        self.status.setStyleSheet("color:#ffdb95")
        self.status.setToolTip(str(path))
        layout.addWidget(self.status)
        self.fold.toggled.connect(self.expand)
        self.expand(False)

    def expand(self, active):
        self.body.setVisible(active)
        self.fold.setArrowType(Qt.ArrowType.DownArrow if active else Qt.ArrowType.RightArrow)
        if active:
            self.refresh()
            QTimer.singleShot(0, self.body, self.reveal)

    def reveal(self):
        if self.fold.isChecked():
            scroll = self.v.side_scroll
            top = self.fold.mapTo(scroll.widget(), QPoint()).y()
            scroll.verticalScrollBar().setValue(max(0, top-8))

    def current(self):
        row = self.list.currentItem()
        return None if row is None else row.data(Qt.ItemDataRole.UserRole)

    def refresh(self, selected=None):
        if selected is None and self.current() is not None:
            selected = self.current()["id"]
        self.status.clear()
        self.save.setEnabled(True)
        try:
            items = self.store.views()
        except (OSError, ValueError) as exc:
            items = []
            self.status.setText(str(exc))
            self.save.setEnabled(False)
        with QSignalBlocker(self.list):
            self.list.clear()
            index = 0
            for i, item in enumerate(items):
                row = QListWidgetItem(item["name"])
                row.setToolTip(item["name"])
                row.setData(Qt.ItemDataRole.UserRole, item)
                self.list.addItem(row)
                if item["id"] == selected:
                    index = i
            self.list.setCurrentRow(index if items else -1)
        self.list.setVisible(bool(items))
        self.describe()

    def describe(self, *_):
        item = self.current()
        for button in self.modify:
            button.setEnabled(item is not None)
        self.open.setEnabled(False)
        if item is None:
            self.details.setText("No saved views for this recording.")
            return
        try:
            s = camera_view(item["view"])
        except ValueError as exc:
            self.details.setText(str(exc))
            return
        width, height = s["viewport"]
        focus = " · Focus saved" if s["focus"] is not None else ""
        self.details.setText(f"View height {s['height_mm']:.4g} mm{focus}\n"
                             f"Saved at {width} × {height} px")
        self.open.setEnabled(True)

    def recall(self):
        item = self.current()
        if item is None:
            return
        try:
            latest = next((i for i in self.store.views() if i["id"] == item["id"]), None)
            if latest != item:
                self.refresh()
                self.status.setText("The saved views changed. Select a view again.")
                return
            s = restore(self.v, item["view"])
            width, height = s["viewport"]
            w, h = self.v.plotter.renderer.GetSize()
            message = "View restored"
            if w*height != width*h:
                message += "\nThe window shape changed. Vertical framing is preserved."
            self.status.setText(message)
            QTimer.singleShot(0, self.body, self.reveal)
        except (OSError, ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def edit(self, action):
        original = self.current()
        if action != "add" and original is None:
            return
        v = self.v
        try:
            state = None
            if action in ("add", "update"):
                v._stop_motion()
                state = capture(v)
            name = None
            if action in ("add", "rename"):
                names = {self.list.item(i).text().casefold() for i in range(self.list.count())}
                number = 1
                while f"view {number}" in names:
                    number += 1
                initial = original["name"] if action == "rename" else f"View {number}"
                name, ok = QInputDialog.getText(v, "Save view" if action == "add" else "Rename view",
                                               "Bookmark name", text=initial)
                if not ok:
                    return
            else:
                question = ("Replace this bookmark with the current camera and focus?"
                            if action == "update" else "Delete this bookmark? The recording and exports will stay in place.")
                answer = QMessageBox.question(v, original["name"], question,
                                              QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                              QMessageBox.StandardButton.Cancel)
                if answer != QMessageBox.StandardButton.Yes:
                    return
            key = self.store.change(action, original=original, name=name, view=state)
            if state is not None:
                # Keep this framing when the next style uses a different projection.
                v._at_preset = False
            self.refresh(key)
            self.status.setText({"add":"View saved", "rename":"View renamed", "update":"View updated",
                                 "delete":"Bookmark deleted"}[action])
            QTimer.singleShot(0, self.body, self.reveal)
        except (OSError, ValueError, RuntimeError) as exc:
            self.refresh()
            self.status.setText(str(exc))
