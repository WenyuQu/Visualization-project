"""``ulm-app``: start window. Pick track files, reconstruct (Wenyu), read the measured bubbles, then open the viewer.

Each stage runs as its own process (``QProcess``) so the window stays responsive and a
stage can be cancelled; ``ulmvis.app.pipeline`` holds the stage list and progress rules.
"""
from __future__ import annotations
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from PySide6.QtCore import QProcess, QProcessEnvironment, QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSplitter,
                               QVBoxLayout, QWidget)

from . import pipeline, reconstruction_plugins
from .depth_check import flat_names, three_columns
from .quick_guide import APP_VERSION, GuideButton, Step
from .run_cleanup import DeleteRunJob, use_run
from .validation import explain, file_size

STYLE = """
QWidget { background:#111721; color:#dfe8f4; font-size:14px; }
QGroupBox { border:1px solid #2c3a4f; border-radius:6px; margin-top:14px; padding:10px 8px 8px 8px; }
QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 4px; color:#93a5bb; }
QPushButton, QComboBox, QLineEdit { padding:6px 12px; background:#243247; border:1px solid #40536e; border-radius:4px; }
QPushButton:hover { background:#344860; } QPushButton:disabled { color:#6b7a8f; background:#1a2433; }
QPushButton#primary { background:#2f6fb3; border-color:#4b8fd6; font-weight:600; padding:9px 16px; }
QPushButton#primary:hover { background:#3a80c8; }
QListWidget, QPlainTextEdit { background:#0c1119; border:1px solid #2c3a4f; border-radius:4px; }
QProgressBar { background:#0c1119; border:1px solid #2c3a4f; border-radius:4px; text-align:center; min-height:18px; }
QProgressBar::chunk { background:#3a86d4; border-radius:3px; }
QProgressBar#thin { min-height:6px; max-height:6px; border:none; }
QLabel#muted { color:#93a5bb; font-size:12px; }
"""
ICONS = {"pending": "○", "running": "◐", "done": "✓", "failed": "✗", "cancelled": "■", "skipped": "–"}
COLORS = {"pending": "#6b7a8f", "running": "#4b9be8", "done": "#5fc58a", "failed": "#e5646b", "cancelled": "#d0a24c",
          "skipped": "#6b7a8f"}


def _size(n: int) -> str:
    return f"{n/1024**2:,.0f} MB" if n >= 1024**2 else f"{n/1024:,.0f} KB"


def _clock(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds//3600:d}:{seconds//60 % 60:02d}:{seconds % 60:02d}" if seconds >= 3600 else f"{seconds//60:02d}:{seconds % 60:02d}"


class StageRow:
    def __init__(self, grid: QGridLayout, row: int, stage: pipeline.Stage):
        self.stage = stage
        self.icon = QLabel()
        self.icon.setFixedWidth(22)
        self.title = QLabel(stage.title)
        self.bar = QProgressBar()
        self.bar.setObjectName("thin")
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        self.time = QLabel("")
        self.time.setObjectName("muted")
        self.time.setMinimumWidth(60)
        self.time.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(self.icon, row, 0)
        grid.addWidget(self.title, row, 1)
        grid.addWidget(self.bar, row, 2)
        grid.addWidget(self.time, row, 3)
        self.set("pending")

    def set(self, status: str, fraction: float | None = 0., seconds: float | None = None):
        self.status = status
        self.icon.setText(ICONS[status])
        self.icon.setStyleSheet(f"color:{COLORS[status]}; font-size:16px;")
        self.title.setStyleSheet("font-weight:600;" if status == "running" else f"color:{'#dfe8f4' if status == 'done' else '#b9c6d6'};")
        if status == "running" and fraction is None:
            self.bar.setRange(0, 0)  # busy animation: stage reports no measurable progress
        else:
            self.bar.setRange(0, 1000)
            self.bar.setValue(1000 if status == "done" else round(1000*(fraction or 0)))
        if seconds is not None:
            self.time.setText(_clock(seconds))


class LauncherWindow(QMainWindow):
    def __init__(self, workspace: Path | None = None):
        super().__init__()
        self.setWindowTitle(f"ULMvis {APP_VERSION} | Reconstruct and render")
        self.resize(1500, 900)
        self.setStyleSheet(STYLE)
        self.workspace = workspace
        self.process: QProcess | None = None
        self.run: Path | None = None
        self.queue: list[pipeline.Stage] = []
        self.stage: pipeline.Stage | None = None
        self.parser: pipeline.ProgressParser | None = None
        self.stage_fraction: float | None = 0.
        self.stage_started = self.run_started = 0.
        self.buffer = b""
        self.cancelling = False
        self.viewers = []
        self._preload = self._opening = None
        self._close_after_open = False
        QTimer.singleShot(140, self, self._preload_viewer)
        self._run_lease = None
        self.delete_job = None
        self._close_after_delete = False
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(14, 10, 14, 10)
        header = QHBoxLayout()
        title = QLabel("ULMvis")
        title.setStyleSheet("font-size:20px; font-weight:700;")
        header.addWidget(title)
        workflow = QLabel("Select tracks → explore 2D or 3D flow")
        workflow.setWordWrap(True)
        header.addWidget(workflow, 1)
        self.workspace_label = QLabel()
        self.workspace_label.setObjectName("muted")
        self.workspace_label.setMinimumWidth(200)
        self.workspace_label.setWordWrap(True)
        from .workbench import install_menu
        install_menu(self,header)
        change = QPushButton("Change workspace…")
        change.clicked.connect(self.choose_workspace)
        header.addWidget(self.workspace_label)
        self.workspace_button=change
        header.addWidget(change)
        self.guide_button = GuideButton("launcher", self)
        header.addWidget(self.guide_button)
        outer.addLayout(header)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter, stretch=1)
        splitter.addWidget(self._left_panel())
        splitter.addWidget(self._right_panel())
        splitter.setSizes([560, 940])
        self.ticker = QTimer(self)
        self.ticker.setInterval(500)
        self.ticker.timeout.connect(self._tick)
        if workspace is None:
            try:
                from .config import workspace as infer
                self.workspace = infer()
            except (ValueError, FileNotFoundError):
                self.workspace = None
        self._set_workspace(self.workspace)
        self.guide_button.steps = (
            Step(self.add_files_button, "Choose your data",
                 "Select one or more track files. Check the spacing and frame time below the list. "
                 "2D files need a frame rate.", placement="below"),
            Step(self.start_button, "Start",
                 "<b>Reconstruct and render</b> builds the vessels, then adds the bubbles (3D only). "
                 "<b>Render only</b> shows just the bubbles.", placement="above"),
            Step(self.overall, "Check progress",
                 "Each step shows whether it is running, done or failed."),
            Step(self.viewer_button, "Explore",
                 "The viewer opens by itself. Play the bubbles, rotate the view or change the style."),
            Step(self.tools, "Saved work",
                 "Reopen a saved project, or run several datasets in one go. "
                 "Earlier runs are under <b>Previous runs</b>."),
        )

    # --- layout ------------------------------------------------------------------------
    def _left_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 8, 0)
        data = QGroupBox("1 · Track data")
        d = QVBoxLayout(data)
        buttons = QHBoxLayout()
        self.add_files_button = QPushButton("Add files…")
        self.add_files_button.clicked.connect(self.add_files)
        buttons.addWidget(self.add_files_button)
        for text, slot in (("Add folder…", self.add_folder), ("Remove", self.remove_files)):
            button = QPushButton(text)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        buttons.addStretch()
        d.addLayout(buttons)
        self.file_list = QListWidget()
        self.file_list.itemChanged.connect(self._selection_changed)
        d.addWidget(self.file_list, stretch=1)
        self.selection_label = QLabel()
        self.selection_label.setObjectName("muted")
        self.selection_label.setWordWrap(True)
        d.addWidget(self.selection_label)
        self.format_box = QComboBox()
        self.format_box.addItems(["Auto detect", "2D tracks", "3D tracks"])
        self.format_box.setToolTip("Choose 2D manually if Auto detect misses a MAT table or structure.")
        row = QHBoxLayout()
        row.addWidget(QLabel("Track format"))
        row.addWidget(self.format_box, 1)
        d.addLayout(row)
        form = QGridLayout()
        # Fallback values are used independently for each SL_linked MAT.
        self.unit_spin = QDoubleSpinBox()
        self.unit_spin.setRange(.001, 10000)
        self.unit_spin.setDecimals(3)
        self.unit_spin.setValue(pipeline.SL_DEFAULTS["sl_unit_um"])
        self.unit_spin.setSuffix(" µm per native unit")
        self.frame_spin = QDoubleSpinBox()
        self.frame_spin.setRange(.001, 10000)
        self.frame_spin.setDecimals(3)
        self.frame_spin.setValue(pipeline.SL_DEFAULTS["sl_frame_ms"])
        self.frame_spin.setSuffix(" ms per frame")
        form.addWidget(QLabel("SL_link spacing"), 0, 0)
        form.addWidget(self.unit_spin, 0, 1)
        form.addWidget(QLabel("SL_link frame interval"), 1, 0)
        form.addWidget(self.frame_spin, 1, 1)
        note = QLabel("Vessels and bubbles use the spacing and frame interval in each SL_link MAT file. "
                      "These entries fill missing values. Physical tracks keep their recorded coordinates and times.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        form.addWidget(note, 2, 0, 1, 2)
        self.method_box = QComboBox()
        self.method_box.addItem("Jerman (built-in)", None)
        from .workbench import enabled
        for name in enabled():
            self.method_box.addItem(name, name)
        self.method_box.setToolTip("Applies to new 3D runs with Reconstruct and render. "
                                   "Only use plug-ins you trust.")
        form.addWidget(QLabel("Reconstruction"), 3, 0)
        form.addWidget(self.method_box, 3, 1)
        self.controls_3d = [form.itemAt(i).widget() for i in range(form.count())]
        self.plane_unit = QComboBox()
        self.plane_unit.addItems(["mm", "µm", "m", "cm"])
        self.plane_rate = QDoubleSpinBox()
        self.plane_rate.setDecimals(6)
        self.plane_rate.setRange(0, 1e7)
        self.plane_rate.setSpecialValueText("Enter acquisition rate")
        self.plane_rate.setSuffix(" Hz")
        plane_note = QLabel("Use the acquisition rate of the original frames. Render only opens a 2D map "
                            "and plays the tracks. Each file stays separate. A 3D surface requires volume data.")
        plane_note.setObjectName("muted")
        plane_note.setWordWrap(True)
        self.controls_2d = [QLabel("2D coordinate unit"), self.plane_unit, QLabel("Frame rate"),
                            self.plane_rate, plane_note]
        for i, widget in enumerate(self.controls_2d):
            form.addWidget(widget, i//2, i%2, 1, 2 if i == 4 else 1)
        self.method_box.currentIndexChanged.connect(self._selection_changed)
        self.format_box.currentIndexChanged.connect(self._selection_changed)
        self.plane_rate.valueChanged.connect(self._selection_changed)
        form.addWidget(QLabel("Run name"), 4, 0)
        self.name_edit = QLineEdit(self._default_name())
        form.addWidget(self.name_edit, 4, 1)
        d.addLayout(form)
        self.start_button = QPushButton("Reconstruct and render")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(lambda: self.start_new(vessels=True))
        self.render_button = QPushButton("Render only")
        self.render_button.clicked.connect(lambda: self.start_new(vessels=False))
        start = QHBoxLayout()
        start.addWidget(self.start_button, 1)
        start.addWidget(self.render_button, 1)
        d.addLayout(start)
        layout.addWidget(data, stretch=3)
        runs = QGroupBox("Previous runs")
        r = QVBoxLayout(runs)
        self.filter=QLineEdit()
        self.filter.setPlaceholderText("Find runs by name, method or status…")
        self.filter.textChanged.connect(self.filter_runs)
        r.addWidget(self.filter)
        self.run_list = QListWidget()
        self.run_list.itemSelectionChanged.connect(self._run_selected)
        self.run_list.itemDoubleClicked.connect(lambda *_: self.open_or_continue())
        r.addWidget(self.run_list, stretch=1)
        row = QHBoxLayout()
        self.open_button = QPushButton("Open")
        self.open_button.clicked.connect(self.open_or_continue)
        self.folder_button = QPushButton("Show folder")
        self.folder_button.clicked.connect(self.show_folder)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh_runs)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self.delete_selected_run)
        for w in (self.open_button, self.folder_button, refresh, self.delete_button):
            row.addWidget(w)
        row.addStretch()
        r.addLayout(row)
        layout.addWidget(runs, stretch=2)
        return panel

    def _right_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 0, 0, 0)
        box = QGroupBox("2 · Progress")
        b = QVBoxLayout(box)
        self.run_title = QLabel("No run in progress")
        self.run_title.setStyleSheet("font-size:16px; font-weight:600;")
        b.addWidget(self.run_title)
        self.overall = QProgressBar()
        self.overall.setRange(0, 1000)
        self.overall.setFormat("0%")
        b.addWidget(self.overall)
        self.activity = QLabel(f"Choose {pipeline.MIN_FILES}–{pipeline.MAX_FILES} track files to get started.")
        self.activity.setObjectName("muted")
        self.activity.setTextFormat(Qt.TextFormat.PlainText)
        self.activity.setWordWrap(True)
        b.addWidget(self.activity)
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color:#2c3a4f;")
        b.addWidget(line)
        grid = QGridLayout()
        grid.setColumnStretch(2, 1)
        grid.setHorizontalSpacing(12)
        self.rows = {s.key: StageRow(grid, i, s) for i, s in enumerate(pipeline.STAGES)}
        view_icon = QLabel("◇")
        view_icon.setStyleSheet("color:#6b7a8f; font-size:16px;")
        grid.addWidget(view_icon, len(self.rows), 0)
        self.view_label = QLabel("Open 3D viewer")
        grid.addWidget(self.view_label, len(self.rows), 1)
        b.addLayout(grid)
        buttons = QHBoxLayout()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.viewer_button = QPushButton("Open viewer")
        self.viewer_button.setObjectName("primary")
        self.viewer_button.clicked.connect(lambda: self.open_viewer(self.run))
        self.log_button = QPushButton("Show details")
        self.log_button.setCheckable(True)
        self.log_button.toggled.connect(lambda on: (self.log.setVisible(on), self.log_button.setText("Hide details" if on else "Show details")))
        for w in (self.cancel_button, self.viewer_button, self.log_button):
            buttons.addWidget(w)
        buttons.addStretch()
        b.addLayout(buttons)
        layout.addWidget(box)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setStyleSheet("font-family:Consolas,Menlo,monospace; font-size:12px;")
        self.log.setVisible(False)
        layout.addWidget(self.log, stretch=1)
        layout.addStretch(0)
        self._busy(False)
        self.viewer_button.setEnabled(False)
        return panel

    # --- workspace and data selection --------------------------------------------------
    @staticmethod
    def _default_name() -> str:
        return "run_"+datetime.now().strftime("%Y%m%d_%H%M")

    def choose_workspace(self):
        folder = QFileDialog.getExistingDirectory(self, "Workspace folder (runs are saved in <workspace>/runs)",
                                                  str(self.workspace or Path.home()))
        if folder:
            self._set_workspace(Path(folder))

    def _set_workspace(self, folder: Path | None):
        self.workspace = Path(folder).resolve() if folder else None
        self.workspace_label.setText("Workspace   ·   "+self.workspace.parent.name+" / "+self.workspace.name if self.workspace else "No workspace selected")
        self.workspace_label.setToolTip(str(self.workspace or ""))
        if self.workspace and self.file_list.count() == 0:
            tracks = self.workspace/"tracks"
            if tracks.is_dir():
                self._add_paths(sorted(tracks.glob("*.mat")))
        self.refresh_runs()
        self._selection_changed()

    def add_files(self):
        start = str(self.workspace/"tracks") if self.workspace and (self.workspace/"tracks").is_dir() else str(self.workspace or Path.home())
        files, _ = QFileDialog.getOpenFileNames(self, "Select track files", start, "MATLAB tracks (*.mat)")
        self._add_paths([Path(f) for f in files])

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder with .mat track files", str(self.workspace or Path.home()))
        if folder:
            self._add_paths([Path(folder)])

    def _add_paths(self, paths):
        """Stage a whole drop before changing the selection, including its check states."""
        from .planar import looks_planar
        known = {Path(self.file_list.item(i).data(Qt.ItemDataRole.UserRole))
                 for i in range(self.file_list.count())}
        pending = []
        try:
            for entry in paths:
                entry = Path(entry)
                candidates = [entry]
                if entry.is_dir():
                    candidates = sorted(p for p in entry.iterdir() if p.suffix.lower() == ".mat" and p.is_file())
                    if not candidates:
                        raise ValueError(f"{entry.name}: no .mat files. Choose a folder containing MATLAB tracks.")
                for item in candidates:
                    path = item.resolve()
                    if path in known:
                        continue
                    size = file_size(path)
                    pending.append((path, size, looks_planar(path)))
                    known.add(path)
        except (OSError, ValueError, MemoryError, RuntimeError) as error:
            QMessageBox.warning(self, "Cannot add tracks", explain(error) + "\nYour selection is unchanged.")
            return False
        slots = max(0, pipeline.MAX_FILES - sum(self._checked_count()))
        with QSignalBlocker(self.file_list):
            for index, (path, size, planar) in enumerate(pending):
                item = QListWidgetItem(f"{path.name}    {_size(size)}    {path.parent}")
                item.setData(Qt.ItemDataRole.UserRole, str(path))
                item.setData(Qt.ItemDataRole.UserRole + 1, planar)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if index < slots else Qt.CheckState.Unchecked)
                self.file_list.addItem(item)
        self._selection_changed()
        if len(pending) > slots:
            QMessageBox.warning(self, "Selection limit",
                                f"Select up to {pipeline.MAX_FILES} files per run. "
                                f"{len(pending) - slots} extra files are unchecked. Split them into separate runs.")
        return True

    def _checked_count(self):
        return [1 for i in range(self.file_list.count()) if self.file_list.item(i).checkState() == Qt.CheckState.Checked]

    def remove_files(self):
        for item in self.file_list.selectedItems():
            self.file_list.takeItem(self.file_list.row(item))
        self._selection_changed()

    def selected_files(self) -> list[Path]:
        return [Path(self.file_list.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.file_list.count())
                if self.file_list.item(i).checkState() == Qt.CheckState.Checked]

    def _selection_changed(self, *_):
        files = self.selected_files()
        n = len(files)
        looks_2d = [Path(self.file_list.item(i).data(Qt.ItemDataRole.UserRole))
                    for i in range(self.file_list.count())
                    if self.file_list.item(i).checkState() == Qt.CheckState.Checked
                    and self.file_list.item(i).data(Qt.ItemDataRole.UserRole + 1)]
        detected = {bool(self.file_list.item(i).data(Qt.ItemDataRole.UserRole + 1))
                    for i in range(self.file_list.count())
                    if self.file_list.item(i).checkState() == Qt.CheckState.Checked}
        mode = self.format_box.currentIndex()
        self.planar = mode == 1 or (mode == 0 and detected == {True})
        if self.run is None and self.method_box.count() > 1:
            row = self.rows["reconstruct"]
            method = self.method_box.currentData()
            row.title.setText(f"Reconstruction · {method}" if method and not self.planar else row.stage.title)
        for widget in self.controls_3d:
            widget.setVisible(not self.planar)
        for widget in self.controls_2d:
            widget.setVisible(self.planar)
        # An explicit format choice overrides the quick header check.
        self.files_2d = files if self.planar else looks_2d if mode == 0 else []
        self._show_primary(self.render_button if self.planar else self.start_button)
        problem = ""
        blocked = not pipeline.MIN_FILES <= n <= pipeline.MAX_FILES
        if not pipeline.MIN_FILES <= n <= pipeline.MAX_FILES:
            problem = f"need {pipeline.MIN_FILES}–{pipeline.MAX_FILES}"
        elif mode == 0 and len(detected) > 1:
            problem = "check the format or separate 2D and 3D files"
        elif self.planar and self.plane_rate.value() <= 0:
            problem = "enter the 2D acquisition rate"
        total = 0
        for path in files:
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            if size <= 0:
                problem = f"{path.name} unavailable or empty. Remove or replace it."
                blocked = True
                break
            total += size
        ready = "2D · ready" if self.planar else "ready"
        self.selection_label.setText(f"{n} file(s) checked · {_size(total)} · "
                                     + (problem or ready))
        self.selection_label.setStyleSheet("color:#d0a24c;" if problem else "color:#5fc58a;")
        idle = self.workspace is not None and self.process is None and self._run_lease is None
        self.batch_ready = idle and not blocked and (not problem or not self.planar)
        # Stay clickable for 2D files: pressing it explains what to use instead.
        self.start_button.setEnabled(idle and not blocked and (not problem or bool(self.files_2d)))
        self.render_button.setEnabled(idle and not problem)
        self.start_button.setToolTip("Reconstruction needs 3D tracks." if self.files_2d else "")

    def _show_primary(self, primary):
        for button in (self.start_button, self.render_button):
            name = "primary" if button is primary else ""
            if button.objectName() != name:
                button.setObjectName(name)
                button.style().unpolish(button)
                button.style().polish(button)

    def _ask_2d(self, text: str, action: str) -> bool:
        ask = QMessageBox(self)
        ask.setIcon(QMessageBox.Icon.Warning)
        ask.setWindowTitle("2D data")
        ask.setTextFormat(Qt.TextFormat.PlainText)
        ask.setText("2D data can't be reconstructed")
        ask.setInformativeText(text)
        yes = ask.addButton(action, QMessageBox.ButtonRole.AcceptRole)
        ask.addButton("Choose another file", QMessageBox.ButtonRole.RejectRole)
        ask.setDefaultButton(yes)
        ask.exec()
        return ask.clickedButton() is yes

    def explain_2d(self, files: list[Path]):
        """Say which files are 2D and set up the alternative. Never starts a run by itself."""
        chosen = self.selected_files()
        flat = {Path(f).resolve() for f in files}
        mixed = any(f in flat for f in chosen) and any(f not in flat for f in chosen)
        names = [Path(f).name for f in files]
        listed = "\n".join(names[:8]) + (f"\n… and {len(names)-8} more" if len(names) > 8 else "")
        text = "Reconstruction needs 3D tracks. " + ("These files only have" if len(names) > 1 else "This file only has")
        text += f" 2D positions:\n\n{listed}\n\n"
        if mixed:
            if self._ask_2d(text + "Untick them to reconstruct the other files. "
                            "You can view the 2D files separately with Render only.", "Untick 2D files"):
                with QSignalBlocker(self.file_list):
                    for i in range(self.file_list.count()):
                        item = self.file_list.item(i)
                        if Path(item.data(Qt.ItemDataRole.UserRole)) in flat:
                            item.setCheckState(Qt.CheckState.Unchecked)
                self._selection_changed()
                self.activity.setText("2D files unticked. Press Reconstruct and render to start.")
            else:
                self.file_list.setFocus()
            return
        if not self._ask_2d(text + "Use Render only to view the bubbles instead.", "Switch to Render only"):
            self.file_list.setFocus()
            return
        self._show_primary(self.render_button)
        if self.planar and self.plane_rate.value() <= 0:
            self.plane_rate.setFocus()
            self.activity.setText("Enter the frame rate, then press Render only.")
        elif self.render_button.isEnabled():
            self.render_button.setFocus()
            self.activity.setText("Press Render only to start.")
        else:
            self.file_list.setFocus()
            self.activity.setText("Tick the file under Track data, then press Render only.")

    # --- previous runs -------------------------------------------------------------------
    def filter_runs(self):
        key=self.filter.text().casefold()
        for i in range(self.run_list.count()):
            item=self.run_list.item(i)
            hidden=key not in item.text().casefold()
            if hidden and item.isSelected():item.setSelected(False)
            item.setHidden(hidden)

    def dragEnterEvent(self,event):
        if event.mimeData().hasUrls() and not self.batch_total:event.acceptProposedAction()

    def dropEvent(self,event):
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths and self._add_paths(paths):
            event.acceptProposedAction()

    def refresh_runs(self):
        with QSignalBlocker(self.run_list):
            self.run_list.clear()
            problems = []
            runs = (pipeline.list_runs(self.workspace, on_error=lambda name, error: problems.append(name))
                    if self.workspace is not None else ())
            if problems:
                self.statusBar().showMessage(
                    f"Skipped {len(problems)} unreadable run(s). Check run.json in {', '.join(problems[:3])}.", 15000)
            for run in runs:
                if run.complete:
                    state = "complete"
                elif run.last_error:
                    state = f"stopped at {run.next_title.split(' · ')[-1]}"
                else:
                    state = f"to continue: {run.next_title.split(' · ')[-1]}"
                item = QListWidgetItem(f"{'✓' if run.complete else '…'}  {run.name}    {run.files} files · {state}")
                item.setText(item.text()+" · "+run.method)
                item.setData(Qt.ItemDataRole.UserRole, str(run.path))
                item.setToolTip(run.last_error or str(run.path))
                self.run_list.addItem(item)
        self.filter_runs()
        self._run_selected()

    def _selected_run(self) -> Path | None:
        items = [item for item in self.run_list.selectedItems() if not item.isHidden()]
        return Path(items[0].data(Qt.ItemDataRole.UserRole)) if items else None

    def _run_selected(self):
        run = self._selected_run()
        deleting = self.delete_job is not None and self.delete_job.target == run
        idle = self.process is None and not deleting
        self._update_delete_button()
        self.open_button.setEnabled(run is not None and idle)
        self.folder_button.setEnabled(run is not None)
        if run is not None and not deleting:
            try:
                self.open_button.setText("Open viewer" if not pipeline.pending(run) else "Continue")
                if idle:
                    self._show_run(run)
            except (OSError, ValueError):
                self.refresh_runs()

    def _update_delete_button(self):
        run = self._selected_run()
        in_use = run is not None and (
            (self._run_lease is not None and run == self.run)
            or (self._opening is not None and self._opening.run == run)
            or any(view.property("runDirectory") == str(run) for view in self.viewers)
        )
        self.delete_button.setEnabled(run is not None and self.delete_job is None and not in_use)
        self.delete_button.setToolTip("Close the viewer or wait for this run to finish before deleting it."
                                      if in_use else "Remove the selected run and its cached files.")

    def delete_selected_run(self):
        run = self._selected_run()
        if run is None or not self.delete_button.isEnabled():
            return
        try:
            created = pipeline.read_run(run)["created"]
        except (OSError, ValueError, KeyError) as error:
            self.refresh_runs()
            QMessageBox.warning(self, "Could not delete run", str(error))
            return
        ask = QMessageBox(self)
        ask.setWindowTitle("Delete run")
        ask.setIcon(QMessageBox.Icon.Question)
        ask.setTextFormat(Qt.TextFormat.PlainText)
        ask.setText(f'Delete "{run.name}" from Previous runs?')
        ask.setInformativeText("This permanently clears the prepared track copies, bubble playback cache and "
                               "temporary files for this run. Original MAT files, exports and final vessel "
                               "reconstruction results are kept at their current locations.")
        remove = ask.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        cancel = ask.addButton(QMessageBox.StandardButton.Cancel)
        ask.setDefaultButton(cancel)
        ask.setEscapeButton(cancel)
        ask.exec()
        if ask.clickedButton() is not remove or self._selected_run() != run or not self.delete_button.isEnabled():
            return
        selection = tuple(Path(self.file_list.item(i).data(Qt.ItemDataRole.UserRole))
                          for i in range(self.file_list.count()))
        self.delete_job = DeleteRunJob(self.workspace, run, selection, created, self)
        self.delete_job.finished.connect(self._delete_finished)
        self._run_selected()
        if self.run == run:
            self.viewer_button.setEnabled(False)
        self.statusBar().showMessage(f"Deleting {run.name}…")
        self.delete_job.start()

    def _delete_finished(self):
        job = self.delete_job
        self.delete_job = None
        job.deleteLater()
        if self.run == job.target and not (job.target / "run.json").is_file():
            self.run = None
            self.run_title.setText("No run in progress")
            self.view_label.setText("Open 3D viewer")
            self.activity.setText("Select a saved run or add track files to get started.")
            self.overall.setValue(0)
            self.overall.setFormat("0%")
            self.viewer_button.setEnabled(False)
            self.log.clear()
            for row in self.rows.values():
                row.set("pending")
                row.time.clear()
        if job.workspace == self.workspace:
            selected, index = self._selected_run(), self.run_list.currentRow()
            self.refresh_runs()
            if selected is not None and self.run_list.count():
                row = next((i for i in range(self.run_list.count())
                            if self.run_list.item(i).data(Qt.ItemDataRole.UserRole) == str(selected)),
                           min(max(0, index), self.run_list.count() - 1))
                self.run_list.setCurrentRow(row)
        self._update_delete_button()
        if job.error:
            self.statusBar().clearMessage()
            QMessageBox.warning(self, "Could not delete run", job.error)
        else:
            message = f"Deleted {job.target.name} and its cache."
            if job.kept_files:
                message += f" Retained files are in {job.target}."
            self.statusBar().showMessage(message)
        if self._close_after_delete:
            QTimer.singleShot(0, self.close)

    def show_folder(self):
        run = self._selected_run() or self.run
        if run is None:
            return
        if sys.platform == "win32":
            os.startfile(run)  # noqa: S606 - user-requested folder view
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(run)])

    def open_or_continue(self):
        run = self._selected_run()
        if run is None or self.process is not None or (self.delete_job is not None and self.delete_job.target == run):
            return
        try:
            unfinished = pipeline.pending(run)
        except (OSError, ValueError):
            self.refresh_runs()
            return
        if unfinished:
            self.start(run)
        else:
            self.open_viewer(run)

    # --- running stages ------------------------------------------------------------------
    def start_new(self, vessels: bool = True):
        if self.process is not None or self._run_lease is not None or self.batch_total or not self.workspace:
            return
        if vessels and self.files_2d:
            self.explain_2d(self.files_2d)
            return
        try:
            run = pipeline.create_run(self.workspace, self.name_edit.text().strip(), self.selected_files(),
                                      sl_unit_um=self.unit_spin.value(), sl_frame_ms=self.frame_spin.value(),
                                      vessels=vessels,
                                      plugin=self.method_box.currentData() if vessels and not self.planar else None,
                                      planar=dict(fps=self.plane_rate.value(), unit=self.plane_unit.currentText())
                                      if self.planar else None)
        except (ValueError, MemoryError, OSError) as error:
            QMessageBox.warning(self, "Cannot start", explain(error))
            return
        self.name_edit.setText(self._default_name())
        self.refresh_runs()
        self.start(run)

    def _show_run(self, run: Path):
        self.run = run
        value = pipeline.read_run(run)
        scale = pipeline.sl_scale(run)
        fallbacks = [f"{scale[key]:g} {unit}" for key, unit in (("sl_unit_um", "µm"), ("sl_frame_ms", "ms"))
                     if key in scale]
        self.run_title.setText(f"{value['name']} · {len(value['tracks'])} files"
                               + (" · SL_link fallback " + ", ".join(fallbacks) if fallbacks else ""))
        used = {s.key: s for s in pipeline.stages(run)}
        layers = "vessels + bubbles" if "reconstruct" in used else "measured bubbles only"
        self.view_label.setText(f"Open 3D viewer · {layers}")
        if plane := value.get("planar"):
            self.run_title.setText(f"{value['name']} · 2D · {plane['fps']:g} Hz · {plane['unit']}")
            self.view_label.setText("Open 2D viewer · localisations and tracks")
        for key, row in self.rows.items():
            row.title.setText(used.get(key, row.stage).title)
            info = value["stages"].get(key, {})
            if key not in used:
                row.set("skipped", 0.)
                row.time.setText("")
            elif used[key].done(run):
                row.set("done", 1., info.get("elapsed_s"))
            elif info.get("status") in ("failed", "cancelled"):
                row.set(info["status"], 0., info.get("elapsed_s"))
            else:
                row.set("pending", 0.)
                row.time.setText("")
        self._update_overall()
        complete = not pipeline.pending(run)
        self.viewer_button.setEnabled(complete and self.process is None)
        failed = [v.get("error") for k, v in value["stages"].items() if k in pipeline.BY_KEY and v.get("status") == "failed"]
        self.activity.setText("Complete. Open the viewer to explore." if complete
                              else f"Stopped: {failed[-1]}" if failed else "Not finished yet. Press Continue to resume.")

    def start(self, run: Path):
        if self.process is not None or self._run_lease is not None:
            return
        lease = None
        try:
            lease = use_run(run)
            self._show_run(run)
            self.queue = pipeline.pending(run)
        except (OSError, ValueError, KeyError) as error:
            if lease is not None:
                lease.unlock()
            QMessageBox.warning(self, "Cannot start", explain(error))
            return
        self._run_lease = lease
        self.cancelling = False
        self.log.clear()
        self.run_started = monotonic()
        self._busy(True)
        self.ticker.start()
        self._next_stage()

    def _next_stage(self):
        run = self.run
        if not self.queue:
            if self.batch_total:
                self._finish(f"Batch · {self.batch_total-len(self.batch_jobs)} of {self.batch_total} complete",ok=True)
                return
            self._finish("All stages complete. Opening the viewer…", ok=True)
            QTimer.singleShot(300, lambda: self.open_viewer(run))
            return
        self.stage = stage = self.queue.pop(0)
        self.stage_fraction = 0.
        try:
            files = len(pipeline.read_run(run)["tracks"])
            self.parser = pipeline.ProgressParser(stage.key, files=files)
            argv = pipeline.command(run, stage.key)
            environment = pipeline.environment(run)
            pipeline.record(run, stage.key, status="running", started=pipeline.now(), error=None)
            moved = pipeline.set_aside_partial(run, stage.key)
        except (OSError, ValueError, MemoryError, KeyError) as error:
            return self._stage_failed(explain(error))
        for path in moved:
            self._log(f"[launcher] Moved partial output of an earlier attempt to {path}")
        self._log(f"[launcher] {stage.title}\n$ {' '.join(argv)}")
        self.rows[stage.key].set("running", self.stage_fraction, 0)
        self.activity.setText(stage.title+" …")
        self.stage_started = monotonic()
        self.buffer = b""
        self.process = process = QProcess(self)
        env = QProcessEnvironment()
        for key, value in environment.items():
            env.insert(key, value)
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(run))
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.readyReadStandardOutput.connect(self._read)
        process.finished.connect(self._stage_finished)
        process.errorOccurred.connect(self._process_error)
        process.start(argv[0], argv[1:])

    def _read(self):
        if self.process is None:
            return
        self.buffer += bytes(self.process.readAllStandardOutput())
        *lines, self.buffer = self.buffer.split(b"\n")
        for raw in lines:
            line = raw.decode("utf-8", "replace").rstrip("\r")
            self._log(line)
            progress = self.parser.feed(line)
            if progress.fraction is not None:
                self.stage_fraction = progress.fraction
            if progress.message:
                self.activity.setText(f"{self.stage.title} · {progress.message}")
        self.rows[self.stage.key].set("running", self.stage_fraction, monotonic()-self.stage_started)
        self._update_overall()

    def _stage_finished(self, code: int, _status):
        if self.process is None:
            return
        self._read()
        if self.buffer:
            self._log(self.buffer.decode("utf-8", "replace"))
        self.process.deleteLater()
        self.process = None
        stage, run = self.stage, self.run
        elapsed = monotonic()-self.stage_started
        try:
            self._complete_stage(stage, run, elapsed, code)
        except (ValueError, OSError, MemoryError) as error:
            self.cancelling = False
            self._stage_failed("Could not update the run. " + explain(error), elapsed)

    def _complete_stage(self, stage, run, elapsed, code):
        if self.cancelling:
            self.cancelling = False
            pipeline.record(run, stage.key, status="cancelled", finished=pipeline.now(), elapsed_s=elapsed)
            self.rows[stage.key].set("cancelled", self.stage_fraction or 0., elapsed)
            return self._finish("Cancelled. Select the run under Previous runs and press Continue to resume.", ok=False)
        if code == 0 and stage.done(run):
            pipeline.record(run, stage.key, status="done", finished=pipeline.now(), elapsed_s=elapsed)
            self.rows[stage.key].set("done", 1., elapsed)
            self._update_overall()
            self._next_stage()
        else:
            last = [line for line in self.log.toPlainText().splitlines() if line.strip()][-1:] or ["no output"]
            detail = last[0].removeprefix("ValueError: ").removeprefix("RuntimeError: ")
            if code != 0 and (names := flat_names(detail)):
                self._flat_files(run, names, elapsed)
                return
            if code != 0 and three_columns(detail):
                detail += (" This looks like 2D data. To use Render only, save it as a tracks_2d matrix "
                           "with columns X, Z, frame, track_id.")
            reason = (explain(detail[:500]) if code != 0
                      else "The worker stopped without saving its output. Check the details and retry.")
            self._stage_failed(f"{stage.title}: {reason}", elapsed)

    def _process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart and self.process is not None:
            detail = self.process.errorString()
            self.process.deleteLater()
            self.process = None
            self._stage_failed(f"Cannot start the worker. Extract the full application ZIP and retry. {detail}")

    def _flat_files(self, run, names, elapsed):
        """The reader found files with a third coordinate that never changes."""
        sources = {t["name"]: Path(t["source"]) for t in pipeline.read_run(run)["tracks"]}
        files = [sources.get(name, Path(name)) for name in names]
        batch = bool(self.batch_total)
        if batch:
            self.batch_skipped += [f.name for f in files if f.name not in self.batch_skipped]
        self._stage_failed("2D data can't be reconstructed: " + ", ".join(f.name for f in files)
                           + ". Use Render only in a new run.", elapsed, flat=True)
        if not batch:
            QTimer.singleShot(0, self, lambda: self.explain_2d(files))

    def _stage_failed(self, message: str, elapsed: float = 0., *, flat: bool = False):
        self.process = None
        self.cancelling = False
        if self.stage.key == "reconstruct" and not flat:
            message += " Prepared files are kept. Choose Continue to retry or start a new Render only run."
        try:
            pipeline.record(self.run, self.stage.key, status="failed", finished=pipeline.now(),
                            elapsed_s=elapsed, error=message)
        except (OSError, ValueError, MemoryError) as error:
            self._log("[launcher] Cannot save status: " + explain(error))
        self.rows[self.stage.key].set("failed", self.stage_fraction or 0., elapsed)
        self._log("[launcher] FAILED: "+message)
        if not flat:
            self.log_button.setChecked(True)
        self._finish(message if flat else "Failed: "+message, ok=False, skip=flat)

    def cancel(self):
        if self.process is None:
            return
        process = self.process
        if QMessageBox.question(self, "Cancel", f"Stop {self.stage.title}? Finished stages are kept.") != QMessageBox.StandardButton.Yes:
            return
        # A worker can finish while the confirmation dialog processes Qt events.
        if self.process is not process:
            return
        self.cancelling = True
        self.cancel_button.setEnabled(False)
        self.queue = []
        process.kill()

    def _finish(self, message: str, *, ok: bool, skip: bool = False):
        self.ticker.stop()
        if self._run_lease is not None:
            self._run_lease.unlock()
            self._run_lease = None
        self._busy(False)
        self.activity.setText(message)
        self._update_overall()
        self.viewer_button.setEnabled(ok)
        self.refresh_runs()
        if self.run is not None:
            for i in range(self.run_list.count()):
                if self.run_list.item(i).data(Qt.ItemDataRole.UserRole) == str(self.run):
                    self.run_list.blockSignals(True)
                    self.run_list.setCurrentRow(i)
                    self.run_list.blockSignals(False)
                    # Keep the message above; only refresh the run buttons.
                    self.open_button.setEnabled(True)
                    self.folder_button.setEnabled(True)
                    try:
                        self.open_button.setText("Continue" if pipeline.pending(self.run) else "Open viewer")
                    except (ValueError, OSError):
                        self.open_button.setEnabled(False)
        self._update_delete_button()

        if self.batch_total:
            if (ok or skip) and self.batch_jobs:
                from .workbench import start_next
                start_next(self)
            else:
                self.batch_jobs=[]
                self.batch_total=0
                if self.batch_skipped:
                    note = "Skipped because they are 2D: " + ", ".join(self.batch_skipped)
                    self.batch_skipped = []
                    self.activity.setText(("Batch finished. " if ok or skip else message + " ") + note)

    def _busy(self, busy: bool):
        self.tools.setEnabled(not busy)
        self.workspace_button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.method_box.setEnabled(not busy)
        if busy:
            self.start_button.setEnabled(False)
            self.render_button.setEnabled(False)
        else:
            self._selection_changed()
        if hasattr(self, "open_button"):
            self.open_button.setEnabled(not busy and self._selected_run() is not None)
            self._update_delete_button()

    def _tick(self):
        if self.process is not None and self.stage is not None:
            self.rows[self.stage.key].time.setText(_clock(monotonic()-self.stage_started))
            self.overall.setFormat(f"{self.overall.value()/10:.0f}%  ·  elapsed {_clock(monotonic()-self.run_started)}")

    def _update_overall(self):
        if self.run is None:
            return
        current = self.stage.key if self.process is not None and self.stage else None
        try:
            value = pipeline.overall(self.run, current, self.stage_fraction)
        except (OSError, ValueError):
            # The stage boundary reports any manifest failure and releases the lease.
            return
        self.overall.setValue(round(1000*value))
        self.overall.setFormat(f"{100*value:.0f}%")

    def _log(self, text: str):
        self.log.appendPlainText(text)

    # --- viewer --------------------------------------------------------------------------
    def _preload_viewer(self):
        if self._preload is None and (self._opening is not None or (self.workspace and self.isVisible())):
            from .viewer_startup import Preload
            try:
                self._preload = Preload(self.workspace or self._opening.run.parent.parent)
            except OSError:
                if self._opening is not None:
                    raise  # Show the same actionable error as other opening failures.

    def open_viewer(self, run: Path | None, project=None):
        if self._opening is not None:
            self._opening.raise_()
            return
        if run is None or (self.delete_job is not None and self.delete_job.target == run) or not (run / "run.json").is_file():
            return
        lease = None
        try:
            lease = use_run(run)
            if pipeline.pending(run):
                lease.unlock()
                return
            if pipeline.read_run(run).get("planar"):
                from .planar_viewer import PlanarViewer
                window = PlanarViewer(run/pipeline.MEASURED, run.name, run/"outputs/ulmvis/exports")
            else:
                from .viewer_startup import Opening
                self._opening = Opening(self, run, lease, project)
                self._update_delete_button()
                return
        except Exception as error:  # show any loading problem instead of closing the launcher
            if lease is not None:
                lease.unlock()
            QMessageBox.critical(self, "Cannot open viewer", explain(error))
            return
        self._show_viewer(window, run, lease, project)

    def _show_viewer(self, window, run, lease, project):
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        window.setProperty("runDirectory", str(run))
        self.viewers.append(window)
        self._update_delete_button()

        def release_viewer(*_):
            lease.unlock()
            if window in self.viewers:
                self.viewers.remove(window)

        window.destroyed.connect(release_viewer)
        window.destroyed.connect(self._update_delete_button)
        window.showMaximized()
        window.raise_()
        window.activateWindow()
        if project:
            def restore():
                from .session_state import restore_pair
                try:restore_pair(window.research,project)
                except Exception as error:QMessageBox.warning(window,"Cannot restore project",str(error))
            QTimer.singleShot(0,window,restore)

    @staticmethod
    def _vessel_note(run: Path) -> str:
        value = pipeline.read_run(run)
        files = [t["name"] for t in value["tracks"]]
        method = value.get("reconstruction_plugin", {}).get("id", "Wenyu's Jerman")
        shown = ", ".join(f.removesuffix(".mat") for f in files[:4])+(" …" if len(files) > 4 else "")
        return f"{method} reconstruction (vessel_surface.vtp) from {len(files)} track files: {shown}"

    def closeEvent(self, event):
        if self._opening is not None:
            self._close_after_open = True
            self._opening.reject()
            event.ignore()
            return
        if self.delete_job is not None:
            self._close_after_delete = True
            event.ignore()
            return
        if self.process is not None:
            if QMessageBox.question(self, "Quit", "A stage is still running. Stop it and quit?") != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            process = self.process
            if process is not None:
                self.cancelling = True
                self.queue = []
                process.kill()
                if not process.waitForFinished(5000) and self.process is process:
                    event.ignore()
                    return
        if self._preload:
            self._preload.close()
            self._preload = None
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="ulm-app", description="Start window: select tracks, reconstruct, render.")
    parser.add_argument("--root", type=Path, help="Workspace folder (default: the checkout, if installed with -e)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    app = QApplication.instance() or QApplication([])
    window = LauncherWindow(args.root)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
