"""Local workspace entry points, sequential runs and trusted plug-in management."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from . import pipeline
from . import reconstruction_plugins as plugins
from .projects import read, write
from .quick_guide import MANUAL

ROOT = Path(__file__).resolve().parents[3]


def enabled():
    prefs = plugins.directory() / ".disabled.json"
    try:
        disabled = json.loads(prefs.read_text("utf8")) if prefs.exists() else []
        if not isinstance(disabled, list) or not all(isinstance(name, str) for name in disabled):
            return {}
    except (OSError, ValueError):
        # Keep Jerman available without implicitly re-enabling local code.
        return {}
    return {name: p for name, p in plugins.installed().items() if name not in disabled}


def inspect_code(path):
    data = path.read_bytes()
    tree = ast.parse(data, filename=path.name)
    compile(tree, path.name, "exec")
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "reconstruct"]
    if not defs or not (defs[-1].args.args or defs[-1].args.posonlyargs):
        raise ValueError("Expected a top-level function reconstruct(job).")
    return data, hashlib.sha256(data).hexdigest()


def install(path, content):
    base = plugins.directory()
    if (
        not plugins._ID.fullmatch(path.stem)
        or path.stem.lower() == "jerman"
        or path.suffix.lower() != ".py"
        or path.is_symlink()
        or base.is_junction()
        or base.is_symlink()
    ):
        raise ValueError("Use a trusted .py file with a new ASCII identifier. Jerman is reserved.")
    base.mkdir(exist_ok=True)
    with (base / path.name).open("xb") as f:
        f.write(content)


class Manager(W.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Reconstruction plug-ins")
        self.resize(670, 410)
        box = W.QVBoxLayout(self)
        box.addWidget(
            W.QLabel(
                "Built-in Jerman is always available. Checked methods are offered for new 3D runs."
            )
        )
        self.items = W.QListWidget()
        box.addWidget(self.items)
        self.text = W.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumHeight(122)
        box.addWidget(self.text)
        self.items.currentRowChanged.connect(self.info)
        row = W.QHBoxLayout()
        box.addLayout(row)
        for label, action in (
            ("Install…", self.add),
            ("Open folder", lambda: self.open("")),
            ("API guide", lambda: self.open("README.md")),
            ("Refresh", self.refresh),
            ("Apply", self.commit),
        ):
            b = W.QPushButton(label)
            b.clicked.connect(action)
            row.addWidget(b)
        self.refresh()

    def open(self, name):
        G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(plugins.directory() / name)))

    def refresh(self):
        self.items.clear()
        available = enabled()
        for name in plugins.installed():
            item = W.QListWidgetItem(name)
            item.setCheckState(
                C.Qt.CheckState.Checked if name in available else C.Qt.CheckState.Unchecked
            )
            self.items.addItem(item)
        if self.items.count():
            self.items.setCurrentRow(0)
        else:
            self.text.setPlainText(
                "No local methods installed. The folder includes an example and API guide.\nAn installed method runs with your user permissions when selected for reconstruction."
            )

    def info(self, i):
        if i < 0:
            return
        try:
            path = plugins.installed()[self.items.item(i).text()]
            _, digest = inspect_code(path)
            self.text.setPlainText(
                f"API v{plugins.API_VERSION}   ·   Syntax and entry point found\n{path}\nSHA-256  {digest}\nCode has not been executed or scientifically validated."
            )
        except Exception as e:
            self.text.setPlainText(str(e))

    def add(self):
        name, _ = W.QFileDialog.getOpenFileName(
            self,
            "Install a trusted method",
            str(plugins.directory() / "examples"),
            "Python method (*.py)",
        )
        if not name:
            return
        try:
            path = Path(name)
            code, digest = inspect_code(path)
            if (
                W.QMessageBox.question(
                    self,
                    "Trust this Python method?",
                    f"{path.name}\nSHA-256  {digest}\n\nThis method runs with your account permissions when selected for reconstruction. Install only if you have reviewed and trust the source.",
                    W.QMessageBox.StandardButton.Yes | W.QMessageBox.StandardButton.No,
                    W.QMessageBox.StandardButton.No,
                )
                != W.QMessageBox.StandardButton.Yes
            ):
                return
            install(path, code)
            self.refresh()
        except Exception as e:
            W.QMessageBox.warning(self, "Cannot install", str(e))

    def commit(self):
        disabled = [
            self.items.item(i).text()
            for i in range(self.items.count())
            if self.items.item(i).checkState() != C.Qt.CheckState.Checked
        ]
        try:
            if disabled or (plugins.directory() / ".disabled.json").exists():
                write(plugins.directory() / ".disabled.json", disabled)
            self.accept()
        except OSError as e:
            W.QMessageBox.warning(self, "Cannot save settings", str(e))


def manage(v):
    Manager(v).exec()
    current = v.method_box.currentData()
    with C.QSignalBlocker(v.method_box):
        v.method_box.clear()
        v.method_box.addItem("Jerman (built-in)", None)
        for name in enabled():
            v.method_box.addItem(name, name)
        v.method_box.setCurrentIndex(max(0, v.method_box.findData(current)))
    v._selection_changed()


def open_project(v):
    path, _ = W.QFileDialog.getOpenFileName(
        v, "Open project in current workspace", str(v.workspace or ROOT), "ULMvis project (*.json)"
    )
    if not path:
        return
    record = read(path)
    root = (v.workspace / "runs").resolve()
    run = (root / record["run"]).resolve()
    if run.parent != root or not (run / "run.json").is_file() or pipeline.pending(run):
        raise ValueError("Select the workspace containing the completed run " + record["run"] + ".")
    v.open_viewer(run, record)


def plans(v, group, files=None):
    files = v.selected_files() if files is None else files
    name = v.name_edit.text().strip()
    methods = [v.method_box.currentData()]
    if group == "methods":
        methods = [None, *enabled()]
    batches = [[f] for f in files] if group == "files" else [files]
    out = []
    for i, items in enumerate(batches, 1):
        for fn in methods:
            suffix = f"_{i:03d}" if group == "files" else "_" + (fn or "Jerman")
            title = name + suffix
            if not pipeline._NAME.match(title):
                raise ValueError(
                    "Shorten the run name or use ASCII letters, digits, dash and underscore."
                )
            if (v.workspace / "runs" / title).exists():
                raise FileExistsError("Choose a different name. A run already exists for " + title)
            pipeline.check_selection(items)
            out.append(
                dict(
                    workspace=v.workspace,
                    name=title,
                    files=items,
                    sl_unit_um=v.unit_spin.value(),
                    sl_frame_ms=v.frame_spin.value(),
                    vessels=not v.planar
                    and (group == "methods" or group == "files" and v.batch_surface),
                    plugin=fn if not v.planar and (group == "methods" or v.batch_surface) else None,
                    planar=dict(fps=v.plane_rate.value(), unit=v.plane_unit.currentText())
                    if v.planar
                    else None,
                )
            )
    return out


def batch(v):
    if not v.batch_ready:
        raise ValueError("Select valid input files and acquisition settings first.")
    # A batch of 3D files leaves out the 2D ones and says so.
    skipped = [] if v.planar else [f for f in v.selected_files() if f in v.files_2d]
    files = [f for f in v.selected_files() if f not in skipped]
    choices = ["One run per file · Render only"]
    if not v.planar:
        choices += ["One run per file · Reconstruct and render"]
    if not v.planar and enabled():
        choices += ["Same selection · Jerman and all enabled methods"]
    choice, ok = W.QInputDialog.getItem(
        v, "Batch processing", "The runs will execute one at a time.", choices, 0, False
    )
    if not ok:
        return
    v.batch_surface = choice != choices[0]
    group = "methods" if choice.startswith("Same") else "files"
    items = plans(v, group, files)
    msg = f"{len(items)} runs from {len(files)} files\n{choice}\n\n"
    msg += "\n".join(
        job["name"] + "   ·   " + (job["plugin"] or ("Jerman" if job["vessels"] else "Bubbles"))
        for job in items[:10]
    )
    if len(items) > 10:
        msg += f"\n… and {len(items) - 10} more"
    if skipped:
        msg += "\n\nSkipped because they are 2D:\n" + "\n".join(f.name for f in skipped[:10])
        if len(skipped) > 10:
            msg += f"\n… and {len(skipped) - 10} more"
    msg += "\n\nExisting runs are preserved. Cancel stops the queue after keeping completed stages. Start?"
    if W.QMessageBox.question(v, "Review batch", msg) != W.QMessageBox.StandardButton.Yes:
        return
    begin(v, items, [f.name for f in skipped])


def begin(v, items, skipped=()):
    v.batch_skipped = list(skipped)
    v.batch_jobs = list(items)
    v.batch_total = len(items)
    v.batch_pins = {
        name: plugins.identify(name) for name in {i["plugin"] for i in items if i["plugin"]}
    }
    start_next(v)


def start_next(v):
    item = v.batch_jobs.pop(0)
    try:
        if item["plugin"]:
            plugins.verified_source(v.batch_pins[item["plugin"]])
        run = pipeline.create_run(**item)
        v.start(run)
        if v._run_lease is None and v.batch_total:
            raise RuntimeError("Cannot start the next batch item.")
    except Exception as e:
        v.batch_jobs = []
        v.batch_total = 0
        v._busy(False)
        W.QMessageBox.warning(v, "Batch stopped", str(e))


def install_menu(v, header):
    v.batch_total = 0
    v.batch_jobs = []
    v.batch_skipped = []
    v.setAcceptDrops(True)
    v.tools = W.QPushButton("Project")
    header.addWidget(v.tools)
    menu = W.QMenu(v.tools)
    menu.setStyleSheet(
        "QMenu {background:#182333;color:#dfe8f4;padding:6px;} QMenu::item {padding:7px 23px;} QMenu::item:selected{background:#315276;}"
    )
    v.tools.setMenu(menu)

    def add(label, fn, shortcut=None):
        def run():
            try:
                fn()
            except Exception as e:
                W.QMessageBox.warning(v, label, str(e))

        act = menu.addAction(label)
        if shortcut:
            act.setShortcut(G.QKeySequence(shortcut))
            v.addAction(act)
        act.triggered.connect(run)

    add("Open project…", lambda: open_project(v), "Ctrl+O")
    old = ROOT.parent / "ULM_App2" / "ULM_App2" / "workspace"
    if (old / "runs").is_dir():
        add("Use previous ULM_App2 workspace", lambda: v._set_workspace(old))
    add("Batch processing…", lambda: batch(v))
    add("Reconstruction plug-ins…", lambda: manage(v))
    add("Research guide", lambda: G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(MANUAL))))
