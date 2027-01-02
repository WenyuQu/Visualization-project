"""Link time, spatial navigation and optional measurement overlays, never display style."""

from __future__ import annotations

import json
from uuid import uuid4

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from . import pipeline
from .bookmark_store import recording_key
from .run_cleanup import use_run


def run_dir(owner):
    path = owner.v.measured_path if owner.spatial else owner.v.folder
    return next((p for p in path.parents if (p / "run.json").is_file()), None)


def candidates(owner):
    if not owner.spatial:
        return []
    root = run_dir(owner)
    if root is None:
        return []
    key = recording_key(owner.v.data.data.meta)
    out = []
    for summary in pipeline.list_runs(root.parent.parent):
        run = summary.path
        if run == root:
            continue
        try:
            if pipeline.pending(run) or not pipeline.vessel_mesh(run):
                continue
            folder = pipeline.bubble_cache(run)
            meta = json.loads((folder / "scene.json").read_text("utf8"))
            if recording_key(meta) == key:
                out.append(run)
        except (KeyError, ValueError, TypeError, OSError):
            continue
    return out


def compare(owner):
    if owner.peer:
        owner.peer.stop()
        return
    runs = candidates(owner)
    options = ["Same recording   ·   independent display settings"]
    options += ["Reconstruction   ·   " + r.name for r in runs]
    option, ok = W.QInputDialog.getItem(
        owner.v,
        "Compare",
        "Choose window B. Navigation and playback are linked. Choose Compare again to unlink.",
        options,
        0,
        False,
    )
    if ok:
        link(owner, runs[options.index(option) - 1] if option != options[0] else None)


def link(owner, other=None, testing=False):
    from .projects import identity

    v = owner.v
    owner.pause()
    folder = owner.folder / ("compare_" + uuid4().hex[:8])
    lease = use_run(other) if other else None
    try:
        if owner.spatial:
            from .run_viewer import RunViewer

            src = pipeline.bubble_cache(other) if other else v.measured_path
            mesh = pipeline.vessel_mesh(other) if other else v.vessel_mesh_path
            if other and identity(src, True) != identity(v.measured_path, True):
                raise ValueError(
                    "The recordings differ. Compare only reconstructions of identical observations."
                )
            b = RunViewer(
                measured=src,
                vessel_mesh=mesh,
                session=folder,
                run_name=other.name if other else v.run_name,
                vessel_note="Independent reconstruction" if other else v.vessel_note,
                bookmark_file=None if other else v.bookmark_file,
            )
        else:
            from .planar_viewer import PlanarViewer

            b = PlanarViewer(v.folder, v.run_name, folder)
        if testing:
            b.setAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
        b.setAttribute(C.Qt.WidgetAttribute.WA_DeleteOnClose)
        b.setWindowTitle("B   ·   " + b.windowTitle())
        b.show()
        b.research.pause()
        pair = Pair(owner, b.research, lease)
        if not testing:
            pair.arrange()

        def ready():
            try:
                pair.start()
            except Exception as e:
                pair.stop()
                W.QMessageBox.warning(v, "Cannot link views", str(e))

        C.QTimer.singleShot(0, b, ready)
        return pair
    except Exception:
        if lease:
            lease.unlock()
        raise


class Pair:
    def __init__(self, a, b, lease):
        self.a, self.b, self.lease = a, b, lease
        self.clock = C.QTimer(a.v)
        self.clock.setInterval(33)
        self.clock.timeout.connect(self.sync)
        a.peer = b.peer = self
        for side in (a, b):
            side.compare_action.setText("End comparison")
            if side.spatial:
                side.report.setVisible(
                    bool(lease and a.v.vessel_mesh.n_cells and b.v.vessel_mesh.n_cells)
                )
        self.stopped = False
        self.original = a.v.saveGeometry()
        self.old_title = a.v.windowTitle()
        a.v.setWindowTitle("A   ·   " + self.old_title)
        self.last = [None, None]
        self.initial_state = None

    def arrange(self):
        a, b = self.a.v, self.b.v
        space = a.screen().availableGeometry()
        horizontal = (
            space.width() >= 2 * max(a.minimumSizeHint().width(), b.minimumSizeHint().width()) + 38
        )
        for i, win in enumerate((a, b)):
            win.showNormal()
            if horizontal:
                w = space.width() // 2
                win.setGeometry(space.x() + i * w + 7, space.y() + 36, w - 14, space.height() - 48)
            else:
                h = space.height() // 2
                win.setGeometry(space.x() + 7, space.y() + i * h + 32, space.width() - 14, h - 42)

    def start(self):
        if self.stopped:
            return
        a, b = self.a, self.b
        if self.initial_state:
            from .projects import apply

            apply(b, self.initial_state, bookmarks=False)
            self.sync()
            self.clock.start()
            return
        b.goto(a.location())
        if a.spatial:
            if self.lease:
                a.v.vessel_box.setChecked(bool(a.v.vessel_mesh.n_cells))
                b.v.style_box.setCurrentIndex(a.v.style_box.currentIndex())
                if a.v.axis_box.index:
                    b.v.axis_box.set_axis(a.v.axis_box.state())
                    b.v.change_axis()
                b.v.colour_picker.setCurrentIndex(a.v.colour_picker.currentIndex())
                b.v.branch_box.setChecked(a.v.branch_box.isChecked())
                if b.v.light != a.v.light:
                    b.v.change_light()
                b.v.scale_box.setChecked(a.v.scale_box.isChecked())
                b.v.vessel_box.setChecked(True)
                b.v.vessel_opacity.setValue(a.v.vessel_opacity.value())
            else:
                b.v.style_box.setCurrentIndex(
                    (a.v.style_box.currentIndex() + 1) % b.v.style_box.count()
                )
        else:
            b.v.mode.setCurrentIndex((a.v.mode.currentIndex() + 1) % b.v.mode.count())
        self.sync()
        self.clock.start()

    @staticmethod
    def snapshot(peer):
        s = peer.location()
        time = (s.pop("file"), s.pop("frame"), s.pop("phase", 0.0))
        return (
            s,
            time,
            # Copy the fields changed in place by the measurement list.
            # Comparing references would miss a rename or visibility toggle.
            [dict(row) for row in peer.records.all()],
            peer.v.playing if peer.spatial else peer.v.timer.isActive(),
        )

    def sync(self):
        if self.stopped or any(
            getattr(x.v, "_film_open", False) or x.raw for x in (self.a, self.b)
        ):
            return
        try:
            a, b = self.a, self.b
            sa, sb = self.snapshot(a), self.snapshot(b)
            pa, pb = self.last
            if pa is None or sa[0] != pa[0]:
                b.goto(a.location(), True)
            elif sb[0] != pb[0]:
                a.goto(b.location(), True)
            if pa is None or sa[2] != pa[2]:
                b.records.load(sa[2])
            elif sb[2] != pb[2]:
                a.records.load(sb[2])
            if pa and sb[3] and not pb[3]:
                a.pause()
            if pa and sb[1] != pb[1] and not sb[3] and sa[3]:
                a.pause()
            if pa and sa[3] and not pa[3]:
                b.pause()
            src, dst = (b, a) if pa and (sb[1] != pb[1] or (sb[3] and not sa[3])) else (a, b)
            if sa[1] != sb[1]:
                v = dst.v
                if src.spatial:
                    if v.ordered != src.v.ordered:
                        v.timeline.setCurrentIndex(src.v.timeline.currentIndex())
                    v.position, v.phase = src.v.position, src.v.phase
                    v.show_now()
                else:
                    v.file.setCurrentIndex(src.v.file.currentIndex())
                    v.seek(src.v.canvas.frame)
            self.last = self.snapshot(a), self.snapshot(b)
        except Exception as e:
            self.stop()
            W.QMessageBox.warning(self.a.v, "Link stopped", str(e))

    def stop(self, closing=None):
        if self.stopped:
            return
        self.stopped = True
        self.clock.stop()
        self.clock.deleteLater()
        self.a.peer = self.b.peer = None
        for side in (self.a, self.b):
            side.compare_action.setText(side.compare_title)
            if side.spatial:
                side.report.setVisible(False)
        self.a.v.setWindowTitle(self.old_title)
        if closing is not self.a:
            self.a.v.restoreGeometry(self.original)
        if closing is not self.b:
            self.b.v.close()
        if self.lease:
            self.lease.unlock()


def geometry(source, target, seed=201):
    """Sample by triangle area to avoid overweighting patches with dense tessellation."""
    import numpy as np

    triangles = source.triangulate() if not source.is_all_triangles else source
    faces = triangles.faces.reshape(-1, 4)[:, 1:]
    area = np.asarray(
        triangles.compute_cell_sizes(length=False, volume=False, area=True).cell_data["Area"]
    )
    if not len(area) or not np.isfinite(area).all() or area.sum() <= 0:
        raise ValueError("This surface has no positive finite area.")
    rng = np.random.default_rng(seed)
    sample = faces[rng.choice(len(faces), size=10000, p=area / area.sum())]
    p, q, r = triangles.points[sample].transpose(1, 0, 2)
    u = np.sqrt(rng.random((len(p), 1)))
    v = rng.random((len(p), 1))
    points = (1 - u) * p + u * ((1 - v) * q + v * r)
    _, nearest = target.find_closest_cell(points, return_closest_point=True)
    dist = np.linalg.norm(nearest - points, axis=1)
    return dict(
        triangles=len(faces),
        area_mm2=float(area.sum()),
        samples=len(dist),
        seed=seed,
        median_mm=float(np.median(dist)),
        p95_mm=float(np.percentile(dist, 95)),
    )


def report(owner):
    from .projects import signatures, write

    a, b = owner.peer.a, owner.peer.b
    a.pause()
    b.pause()
    data = {
        "unit": "mm",
        "metric": "Area-uniform random samples to closest triangle on other mesh",
        "interpretation": "Geometric disagreement only. Neither surface is ground truth.",
    }
    lines = []
    for name, source, target in [("A", a, b), ("B", b, a)]:
        stats = geometry(source.v.vessel_mesh, target.v.vessel_mesh)
        spec = pipeline.read_run(run_dir(source))
        method = spec.get("reconstruction_plugin", {"id": "Jerman"})
        data[name] = dict(run=source.name, method=method, signatures=signatures(source), **stats)
        lines.append(
            f"{name}   ·   {method['id']}   ·   {source.name}\n"
            f"{stats['triangles']:,} triangles   ·   {stats['area_mm2']:.5g} mm²\n"
            f"Distance to other mesh   ·   median {stats['median_mm'] * 1000:.3g} µm   ·   P95 {stats['p95_mm'] * 1000:.3g} µm"
        )
    box = W.QMessageBox(owner.v)
    box.setWindowTitle("Compare surface geometry")
    box.setText("\n\n".join(lines))
    box.setInformativeText(
        "10,000 area-weighted samples per surface, all triangles in the original coordinate frame. These distances describe disagreement. They do not establish accuracy or diameter."
    )
    save = box.addButton("Save JSON", W.QMessageBox.ButtonRole.ActionRole)
    box.addButton(W.QMessageBox.StandardButton.Close)
    box.exec()
    if box.clickedButton() == save:
        path, _ = W.QFileDialog.getSaveFileName(
            owner.v, "Save comparison", str(owner.folder / "surfaces.json"), "JSON (*.json)"
        )
        if path:
            write(path, data)
