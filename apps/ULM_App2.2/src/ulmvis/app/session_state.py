"""Keep per-project film choices and paired views separate from camera-only bookmarks."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
from PySide6 import QtCore as C


def capture_film(editor):
    return dict(
        plan=asdict(editor.plan()),
        views={k: asdict(pose) for k, pose in editor.scene.views.items()},
        ordered=editor.scene.ordered,
    )


def restore_film(editor, settings):
    from ulmvis.measured import film
    from ulmvis.measured.styles import current_look

    from .film_scene import Pose
    from .tour_search import automatic

    if settings.get("ordered", editor.scene.ordered) != editor.scene.ordered:
        editor.note.setText("The saved film uses another timeline. Switch timelines to reuse it.")
        return
    plan = settings["plan"]
    mode = plan["mode"]
    page = editor.pages[mode]
    for name, props in settings["views"].items():
        if name in editor.scene.views:
            continue
        pose = dict(props)
        for k, shape in [("axes", (3, 3)), ("center", (3,)), ("focus", (3,))]:
            if k == "focus" and pose[k] is None:
                continue
            pose[k] = np.array(pose[k], dtype=float)
            if pose[k].shape != shape or not np.all(np.isfinite(pose[k])):
                raise ValueError("Invalid saved camera.")
        if not np.allclose(pose["axes"] @ pose["axes"].T, np.eye(3), atol=1.0e-5) or not (
            0 < pose["height"] < 1.0e8
        ):
            raise ValueError("Invalid saved projection.")
        editor.scene.views[name] = Pose(**pose)
        for row in editor.pages.values():
            row.first.addItem(name, name)
            row.last.addItem(name, name)
    if editor.file is not None:
        editor.file.setCurrentIndex(plan["start_file"])
    editor.start.setValue(plan["start"])
    editor.ruler.setChecked(plan["ruler"])
    editor.depth.setChecked(plan["full_depth"])
    editor.fps.setValue(plan["fps"])
    with C.QSignalBlocker(editor.quality):
        editor.quality.setValue(plan["quality"])
    for i, (_, size) in enumerate(film.RESOLUTIONS):
        if tuple(size) == tuple(plan["size"]):
            editor.size_box.setCurrentIndex(i)
    for field, val in [
        (editor.speed, plan["rate"]),
        (editor.style, current_look(plan["look"])),
        (editor.colour, "direction" if plan["colour"] == "branch" else plan["colour"]),
        (page.first, plan["first"]),
        (page.last, plan["last"]),
    ]:
        if field.findData(val) >= 0:
            field.setCurrentIndex(field.findData(val))
        elif field == page.last and mode == "auto" and automatic(val):
            field.addItem("Saved automatic target", val)
            field.setCurrentIndex(field.count() - 1)
    editor.branch_box.setChecked(plan["colour"] == "branch")
    for box, t in zip(page.times, plan["times"]):
        box.setValue(t)
    page.angle.setValue(plan["angle"])
    editor.choose(mode)


def restore_pair(owner, record):
    from .comparison import candidates, link
    from .projects import apply, validate

    if owner.peer:
        raise ValueError("End the current comparison before restoring another project.")
    other = record.get("comparison")
    match = None
    if other and other["run"] != record["run"]:
        match = next((p for p in candidates(owner) if p.name == other["run"]), None)
        if not match:
            raise ValueError("The paired reconstruction is unavailable in this workspace.")
    apply(owner, record)
    if other:
        pair = link(
            owner, match, testing=owner.v.testAttribute(C.Qt.WidgetAttribute.WA_DontShowOnScreen)
        )
        try:
            validate(pair.b, other)
            pair.initial_state = other
        except Exception:
            pair.stop()
            raise
