"""Portable, versioned state for a completed run. Project files never supply executable paths."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .bookmark_store import camera_view, clean_name, recording_key
from .directions import unit_vector
from .quick_guide import APP_VERSION
from ulmvis.measured.styles import current_look

SCHEMA = "ulmvis-project-1"


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(folder, spatial):
    folder = Path(folder).resolve()
    if spatial:
        meta = json.loads((folder / "scene.json").read_text("utf8"))
        parts = [recording_key(meta), meta.get("acquisition_files", [])]
        names = [meta[k]["file"] for k in ("points", "index")]
    else:
        meta = json.loads((folder / "bubbles.json").read_text("utf8"))
        parts = [meta["files"]]
        names = [f["cache"] for f in meta["files"]]
    for name in names:
        path = (folder / name).resolve()
        if not path.is_relative_to(folder):
            raise ValueError("Expected a local cache file.")
        parts.append(file_hash(path))
    return hashlib.sha256(json.dumps(parts, sort_keys=True, allow_nan=False).encode()).hexdigest()


def signatures(owner):
    v = owner.v
    if owner.digest is None:
        base = v.measured_path if owner.spatial else v.folder
        owner.digest = dict(
            recording=identity(base, owner.spatial),
            surface=file_hash(v.vessel_mesh_path) if owner.spatial and v.vessel_mesh_path else None,
        )
    return owner.digest


def native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def dumps(data):
    return json.dumps(data, indent=2, ensure_ascii=False, default=native, allow_nan=False)


def write(path, data):
    payload = dumps(data).encode("utf8")
    if len(payload) > 64 * 1024 * 1024:
        raise ValueError("Project exceeds 64 MB.")
    dest = C.QSaveFile(str(path))
    if not dest.open(C.QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(dest.errorString())
    if dest.write(payload) != len(payload) or not dest.commit():
        dest.cancelWriting()
        raise OSError(dest.errorString())


def read(path):
    path = Path(path)
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Project exceeds 64 MB.")
    data = json.loads(path.read_text("utf-8-sig"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("Unsupported ULMvis project.")
    name = data.get("run")
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or name in ("", ".", "..")
        or ":" in name
    ):
        raise ValueError("Invalid run name.")
    return data


def snapshot(owner, paired=False):
    if paired and owner.peer:
        owner.peer.sync()
    v = owner.v
    data = dict(
        schema=SCHEMA,
        app=APP_VERSION,
        run=owner.name,
        dimensions=3 if owner.spatial else 2,
        signatures=signatures(owner),
        location=owner.location(),
        direction=v.axis_box.state(),
        lines=owner.records.all(),
        measure=v.measure.active,
        method=v.measure.target.currentData(),
        notes=getattr(owner, "notes", ""),
        history=owner.past,
        future=owner.future,
    )
    if owner.spatial:
        data.update(
            style=v.look,
            colour=v.color_mode,
            branch=v.branch_box.isChecked(),
            light=v.light,
            ruler=v.scale_box.isChecked(),
            surface=v.vessel_box.isChecked(),
            opacity=v.vessel_opacity.value(),
            axes=v.research.axes.isChecked(),
            selection=v.selected,
            rate=v.rate,
            fold=v.fold.isChecked(),
            view_mode=v.mode,
            parallel_focus=v._parallel_focus,
            block=v.last_block,
            bookmarks=[dict(name=i["name"], view=i["view"]) for i in v.bookmarks.store.views()],
        )
        meta = v.data.data.meta
        data["calibration"] = {
            k: meta.get(k)
            for k in ("source_hz", "rates", "grid", "reference", "world_bounds", "frames_per_file")
        }
    else:
        data.update(
            layer=v.canvas.layer,
            colour=v.canvas.mode,
            live=v.live.isChecked(),
            trail=v.tail.value(),
            selection=v.canvas.selected,
            rate=v.rate.currentData(),
            calibration={
                k: v.info.get(k)
                for k in ("horizontal", "axis", "fps", "first", "last", "unit", "slab_y_mm")
            },
        )
    data.update(map_settings=owner.maps, film=owner.film)
    if paired and owner.peer:
        peer = owner.peer
        other = peer.b if peer.a is owner else peer.a
        data["comparison"] = snapshot(other)
    return json.loads(dumps(data))


def check(ok, msg="Invalid project settings."):
    if not ok:
        raise ValueError(msg)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and abs(value) < 1.0e12


def _measurement_index(tool, method):
    """Choose the free ruler for retired tools without changing stored 3D lines."""
    return tool.target.findData("plane" if method in ("auto", "surface") else method)


def validate(owner, data):
    v = owner.v
    dim = 3 if owner.spatial else 2
    check(data["schema"] == SCHEMA and data["dimensions"] == dim)
    check(
        signatures(owner) == data["signatures"],
        "This project belongs to different observations or a different surface.",
    )

    def vector(p, n):
        check(len(p) == n and all(map(finite, p)))

    def where(loc):
        i, f = loc["file"], loc["frame"]
        check(type(i) is int and type(f) is int)
        if dim == 3:
            check(0 <= i <= len(v.data.names))
            check(1 <= f <= (v.data.file_frames(i - 1) if i else v.data.frames(False)))
            camera_view(loc["camera"])
            vector(loc["plane"], 4)
            check(0 <= loc["phase"] < 1 and finite(loc["slab"]) and loc["slab"] > 0)
        else:
            check(1 <= i <= len(v.files))
            info = v.files[i - 1]
            check(info["first"] <= f <= info["last"])
            check(0.00001 <= loc["zoom"] <= 150)
            vector(loc["centre"], 2)

    where(data["location"])
    if data["direction"] is not None:
        unit_vector(data["direction"], dim)
    for k in ("history", "future"):
        check(len(data[k]) <= 60)
        for loc in data[k]:
            where(loc)
    check(len(data["lines"]) <= 3000)
    for line in data["lines"]:
        clean_name(line["name"])
        check(
            len(line["points"]) == len(line["sources"]) == 2
            and all(isinstance(x, str) for x in line["sources"])
        )
        for point in line["points"]:
            vector(point, dim)
        where(line["context"])
        check(type(line["visible"]) is bool)
        check(
            line["method"] in (("plane", "auto", "bubble", "surface") if dim == 3 else ("planar",))
        )
    pick = data["selection"]
    check(pick is None or type(pick) is int and pick >= 0)
    if dim == 3:
        check(
            v.style_box.findData(current_look(data["style"])) >= 0
            and data["colour"] in ("speed", "direction", "branch")
        )
        check(_measurement_index(v.measure, data["method"]) >= 0)
        check(0 <= data["block"] < len(v.data.names) and data["view_mode"] in v.views)
        check(2 <= data["opacity"] <= 100 and data["light"] in ("left", "right"))
        if data["parallel_focus"] is not None:
            vector(data["parallel_focus"], 3)
        for b in data["bookmarks"]:
            clean_name(b["name"])
            camera_view(b["view"])
    else:
        check(v.mode.findData(data["colour"]) >= 0 and data["layer"] in ("off", "path", "points"))
        check(0 <= data["trail"] <= 100)
    check((v.speed_box if dim == 3 else v.rate).findData(data["rate"]) >= 0)
    check(isinstance(data["notes"], str))
    check(isinstance(data.get("map_settings", {}), dict))
    for s in data.get("map_settings", {}).values():
        check(isinstance(s, dict))
        for k in ("minimum", "limit", "bin_um"):
            check(finite(s[k]) and s[k] > 0)
        vector(s["offset"], dim)
        unit_vector(s["direction_axis"], dim)
    if dim == 3 and (film := data.get("export", data.get("film"))):
        check(isinstance(film["views"], dict) and len(film["views"]) <= 1000)
        check(film["plan"]["mode"] in ("auto", "fixed", "move", "orbit"))


def apply(owner, data, bookmarks=True):
    validate(owner, data)
    owner.dismiss_track()
    v = owner.v
    owner.pause()
    owner.replaying = True
    try:
        v.measure.button.setChecked(False)
        if owner.spatial:
            v.style_box.setCurrentIndex(v.style_box.findData(current_look(data["style"])))
            with C.QSignalBlocker(v.branch_box), C.QSignalBlocker(v.colour_picker):
                v.branch_box.setChecked(data["branch"])
                v.colour_picker.setCurrentIndex(
                    v.colour_picker.findData("speed" if data["colour"] == "speed" else "direction")
                )
            v.branch_box._sync()
            v.axis_box.set_axis(data["direction"])
            v.change_axis()
            check(v.color_mode == data["colour"], "The requested palette is not ready.")
            if v.light != data["light"]:
                v.change_light()
            v.scale_box.setChecked(data["ruler"])
            v.vessel_opacity.setValue(data["opacity"])
            v.vessel_box.setChecked(data["surface"])
            owner.compass.setVisible(data["axes"])
            owner.axes.setChecked(data["axes"])
            v.speed_box.setCurrentIndex(v.speed_box.findData(data["rate"]))
            v.mode = data["view_mode"]
            v.last_block = data["block"]
            v.measure.target.setCurrentIndex(_measurement_index(v.measure, data["method"]))
            owner.goto(data["location"])
            v._parallel_focus = data["parallel_focus"]
            v.select(data["selection"])
            v.fold.setChecked(data["fold"])
            if bookmarks:
                # Merge without replacing another session's edited cameras.
                existing = v.bookmarks.store.views()
                for item in data["bookmarks"]:
                    if any(
                        item["view"] == x["view"] and item["name"] == x["name"] for x in existing
                    ):
                        continue
                    name = item["name"]
                    used = {x["name"].casefold() for x in existing}
                    if name.casefold() in used:
                        n = 2
                        while (name[:82] + f" ({n})").casefold() in used:
                            n += 1
                        name = name[:82] + f" ({n})"
                    v.bookmarks.store.change("add", name=name, view=item["view"])
                    existing = v.bookmarks.store.views()
                v.bookmarks.refresh()
        else:
            owner.goto(data["location"])
            v.axis_box.set_axis(data["direction"])
            v.layer.setCurrentIndex(v.layer.findData(data["layer"]))
            v.mode.setCurrentIndex(v.mode.findData(data["colour"]))
            v.live.setChecked(data["live"])
            v.tail.setValue(data["trail"])
            v.rate.setCurrentIndex(v.rate.findData(data["rate"]))
            v.canvas.selected = data["selection"]
            v.rebuild()
        owner.maps = data.get("map_settings", {})
        owner.film = data.get("export") if owner.spatial and "export" in data else data.get("film")
        owner.notes = data["notes"]
        v.measure.button.setChecked(data["measure"])
        owner.records.load(data["lines"])
        owner.past, owner.future = data["history"], data["future"]
        owner.refresh_history()
        owner.status()
    finally:
        owner.replaying = False


def choose(owner, action):
    v = owner.v
    owner.pause()
    if action == "save":
        name, _ = W.QFileDialog.getSaveFileName(
            v, "Save project", str(owner.folder / (owner.name + ".ulm.json")), "ULMvis (*.ulm.json)"
        )
        if name:
            notes, ok = W.QInputDialog.getMultiLineText(
                v, "Project", "Optional research notes", getattr(owner, "notes", "")
            )
            if not ok:
                return
            owner.notes = notes
            write(name, snapshot(owner, paired=True))
    else:
        name, _ = W.QFileDialog.getOpenFileName(
            v, "Restore project", str(owner.folder), "ULMvis project or figure record (*.json)"
        )
        if name:
            from .session_state import restore_pair

            restore_pair(owner, read(name))
