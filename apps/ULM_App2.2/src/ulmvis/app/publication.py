"""Capture the current scene or re-render a figure with an optional project record."""

from __future__ import annotations

import math
from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6 import QtCore as C
from PySide6 import QtGui as G

from .directions import axis_name
from .projects import snapshot, write


def spatial_image(owner, w, h, ruler, measurements):
    from .distance_tool import distance_label, paint_distance
    from .film_scene import Plan, Scene
    from .measurement_overlays import on_same_plane, view_plane

    v = owner.v
    scene = Scene(v)
    try:
        # Keep fractional acquisition time. A film normally starts on an integer frame.
        scene.clock = lambda plan, t: (v.position, v.phase)
        pose = scene.views["Current view"]
        plan = Plan(look=v.look, colour=v.color_mode, ruler=ruler)
        parallel = bool(v.plotter.camera.GetParallelProjection())
        image = scene.render_pose(
            plan, 0.0, (w, h), pose, flow_orthographic=(v.look == "spectral" and parallel)
        )[0]
        if measurements:
            with G.QPainter(image) as pen:
                pen.setRenderHint(G.QPainter.RenderHint.Antialiasing)
                occupied = []
                for line in owner.records.all():
                    if not owner.records.visible(line):
                        continue
                    p = np.asarray(line["points"])
                    q = (p - pose.center) @ pose.axes.T
                    if not parallel:
                        d = v.plotter.camera.GetDistance()
                        if np.any(q[:, 2] >= d):
                            continue
                        q[:, :2] *= (d / (d - q[:, 2]))[:, None]
                    pixels = q[:, :2] * [h / pose.height, -h / pose.height] + [w * 0.5, h * 0.5]
                    if not np.any(((pixels >= 0) & (pixels < [w, h])).all(axis=1)):
                        continue
                    kind = "3D"
                    if line["method"] == "plane":
                        kind = (
                            "2D"
                            if on_same_plane(line["context"]["plane"], view_plane(v.plotter.camera))
                            else "2D original"
                        )
                    text = f"{line['name']} · {kind}  {distance_label(math.dist(*p))}"
                    paint_distance(pen, pixels, text, w, h, max(0.8, h / 880), occupied)
        return image
    finally:
        scene.close()
        if getattr(v, "performance", False):
            v._resident_look = None
        v._style_key = None
        v._render()


def store_image(result, path, record=None, **options):
    """Stage both files before publishing a figure. Preserve existing exports."""
    side = path.with_suffix(".ulm.json")
    if path.exists() or (record is not None and side.exists()):
        raise FileExistsError(
            "An image or project with this name already exists. Choose another name."
        )
    tmp = path.with_name("." + uuid4().hex + path.suffix)
    tmp_side = tmp.with_suffix(".ulm.json")
    try:
        result.save(tmp, **options)
        if record is not None:
            write(tmp_side, record)
        # Windows rename fails if another process created the destination.
        tmp.rename(path)
        if record is not None:
            try:
                tmp_side.rename(side)
            except OSError:
                path.unlink(missing_ok=True)
                raise
            return side
    finally:
        tmp.unlink(missing_ok=True)
        tmp_side.unlink(missing_ok=True)


def current_view(owner, path):
    """Keep the viewport capture path independent of project hashing and film setup."""
    from PIL import Image

    v = owner.v
    if owner.spatial:
        pixels = v.plotter.screenshot(return_img=True)
        if pixels is None:
            raise RuntimeError("The viewport is not ready. Try again after the frame appears.")
        result = Image.fromarray(np.asarray(pixels))
    else:
        from .film_scene import rgb_array

        canvas = v.canvas
        result = Image.fromarray(rgb_array(canvas.image(canvas.width() * 2, canvas.height() * 2)))
    store_image(result, Path(path))


def figure(
    owner, path, size, mode="Scientific", background="Native", dpi=300, *, save_project=True
):
    from PIL import Image

    from .film_scene import rgb_array

    v = owner.v
    path = Path(path)
    if path.exists() or (save_project and path.with_suffix(".ulm.json").exists()):
        raise FileExistsError(
            "An image or project with this name already exists. Choose another name."
        )
    w, h = map(int, size)
    if not (320 <= w <= 8192 and 240 <= h <= 8192 and w * h <= 34000000):
        raise ValueError("Unsupported figure size.")
    if owner.raw:
        raise ValueError("Return to the rendered view before exporting a figure.")
    record = snapshot(owner) if save_project else None
    ruler = mode != "Clean"
    labels = mode == "Scientific"
    if owner.spatial:
        im = spatial_image(owner, w, h, ruler, labels)
    else:
        c = v.canvas
        im = G.QImage(w, h, G.QImage.Format.Format_RGB888)
        old = c.ruler, c.selected
        try:
            c.ruler, c.selected = ruler, None
            with G.QPainter(im) as painter:
                c.draw(painter, w, h, c.frame, caption=False, measurement=labels)
        finally:
            c.ruler, c.selected = old
    if labels:
        loc = owner.location()
        axis = axis_name(v.axis_box.vector, v.axis_box.axes)
        mode_label = v.color_mode if owner.spatial else v.canvas.mode
        if mode_label in ("branch", "direction"):
            colour = (
                ("Branch consensus  ·  " if mode_label == "branch" else "")
                + "Gold + / Blue − "
                + axis
            )
        elif mode_label == "speed":
            colour = (
                "Median speed 0–40+ mm/s"
                if owner.spatial
                else f"Net speed 0–{v.canvas.limit:.3g} mm/s"
            )
        else:
            colour = "Localisation density"
        clock = "Overlay" if loc["file"] == 0 else f"File {loc['file']}"
        frame = loc["frame"] + loc.get("phase", 0)
        state = ""
        if owner.spatial:
            state = f"Slice ±{v.slab_depth:.3g} mm" if v.depth_slice else "Full depth"
            if v._focus_point is not None:
                state += " · Focus"
            if v.vessel_box.isChecked():
                state += " · Surface"
        text = f"{clock}   ·   Frame {frame:g}   ·   {colour}   {state}"
        with G.QPainter(im) as p:
            f = G.QFont("Segoe UI")
            f.setPixelSize(max(10, round(min(w / 64, h / 42))))
            p.setFont(f)
            pad = max(8, h // 56)
            text = p.fontMetrics().elidedText(text, C.Qt.TextElideMode.ElideRight, w - 4 * pad)
            p.fillRect(
                pad,
                pad,
                p.fontMetrics().horizontalAdvance(text) + 2 * pad,
                p.fontMetrics().height() + pad,
                G.QColor(11, 17, 27, 224),
            )
            p.setPen(G.QColor("#f9fbff"))
            p.drawText(2 * pad, pad + pad // 2 + p.fontMetrics().ascent(), text)
    rgb = rgb_array(im)
    result = Image.fromarray(rgb)
    if background != "Native":
        # The renderer supplies RGB. Only key out the dominant flat border colour.
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        colours, counts = np.unique(border, return_counts=True, axis=0)
        bg = colours[np.argmax(counts)]
        if counts.max() < 0.2 * len(border) or np.max(bg) > 65:
            raise ValueError("No uniform dark border found. Use Native for this view.")
        mask = (rgb == bg).all(axis=2)
        if background.startswith("White"):
            arr = rgb.copy()
            arr[mask] = 255
            result = Image.fromarray(arr)
        else:
            result.putalpha(Image.fromarray((~mask).astype("u1") * 255))
    if record is None:
        return store_image(result, path, dpi=(dpi, dpi))
    record["figure"] = dict(
        preset=mode,
        size_px=[w, h],
        background=background,
        dpi=dpi,
        measurements=labels,
        scale=ruler,
        colour_label=colour if labels else None,
        reconstruction_slice="clipped to slab"
        if owner.spatial and v.depth_slice and v.vessel_box.isChecked()
        else None,
    )
    return store_image(result, path, record, dpi=(dpi, dpi))
