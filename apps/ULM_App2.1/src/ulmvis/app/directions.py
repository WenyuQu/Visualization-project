"""Direction conventions shared by the planar, volumetric and map views."""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore as C
from PySide6 import QtWidgets as W


def unit_vector(values, n):
    a = np.asarray(values, dtype=float)
    length = np.linalg.norm(a)
    if a.shape != (n,) or not np.isfinite(length) or length < 1e-12:
        raise ValueError(f"Enter a non-zero direction with {n} finite components.")
    return a / length


def axis_name(vector, axes):
    for name, v in zip(axes, np.eye(len(axes))):
        if np.allclose(vector, v, rtol=0.0, atol=1.0e-10):
            return name
    return "(" + ", ".join(f"{c:+.3g}" for c in vector) + ")"


class DirectionBox(W.QComboBox):
    changed = C.Signal()

    def __init__(self, axes, reference=None):
        super().__init__()
        self.setMinimumContentsLength(12)
        self.setSizeAdjustPolicy(self.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setToolTip(
            "A positive displacement is gold. Negative is blue. This setting does not rotate the data."
        )
        self.reset_axes(axes, reference)
        self.activated.connect(self.choose)

    def reset_axes(self, axes, reference=None):
        self.axes = tuple(axes)
        self.reference = (
            unit_vector(reference, len(axes)) if reference is not None else np.eye(len(axes))[-1]
        )
        self.clear()
        self.addItem("Dataset reference" if reference is not None else "Vertical · " + axes[-1])
        self.addItems(list(axes) + ["Custom axis…"])
        self.index = 0
        self.vector = self.reference.copy()

    def choose(self, index):
        if index == self.count() - 1:
            txt, ok = W.QInputDialog.getText(
                self,
                "Custom direction",
                ", ".join(self.axes),
                text=", ".join(f"{v:.8g}" for v in self.vector),
            )
            if not ok:
                self.setCurrentIndex(self.index)
                return
            try:
                self.set_axis([float(v) for v in txt.split(",")])
            except ValueError as e:
                self.setCurrentIndex(self.index)
                W.QMessageBox.warning(self, "Check direction", str(e))
                return
        else:
            self.set_axis(None if not index else np.eye(len(self.axes))[index - 1], index)
        self.changed.emit()

    def set_axis(self, values, index=None):
        self.vector = (
            self.reference.copy() if values is None else unit_vector(values, len(self.axes))
        )
        if index is None:
            index = (
                0
                if values is None
                else next(
                    (
                        i
                        for i, v in enumerate(np.eye(len(self.axes)), 1)
                        if np.allclose(self.vector, v, rtol=0.0, atol=1e-10)
                    ),
                    self.count() - 1,
                )
            )
        self.index = index
        self.setCurrentIndex(index)
        self.setToolTip(
            "Positive = gold · Negative = blue\nAxis " + axis_name(self.vector, self.axes)
        )

    def state(self):
        return self.vector.tolist() if self.index else None


def directional_labels(rows, vector):
    """One sign per track in acquisition order. Do not overwrite packed observations."""
    unit = unit_vector(vector, 3)
    ids = rows["uid"]
    n = int(ids.max(initial=0)) + 1
    if n > max(50_000_000, 10 * len(ids)):
        raise ValueError("Track IDs are too sparse for the direction lookup.")
    start = np.full(n, len(ids), "i4")
    end = np.full(n, -1, "i4")
    for i in range(0, len(ids), 1_000_000):
        p = np.arange(i, min(i + 1_000_000, len(ids)), dtype="i4")
        part = ids[i : i + len(p)]
        np.minimum.at(start, part, p)
        np.maximum.at(end, part, p)
    labels = np.full(n, 2, "u1")
    for i in range(0, n, 250_000):
        group = np.flatnonzero(end[i : i + 250_000] > start[i : i + 250_000]) + i
        change = rows["p"][end[group]].astype(float) - rows["p"][start[group]]
        d = np.sum(change * unit, axis=1)
        labels[group] = np.where(d > 0.0, 0, np.where(d < 0.0, 1, 2))
    return labels


def map_bin(meta, grids, u, v):
    """Map a fractional image position back to the exact physical bin."""
    for p in meta["panels"]:
        x0, y0, x1, y1 = p["preview_box"]
        if not (x0 <= u <= x1 and y0 <= v <= y1):
            continue
        a, b, c, d = p["preview_limits"]
        x, z = a + (b - a) * (u - x0) / (x1 - x0), d + (c - d) * (v - y0) / (y1 - y0)
        left, right, low, high = p["extent_mm"]
        k = p["key"]
        h, w = grids[k + "_positive"].shape
        i, j = (
            int(np.floor(w * (x - left) / (right - left))),
            int(np.floor(h * (z - low) / (high - low))),
        )
        if 0 <= i < w and 0 <= j < h:
            return p, i, j, int(grids[k + "_positive"][j, i]), int(grids[k + "_negative"][j, i])


def contributors(xyz, ids, meta, panel, i, j, *, hues=None):
    """Recover one actual row per eligible voter, including its original depth."""
    axes = meta["axes"]
    settings = meta["settings"]
    step = settings["bin_um"]
    offset = settings["offset"]
    coords = [axes.index(panel[k]) for k in ("horizontal", "vertical")]
    hits = []
    for first in range(0, len(ids), 500000):
        block = xyz[first : first + 500000]
        take = np.ones(len(block), bool)
        for ax, cell, x0 in zip(coords, (i, j), panel["extent_mm"][::2]):
            target = round((x0 - offset[ax]) * 1000.0 / step) + cell
            take &= np.floor(block[:, ax].astype(float) * 1000.0 / step) == target
        if "normal" in panel:
            n = axes.index(panel["normal"])
            lo, hi = panel["interval_mm"]
            z = block[:, n].astype(float) + offset[n]
            take &= (z >= lo) & (z < hi)
        hits.append(np.flatnonzero(take) + first)
    found = np.concatenate(hits)
    if not len(found):
        return []
    groups, ix = np.unique(ids[found], return_index=True)
    mask = np.flatnonzero(np.isin(ids, groups))
    idx = mask[np.argsort(ids[mask], kind="stable")]
    first = np.r_[0, np.flatnonzero(np.diff(ids[idx])) + 1]
    last = np.r_[first[1:] - 1, len(idx) - 1]
    displacement = xyz[idx[last]].astype(float) - xyz[idx[first]]
    delta = np.sum(displacement * meta["direction_axis"], axis=1)
    if hues is not None:
        code = hues[idx[first]]
        delta = np.where(code == 0, 1, np.where(code == 1, -1, 0))
    eligible = (last - first + 1 >= settings["minimum"]) & (delta != 0)
    return [
        (int(row), int(np.sign(sign))) for row, sign, ok in zip(found[ix], delta, eligible) if ok
    ]
