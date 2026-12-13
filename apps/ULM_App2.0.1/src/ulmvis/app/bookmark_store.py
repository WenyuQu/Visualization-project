"""Named views shared by the viewer sessions of one portable run."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QIODevice, QLockFile, QSaveFile


def recording_key(meta):
    """Keep bookmarks portable while separating different measured selections."""
    fields = {k: meta.get(k) for k in (
        "blocks", "heads", "tracks", "counts_per_block", "source_frames", "source_hz",
        "world_bounds", "reference", "track_ends", "points", "index", "frames_per_file", "rates",
    )}
    raw = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def clean_name(value):
    if not isinstance(value, str):
        raise ValueError("Enter a bookmark name.")
    value = " ".join(value.split())
    if not 1 <= len(value) <= 96:
        raise ValueError("Use a bookmark name with 1 to 96 characters.")
    return value


def camera_view(s):
    """Return only the camera geometry, including for older full-scene bookmarks."""

    def number(value):
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) >= 1.e15:
            raise ValueError
        return float(value)

    def point(values):
        if not isinstance(values, (list, tuple)) or len(values) != 3:
            raise ValueError
        return [number(x) for x in values]

    try:
        position, target, up = (point(s[k]) for k in ("position", "target", "up"))
        focus = None if s.get("focus") is None else point(s["focus"])
        width, height = s["viewport"]
        if any(type(n) is not int or not 1 <= n <= 1000000 for n in (width, height)):
            raise ValueError
        a, b, c = (x-y for x, y in zip(position, target))
        u, v, z = up
        distance = math.hypot(a, b, c)
        if (distance < 1.e-12 or math.hypot(u, v, z) < 1.e-12 or
                math.hypot(b*z-c*v, c*u-a*z, a*v-b*u) <= 1.e-10 * distance * math.hypot(u, v, z)):
            raise ValueError

        # The vertical span at the orbit target works for both projections.
        # Legacy perspective views need their actual eye distance and field angle.
        if "height_mm" in s:
            span = number(s["height_mm"])
        elif s["style"] == "spectral":
            angle = number(s["angle"])
            if not 0 < angle < 179:
                raise ValueError
            span = 2. * distance * math.tan(math.radians(angle / 2.))
        else:
            span = 2. * number(s["parallel_scale"])
        if not 1.e-12 < span < 1.e15:
            raise ValueError
        return dict(position=position, target=target, up=up, height_mm=span,
                    focus=focus, viewport=[width, height])
    except (KeyError, TypeError, OverflowError, ValueError) as exc:
        raise ValueError("This bookmark contains invalid camera information.") from exc


class BookmarkStore:
    """Read the latest file under a short write lock, then commit atomically."""

    def __init__(self, path, recording):
        self.path = Path(path)
        self.recording = recording

    def _read(self):
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        try:
            data = json.loads(raw)
            items = data["bookmarks"]
            if data["schema"] not in (1, 2) or not isinstance(items, list):
                raise ValueError()
            ids = set()
            for item in items:
                if (not isinstance(item["id"], str) or item["id"] in ids or
                        not isinstance(item["recording"], str) or
                        clean_name(item["name"]) != item["name"] or
                        not isinstance(item["view"], dict)):
                    raise ValueError()
                ids.add(item["id"])
            return items
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Cannot read {self.path.name}. The existing file has been preserved.") from exc

    def views(self):
        return [i for i in self._read() if i["recording"] == self.recording]

    def change(self, action, *, original=None, name=None, view=None):
        if action not in ("add", "update", "rename", "delete"):
            raise ValueError("Unknown bookmark action.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(self.path)+".lock")
        if not lock.tryLock(250):
            raise OSError("Another viewer is saving bookmarks. Please try again.")
        try:
            items = self._read()
            if action == "add":
                item = dict(id=uuid4().hex, recording=self.recording)
                items.append(item)
            else:
                item = next((i for i in items if i["recording"] == self.recording and i == original), None)
                if item is None:
                    raise ValueError("This bookmark changed in another window. Select it again.")
            if action in ("add", "rename"):
                label = clean_name(name)
                if any(i is not item and i["recording"] == self.recording and
                       i["name"].casefold() == label.casefold() for i in items):
                    raise ValueError("That name is in use. Choose another name or update the saved view.")
                item["name"] = label
            if action in ("add", "update"):
                if not isinstance(view, dict):
                    raise ValueError("No view to save.")
                item["view"] = camera_view(view)
            if action == "delete":
                items.remove(item)
            payload = json.dumps({"schema": 2, "bookmarks": items}, ensure_ascii=False,
                                 allow_nan=False, indent=2).encode("utf-8")
            out = QSaveFile(str(self.path))
            if not out.open(QIODevice.OpenModeFlag.WriteOnly):
                raise OSError(out.errorString())
            if out.write(payload) != len(payload):
                out.cancelWriting()
                raise OSError(out.errorString())
            if not out.commit():
                raise OSError(out.errorString())
            return item["id"]
        finally:
            lock.unlock()
