"""Read planar localisations without inventing a third coordinate or a time base."""
from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatlabOpaque

from . import pipeline

UNITS = {"mm": 1., "um": .001, "µm": .001, "μm": .001, "m": 1000., "cm": 10.}
HELP = ("Use a Level 5 MAT file (-v7) with numeric vectors X, Z (or Y), frame and "
        "track_id, or a tracks_2d matrix with columns X, Z, frame, track_id.")


def looks_planar(path):
    """Suggest a mode from small Level 5 headers. Never decode a large 3D file in the UI."""
    try:
        with Path(path).open("rb") as f:
            h = f.read(128)
            if h[126:] not in (b"IM", b"MI"):
                return False
            endian = "<" if h[126:] == b"IM" else ">"
            names = set()
            for _ in range(32):
                tag = f.read(8)
                if len(tag) < 8:
                    break
                kind, size = struct.unpack(endian + "II", tag)
                end = f.tell() + size
                if not size or kind not in (14, 15):
                    break
                head = f.read(min(size, 512))
                f.seek(end)
                if kind == 15:
                    head = zlib.decompressobj().decompress(head, 512)
                else:
                    head = tag + head
                if b"MCOS" in head[:160] and b"table" in head[:160]:
                    return True
                if len(head) < 44:
                    break
                # Skip flags and the padded dimensions element. Read both MAT name encodings.
                n = struct.unpack_from(endian + "I", head, 28)[0]
                i = 32 + ((n + 7) // 8) * 8
                if i + 8 > len(head):
                    break
                small = struct.unpack_from(endian + "I", head, i)[0] > 65535
                length = 4 if small else struct.unpack_from(endian + "I", head, i+4)[0]
                j = i + (4 if small else 8)
                name = head[j:j+length].rstrip(b"\0").lower()
                if name in (b"sl_linked", b"tracks"):
                    return False
                if name in (b"tracks_2d", b"tracks2d"):
                    return True
                names.add(name)
            return (b"x" in names and len(names & {b"y", b"z"}) == 1 and
                    b"frame" in names and bool(names & {b"track_id", b"track_index"}))
    except (OSError, ValueError, struct.error, zlib.error, OverflowError):
        return False


def _table(workspace):
    """Decode the single-table MCOS layout used by the published human tULM example.

    A MAT subsystem starts with a short header. Its first unnamed matrix holds the
    wrapper. A second unnamed matrix would overwrite it in SciPy's dictionary.
    Reject unrecognised layouts rather than guessing column positions.
    """
    b = workspace.tobytes()
    if b[2:4] not in (b"IM", b"MI"):
        raise ValueError(HELP)
    kind, size = struct.unpack_from(("<" if b[2:4] == b"IM" else ">") + "II", b, 8)
    if kind != 14 or size > len(b) - 16:
        raise ValueError(HELP)
    stream = io.BytesIO(b" " * 116 + bytes(8) + b[:4] + b[8:16+size])
    container = loadmat(stream, squeeze_me=True, struct_as_record=False)["__function_workspace__"]
    wrapper = np.asarray(container).item().MCOS[0]
    if wrapper[1] != "FileWrapper__":
        raise ValueError(HELP)
    slots = wrapper[2].ravel()
    if len(slots) != 11 or slots[3] != 2:
        raise ValueError(HELP)
    cols, names = slots[2].ravel(), slots[7].ravel()
    if (slots[6] != len(names) or len(cols) != len(names)
            or not all(isinstance(n, str) for n in names)
            or any(np.size(v) != slots[4] for v in cols)):
        raise ValueError(HELP)
    units = np.atleast_1d(getattr(slots[8], "VariableUnits", [])).ravel()
    if len(units) not in (0, len(names)):
        raise ValueError(HELP)
    return dict(zip(names, cols)), dict(zip(names, units))


def read_columns(path):
    try:
        obj = loadmat(path, squeeze_me=True, struct_as_record=False)
    except NotImplementedError as exc:
        raise ValueError("For 2D, export the vectors from MATLAB with save(...,'-v7').") from exc
    fields = {k: v for k, v in obj.items() if not k.startswith("__")}
    tables = [v for v in fields.values() if isinstance(v, MatlabOpaque)]
    units = {}
    if tables:
        if len(tables) != 1 or tables[0].size != 1 or tables[0][0][1] != "table":
            raise ValueError(HELP)
        try:
            cols, units = _table(obj["__function_workspace__"])
        except (AttributeError, IndexError, TypeError, KeyError, ValueError, struct.error) as exc:
            raise ValueError("Unsupported MATLAB table layout. " + HELP) from exc
        extra = {k: v for k, v in fields.items() if not isinstance(v, MatlabOpaque)}
        if set(extra) & set(cols):
            raise ValueError("Ambiguous table and vector names. " + HELP)
        fields = {**cols, **extra}
    elif len(fields) == 1 and hasattr(next(iter(fields.values())), "_fieldnames"):
        s = next(iter(fields.values()))
        fields = {k: getattr(s, k) for k in s._fieldnames}
    c = {k.lower(): v for k, v in fields.items()}
    if len(c) != len(fields):
        raise ValueError("Column names must be unique, ignoring case.")
    for key in ("tracks_2d", "tracks2d"):
        if key in c:
            a = np.atleast_2d(c.pop(key))
            if a.ndim != 2 or a.shape[1] != 4 or set(c) & {"x", "z", "frame", "track_id"}:
                raise ValueError(HELP)
            c.update(zip(("x", "z", "frame", "track_id"), a.T))
    return c, {k.lower(): str(v).strip().lower() for k, v in units.items()}


def _vector(a, key):
    v = np.atleast_1d(a)
    if v.ndim != 1 or v.dtype.kind not in "iuf" or not v.size:
        raise ValueError(f"{key} must be a nonempty, finite, real numeric vector.")
    finite = np.isfinite(v)
    if not finite.all():
        row = int(finite.argmin())
        raise ValueError(f"{key}, row {row + 1}: {v[row]} is not finite. Correct the source data and retry.")
    return v.astype(np.float64, copy=False)


def _integers(v, name):
    if np.any(np.abs(v) >= 2**53) or not np.array_equal(v, np.rint(v)):
        raise ValueError(f"{name} must use integer values within the exact numeric range.")
    return v.astype(np.int64)


def prepare_file(path, fps, unit):
    c, units = read_columns(path)
    if not np.isfinite(fps) or fps <= 0 or unit not in UNITS:
        raise ValueError("Supply a positive acquisition rate and a coordinate unit.")
    if "frame_rate_hz" in c:
        rate = _vector(c["frame_rate_hz"], "frame_rate_hz")
        if rate.size != 1 or not np.isclose(rate[0], fps, rtol=1e-8, atol=0):
            raise ValueError(f"Check the acquisition rate. The file reports {rate} Hz.")
    axes = set(c) & {"y", "z"}
    ids = set(c) & {"track_id", "track_index"}
    if len(axes) != 1 or len(ids) != 1 or not {"x", "frame"} <= c.keys():
        raise ValueError("Select one plane and one track ID column. " + HELP)
    axis, ident = axes.pop(), ids.pop()
    raw = ["x_raw", axis + "_raw", "frame_raw"]
    has_raw = bool(set(raw) & c.keys())
    keys = ["x", axis, "frame", ident] + (raw if has_raw else [])
    if set(keys) - c.keys():
        raise ValueError("Incomplete raw coordinate or frame columns.")
    v = {k: _vector(c[k], k) for k in keys}
    if len({len(x) for x in v.values()}) != 1:
        raise ValueError("All position, frame and track vectors must have the same length.")
    for k in ["x", axis] + (raw[:2] if has_raw else []):
        u = units.get(k, "")
        if u not in ("", "[]") and UNITS.get(u) != UNITS[unit]:
            raise ValueError(f"The table labels {k} in {u}. Check the coordinate unit.")
    scale = UNITS[unit]
    xk, zk, fk = raw if has_raw else ["x", axis, "frame"]
    track = _integers(v[ident], ident)
    frame = _integers(v[fk], fk)
    if int(frame.max()) - int(frame.min()) > 2147483646:
        raise ValueError("Frame span exceeds the playback slider range.")
    xy = np.column_stack((v[xk], v[zk])) * scale
    order = np.lexsort((frame, track))
    t, f, p = track[order], frame[order], xy[order]
    duplicate = (t[1:] == t[:-1]) & (f[1:] == f[:-1])
    if np.any(p[1:][duplicate] != p[:-1][duplicate]):
        raise ValueError("Conflicting positions share a track ID and frame. Check the IDs.")
    keep = np.r_[True, ~duplicate]
    t, f, p = t[keep], f[keep], p[keep]
    unique, first = np.unique(t, return_index=True)
    last = np.r_[first[1:] - 1, len(t) - 1]
    # A constant colour per track avoids flicker from frame-to-frame localisation noise.
    # This is projected net displacement per elapsed second, including any frame gaps.
    elapsed = (f[last] - f[first]) / fps
    vel = np.full((len(unique), 2), np.nan)
    np.divide(p[last] - p[first], elapsed[:, None], out=vel, where=elapsed[:, None] > 0)
    by_time = np.argsort(f, kind="stable")
    arrays = dict(xy=p[by_time], frame=f[by_time], group=np.searchsorted(unique, t[by_time]),
                  ids=unique, velocity=vel)
    if has_raw:
        # Preserve the supplied dense path only as a separate visual reference.
        # It must never add observations to playback, selection or localisation counts.
        arrays.update(path_xy=np.column_stack((v["x"], v[axis])) * scale,
                      path_group=np.searchsorted(unique, track))
    info = dict(name=Path(path).name, axis=axis.upper(), fps=float(fps), input_unit=unit,
                rows=len(track), positions=len(p), tracks=len(unique), first=int(f.min()),
                last=int(f.max()), raw_columns=has_raw, fields=[xk, zk, fk, ident])
    # Projected MAT files can describe their in-plane basis and repeated acquisitions.
    # Keep ordinary X/Z and X/Y inputs on the original path.
    if "projection_axes" in c:
        basis = np.asarray(c["projection_axes"], dtype=float)
        if (basis.shape != (2, 3) or not np.isfinite(basis).all()
                or not np.allclose(basis @ basis.T, np.eye(2), atol=1e-6)):
            raise ValueError("projection_axes must contain two orthonormal XYZ row vectors.")
        info["projection_axes"] = basis.tolist()
        if not np.allclose(basis, np.eye(3)[[0, "xyz".index(axis)]]):
            info.update(horizontal="U", axis="V")
    if "overlay_files" in c:
        count = _integers(_vector(c["overlay_files"], "overlay_files"), "overlay_files")
        if len(count) != 1 or count[0] < 1:
            raise ValueError("overlay_files must be one positive integer.")
        info["overlay_files"] = int(count[0])
    if "slab_y_mm" in c:
        slab = _vector(c["slab_y_mm"], "slab_y_mm")
        if len(slab) != 2 or slab[0] >= slab[1]:
            raise ValueError("slab_y_mm must give increasing lower and upper bounds.")
        info["slab_y_mm"] = slab.tolist()
    return arrays, info


def prepare(run):
    config = pipeline.read_run(run)
    settings = config["planar"]
    folder = run / pipeline.MEASURED
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    for i, item in enumerate(config["tracks"], 1):
        print(f"Reading {i}/{len(config['tracks'])}: {item['name']}", flush=True)
        try:
            arrays, info = prepare_file(run / "tracks" / item["name"], **settings)
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ValueError(f"{item['name']}: {error}") from error
        info["cache"] = f"plane_{i:04}.npz"
        np.savez(folder / info["cache"], **arrays)
        files.append(info)
        print(f"{info['positions']:,} positions in {info['tracks']:,} tracks", flush=True)
        del arrays
    # Publish the completion marker only when every independent acquisition is ready.
    tmp = folder / "planar.partial"
    tmp.write_text(json.dumps(dict(schema="ulmvis-plane-1", files=files), indent=2), encoding="utf-8")
    tmp.replace(folder / "bubbles.json")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
