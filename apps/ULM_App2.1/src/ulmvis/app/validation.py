"""Cheap launcher checks. The workers validate the actual observations during decoding."""
from __future__ import annotations

import errno
import sys
from pathlib import Path
import struct


def file_size(path: Path) -> int:
    """Reject obvious mistakes without parsing the contents of large MAT files in Qt."""
    if path.suffix.lower() != ".mat":
        raise ValueError(f"{path.name}: select a MATLAB track file (.mat).")
    if not path.is_file():
        raise ValueError(f"{path.name}: file unavailable. Check the path and select it again.")
    size = path.stat().st_size
    if not size:
        raise ValueError(f"{path.name} is empty. Select a MAT file containing tracks.")
    with path.open("rb") as source:
        header = source.read(520)
        if len(header) >= 128 and header[126:128] in (b"IM", b"MI"):
            return size
        # A MATLAB 7.3 file normally has a 512-byte user block. HDF5 allows larger blocks.
        offset = 0
        while offset + 8 <= size:
            if offset < len(header):
                magic = header[offset:offset + 8]
            else:
                source.seek(offset)
                magic = source.read(8)
            if magic == b"\x89HDF\r\n\x1a\n":
                return size
            offset = 512 if not offset else offset * 2
        # MATLAB v4 starts with five integers and has no magic bytes.
        if len(header) >= 20:
            for endian in ("<", ">"):
                kind, rows, cols, imag, length = struct.unpack_from(endian + "5i", header)
                if (0 <= kind <= 4052 and 0 <= rows and 0 <= cols
                        and imag in (0, 1) and 1 < length <= size - 20):
                    return size
    raise ValueError(f"{path.name}: invalid or truncated MAT header. Check the download or export the tracks again.")


def positive(value):
    return type(value) in (int, float) and 0 < value <= sys.float_info.max


def validate_manifest(value, run, schema, limit):
    """Validate only the manifest here. Completed runs need no original source drive."""
    def invalid(field):
        raise ValueError(f"{run.name}/run.json: invalid {field}. Restore a valid run or create a new one.")

    if not isinstance(value, dict) or value.get("schema") != schema:
        invalid("run format")
    if not all(isinstance(value.get(k), str) and value[k] for k in ("name", "created")):
        invalid("name or date")
    tracks = value.get("tracks")
    if not isinstance(tracks, list) or not 1 <= len(tracks) <= limit:
        invalid("track list")
    names = set()
    for track in tracks:
        if not isinstance(track, dict):
            invalid("track entry")
        name = track.get("name")
        if (not isinstance(name, str) or Path(name).name != name or not name.lower().endswith(".mat")
                or name.casefold() in names or not isinstance(track.get("source"), str)
                or not track["source"] or type(track.get("bytes")) is not int or track["bytes"] < 0):
            invalid("track details")
        names.add(name.casefold())
    if not isinstance(value.get("vessels", True), bool):
        invalid("reconstruction option")
    for key in ("sl_unit_um", "sl_frame_ms"):
        if value.get(key) is not None and not positive(value[key]):
            invalid(key)
    if "planar" in value:
        from .planar import UNITS
        plane = value["planar"]
        if (not isinstance(plane, dict) or not positive(plane.get("fps"))
                or not isinstance(plane.get("unit"), str) or plane["unit"] not in UNITS):
            invalid("2D settings")
    if not isinstance(value.get("stages"), dict):
        invalid("stages")
    for stage in value["stages"].values():
        if not isinstance(stage, dict):
            invalid("stage")
        elapsed = stage.get("elapsed_s")
        if elapsed is not None and (type(elapsed) not in (int, float) or not 0 <= elapsed <= sys.float_info.max):
            invalid("stage duration")
        if stage.get("error") is not None and not isinstance(stage["error"], str):
            invalid("stage error")


def explain(error) -> str:
    """Translate operating-system and worker failures while keeping their specific detail."""
    detail = str(error).strip() or type(error).__name__
    low = detail.lower()
    number = getattr(error, "errno", None)
    if (isinstance(error, MemoryError) or number == errno.ENOMEM
            or any(s in low for s in ("memoryerror", "unable to allocate", "out of memory", "winerror 1455"))):
        return "Not enough memory. Close other applications, select fewer files or reduce the export resolution. " + detail
    if getattr(error, "winerror", None) == 206 or "winerror 206" in low:
        return "Windows cannot open this long path. Choose a shorter workspace or run name. " + detail
    if number == errno.ENOSPC or any(s in low for s in ("no space left", "winerror 112", "disk full")):
        return "Not enough disk space. Free space or choose another drive, then retry. " + detail
    if isinstance(error, PermissionError) or "permission denied" in low or "winerror 5]" in low:
        return "Access denied. Close any program using the file or choose a folder you can write to. " + detail
    return detail
