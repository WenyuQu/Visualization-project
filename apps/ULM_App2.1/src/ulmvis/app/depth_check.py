"""Stop flat recordings before a 3D surface is built from them.

The readers already know each file's coordinate range, so this needs no extra pass.
Standard library only: the reconstruction process imports it without Qt.
"""
from __future__ import annotations

import re

PREFIX = "2D tracks, not 3D: "
SEPARATOR = " | "  # not allowed in Windows file names
SAME_MM = 1e-6
_THREE_COLUMNS = re.compile(r"N-by-4 trajectory.*\(\d+, 3\)")


def is_flat(bounds) -> bool:
    """True when exactly one coordinate never changes. Thin 3D data still passes."""
    if bounds is None:
        return False
    return sum(high-low <= SAME_MM for low, high in zip(*bounds)) == 1


def require_depth(acquisitions):
    """Return the prepared files unchanged, or name every flat one."""
    flat = [item.record["file"] for item in acquisitions if is_flat(item.bounds)]
    if flat:
        raise ValueError(PREFIX+SEPARATOR.join(flat))
    return acquisitions


def flat_names(line: str) -> list[str]:
    """Read the file names back from the last line of the worker's log."""
    _, found, names = line.partition(PREFIX)
    return names.strip().split(SEPARATOR) if found else []


def three_columns(line: str) -> bool:
    return _THREE_COLUMNS.search(line) is not None
