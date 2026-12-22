"""Exclusive JSON output and streaming provenance hashes; no GUI imports."""
from __future__ import annotations
import hashlib
import json
from dataclasses import fields
from pathlib import Path
from typing import Any
import numpy as np

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False,
                  default=lambda x: x.item() if isinstance(x, np.generic) else str(x))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def array_hash(value: np.ndarray) -> str:
    data = np.ascontiguousarray(value)
    digest = hashlib.sha256(str((data.shape, data.dtype.str)).encode())
    digest.update(data.tobytes())
    return digest.hexdigest()


def frame_hash(frame) -> dict:
    return {f.name: array_hash(getattr(frame, f.name)) for f in fields(frame)}


def contained_path(root: Path, value: str | Path) -> Path:
    """Resolve a configured path under an explicit workspace, including symlinks."""
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError(f"Path must be inside the configured workspace: {value}")
    return path


def verify_payload(directory: Path, manifest: dict) -> None:
    """Reject traversal, missing data and changed bytes before reading arrays."""
    for relative, expected in manifest["payload_sha256"].items():
        path = contained_path(directory, relative)
        if sha256(path) != expected:
            raise ValueError(f"Payload checksum mismatch: {relative}")


def commit_manifest(directory: Path, *, schema: str, names: list[str], **metadata: Any) -> dict:
    """Publish manifest last; incomplete directories can never be valid caches."""
    result = {"schema": schema, "payload_sha256": {name: sha256(directory/name) for name in names}, **metadata}
    write_json(directory / "manifest.json", result)
    return result
