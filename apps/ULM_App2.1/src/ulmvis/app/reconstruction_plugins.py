"""Discovery and source pinning for trusted, locally installed 3D reconstruction methods."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

API_VERSION = 1
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,39}")


def directory() -> Path:
    # The workspace and MAT selection must never determine the Python search path.
    return Path(__file__).resolve().parents[3] / "reconstruction" / "plugins"


def installed() -> dict[str, Path]:
    """List file names only. Running the launcher must never import plug-in code."""
    base = directory()
    if not base.is_dir() or base.is_symlink() or base.is_junction():
        return {}
    return {p.stem: p for p in sorted(base.glob("*.py"), key=lambda f: f.name.casefold())
            if _ID.fullmatch(p.stem) and p.stem.lower() != "jerman"
            and not p.is_symlink() and p.is_file()}


def _source(name: str) -> tuple[Path, bytes]:
    path = installed().get(name)
    if path is None:
        raise ValueError(f"Reconstruction plug-in {name!r} is missing. Restore it in {directory()} "
                         "or start a new run with another method.")
    return path, path.read_bytes()


def identify(name: str) -> dict:
    _, source = _source(name)
    return {"id": name, "api": API_VERSION, "sha256": hashlib.sha256(source).hexdigest()}


def validate(spec: dict) -> None:
    """Check stored identifiers without requiring the plug-in to reopen completed runs."""
    if not (isinstance(spec, dict) and isinstance(spec.get("id"), str)
            and _ID.fullmatch(spec["id"]) and spec["id"].lower() != "jerman"
            and spec.get("api") == API_VERSION and isinstance(spec.get("sha256"), str)
            and re.fullmatch("[0-9a-f]{64}", spec["sha256"])):
        raise ValueError("Invalid reconstruction plug-in identifier, API version or source hash.")


def verified_source(spec: dict) -> tuple[Path, bytes]:
    validate(spec)
    path, source = _source(spec["id"])
    if hashlib.sha256(source).hexdigest() != spec["sha256"]:
        raise ValueError(f"{path.name} has changed. Restore the original version to continue "
                         "or start a new run for the updated method.")
    return path, source
