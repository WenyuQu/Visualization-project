"""Enumerate MAT files/ZIP members without loading trajectories."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import zipfile


@dataclass(frozen=True)
class DataSource:
    path: Path
    source_file: str
    block_id: str
    size_bytes: int
    compressed_bytes: int
    member: str | None = None
    crc32: int | None = None


def safe_member_path(member: str) -> PurePosixPath:
    """Validate a ZIP member; reject absolute, traversal, drive, and ADS paths."""
    path = PurePosixPath(member.replace("\\", "/"))
    if (path.is_absolute() or not path.parts or
        any(part in (".", "..") or ":" in part for part in path.parts)):
        raise ValueError(f"Unsafe ZIP member: {member}")
    return path


def discover_files(paths: tuple[Path, ...], root: Path) -> list[DataSource]:
    """Return deterministic inventory of configured MATs, folders, or ZIPs.

    Inventory contains member sizes, not array data. Source identities use
    root-relative POSIX paths where possible; block IDs do not imply a clock.
    Raise FileNotFoundError for missing inputs, ValueError for unsafe members.
    """
    found: dict[str, DataSource] = {}
    for configured in paths:
        if not configured.exists():
            raise FileNotFoundError(f"Configured data source does not exist: {configured}")
        candidates = sorted(configured.rglob("*")) if configured.is_dir() else [configured]
        for path in candidates:
            if not path.is_file() or path.suffix.lower() not in (".mat", ".zip"):
                continue
            label = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
            if path.suffix.lower() == ".mat":
                size = path.stat().st_size
                found[label] = DataSource(path, label, label, size, size)
            else:
                with zipfile.ZipFile(path) as archive:
                    seen: set[str] = set()
                    for info in archive.infolist():
                        if info.is_dir() or not info.filename.lower().endswith(".mat"):
                            continue
                        safe_member_path(info.filename)
                        if info.filename in seen:
                            raise ValueError(f"Duplicate ZIP member: {info.filename}")
                        seen.add(info.filename)
                        identity = f"{label}!{info.filename}"
                        found[identity] = DataSource(path, identity, identity, info.file_size,
                                                     info.compress_size, info.filename, info.CRC)
    return sorted(found.values(), key=lambda source: source.source_file)

