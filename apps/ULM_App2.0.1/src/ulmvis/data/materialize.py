"""Extract only a selected, size-bounded ZIP member into an identified cache."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
import zlib

from ulmvis import DATA_CONTRACT_VERSION
from ulmvis.data.discovery import DataSource, safe_member_path


def _crc32(path: Path) -> int:
    value = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value = zlib.crc32(chunk, value)
    return value


def materialize_source(source: DataSource, cache_dir: Path, *, max_bytes: int) -> Path:
    """Return a local MAT path; bounded extraction never modifies source files.

    Cache identity includes source path, ZIP stat, member CRC/size, and contract.
    Existing cache bytes are checked against the ZIP CRC; a sidecar explains
    that this is an exact raw copy, not a parameter-dependent normalized cache.
    Raise ValueError before extraction if member paths or sizes are unsafe.
    """
    if source.size_bytes > max_bytes:
        raise ValueError(f"{source.source_file}: {source.size_bytes} bytes exceeds max_mat_file_mb; "
                         "track limits cannot prevent whole-variable MAT loading")
    if source.member is None:
        return source.path
    member_path = safe_member_path(source.member)
    fingerprint = {
        "source_file": source.source_file, "archive_size": source.path.stat().st_size,
        "archive_mtime_ns": source.path.stat().st_mtime_ns,
        "member_size": source.size_bytes, "member_crc32": source.crc32,
        "data_contract_version": DATA_CONTRACT_VERSION, "processing": "exact_raw_copy",
    }
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:20]
    directory = cache_dir / key
    if not directory.resolve().is_relative_to(cache_dir.resolve()):
        raise ValueError("Cache subdirectory resolves outside configured cache")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / member_path.name
    manifest = directory / "manifest.json"
    if destination.exists():
        if destination.stat().st_size != source.size_bytes or _crc32(destination) != source.crc32:
            raise ValueError(f"Cached MAT failed CRC/size check: {destination}; inspect cache manually")
        if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8")) != fingerprint:
            raise ValueError(f"Cached MAT manifest is missing or mismatched: {manifest}")
        return destination
    temporary: Path | None = None
    try:
        with zipfile.ZipFile(source.path) as archive:
            info = archive.getinfo(source.member)
            if info.file_size != source.size_bytes or info.CRC != source.crc32:
                raise ValueError("ZIP changed after inventory; repeat discovery")
            with archive.open(info) as reader, tempfile.NamedTemporaryFile(
                dir=directory, suffix=".partial", delete=False
            ) as writer:
                temporary = Path(writer.name)
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
        if temporary.stat().st_size != source.size_bytes or _crc32(temporary) != source.crc32:
            raise ValueError("Extracted MAT failed CRC/size check")
        temporary.replace(destination)
        manifest.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return destination

