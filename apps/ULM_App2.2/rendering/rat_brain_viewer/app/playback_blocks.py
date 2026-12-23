"""One reusable playback block per acquisition, independent of the selection grid."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np

from mat_input import describe, extract
from ulm_parallel import file_stamp

# Bump when the decoder, gaps or per-track speed definition changes.
BLOCK_VERSION = 1


@lru_cache(maxsize=1)
def known_files():
    path = Path(__file__).with_name("dataset_spec.json")
    return {row["sha256"]: row for row in json.loads(path.read_text("utf-8-sig"))["files"]}


def decode_block(path, entry, token, original, space, interval, timestamp_interval, stage):
    """Write large arrays locally. Only small summaries cross process boundaries."""
    try:
        if file_stamp(path) != token:
            raise ValueError('The file changed after verification. Select it again.')
        fmt = describe(path, original).resolve(space, interval, timestamp_interval=timestamp_interval)
        xyz, off, frames, speeds, nframes, dt, t0, nraw, clock, spacing, observed = extract(
            path, fmt, original, verified_sha256=entry['sha256'])
        if not np.isfinite(xyz).all() or not np.isfinite(observed).all():
            raise ValueError('Coordinates exceed the playback precision.')
        if file_stamp(path) != token:
            raise ValueError('The file changed during import. Select it again.')
        displacement = xyz[off[1:]-1].astype(float) - xyz[off[:-1]]
        length = np.linalg.norm(displacement, axis=1)
        unit = displacement / np.maximum(length, 1.e-30)[:, None]
        motion = (unit.T * length) @ unit
        np.savez(stage/'block.npz', xyz=xyz, off=off, frame=frames, speeds=speeds)
        np.save(stage/'observed.npy', observed)
        record = dict(entry, **fmt.report(), clock=clock, source_samples=nraw, render_samples=len(frames),
                      tracks=len(off)-1, frames=nframes)
        record.update(frame_ms=dt, start_ms=t0, time_source=fmt.time_source)
        return dict(record=record, lower=observed.min(0).tolist(), upper=observed.max(0).tolist(),
                    spacing=None if spacing is None else np.asarray(spacing).tolist(),
                    longest=int(np.diff(off).max()), motion=motion.tolist())
    except MemoryError as exc:
        raise MemoryError(f"{path.name}: not enough memory. Select fewer or smaller acquisitions.") from exc
    except (KeyError, AttributeError) as exc:
        raise ValueError(f"{path.name}: missing or invalid field {exc}. "
                         "SL_linked needs centroid_x, centroid_y, centroid_z and frame. "
                         "Physical tracks need [z_mm, x_mm, y_mm, time_ms].") from exc
    except Exception as exc:
        raise ValueError(f"{path.name}: {exc or type(exc).__name__}. Check the MAT data and calibration.") from exc


def _valid(path, key):
    try:
        with ZipFile(path) as archive:
            if sorted(archive.namelist()) != ["block.npz", "observed.npy", "summary.json"]:
                return False
            summary = json.loads(archive.read("summary.json"))
            return summary["key"] == key and archive.testzip() is None
    except (OSError, BadZipFile, EOFError, KeyError, TypeError, ValueError):
        return False


def block_key(entry, original, space, interval, timestamp_interval):
    identity = [BLOCK_VERSION, entry["sha256"], space, interval, timestamp_interval, original is not None]
    return hashlib.sha256(json.dumps(identity, allow_nan=False).encode()).hexdigest()


def prepare_block(path, entry, token, original, space, interval, timestamp_interval, cache, previous):
    """Publish only complete archives. A selection change does not invalidate individual inputs."""
    key = block_key(entry, original, space, interval, timestamp_interval)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache/(key+".zip")
    if _valid(target, key):
        return target, "local"
    with TemporaryDirectory(dir=cache, prefix="block_", ignore_cleanup_errors=True) as temp:
        stage = Path(temp)
        pending = stage/"result.zip"
        for folder in previous:
            candidate = folder/target.name
            try:
                if not candidate.is_file():
                    continue
                shutil.copyfile(candidate, pending)
            except OSError:
                continue
            if _valid(pending, key):
                os.replace(pending, target)
                return target, "previous"
        summary = decode_block(path, entry, token, original, space, interval, timestamp_interval, stage)
        summary["key"] = key
        # Store uncompressed arrays. The outer ZIP supplies per-member integrity checks.
        with ZipFile(pending, "w", allowZip64=True) as archive:
            for name in ("block.npz", "observed.npy"):
                archive.write(stage/name, name)
            archive.writestr("summary.json", json.dumps(summary, allow_nan=False))
        os.replace(pending, target)
        return target, "decoded"


def unpack_block(path, entry, stage, index):
    with ZipFile(path) as archive:
        summary = json.loads(archive.read("summary.json"))
        if summary["key"] != path.stem or summary["record"]["sha256"] != entry["sha256"]:
            raise ValueError("Playback block does not match this acquisition.")
        for source, dest in (("block.npz", f"block_{index}.npz"), ("observed.npy", f"observed_{index}.npy")):
            with archive.open(source) as reader, (stage/dest).open("wb") as writer:
                shutil.copyfileobj(reader, writer, 1024**2)
    # Renaming identical content must never retain the previous selection's file label.
    summary["record"].update(entry)
    return (summary["record"], np.asarray(summary["lower"], dtype=np.float32),
            np.asarray(summary["upper"], dtype=np.float32), summary["spacing"],
            summary["longest"], np.asarray(summary["motion"]))


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(path, prior, known, space, interval, timestamp_interval, cache):
    """Only consume the exact arrays captured with these vessel observations.

    A failed handoff always goes back through checked_source before any MAT
    decoder runs. In particular, a timestamp can never authorize raw offsets.
    """
    if not prior or not prior.get("playback_snapshot"):
        return None
    token = file_stamp(path)
    if not token[-1] or prior.get("source_stamp") != token:
        return None
    entry = dict(name=path.name, sha256=prior["sha256"], bytes=token[2], mtime_ns=token[3])
    key = block_key(entry, known.get(entry["sha256"]), space, interval, timestamp_interval)
    block = cache/(key+".zip")
    try:
        if _digest(block) == prior["playback_snapshot"]:
            return entry, token, True, block, "snapshot"
    except OSError:
        pass
    return None


def prime(path, sha, token, space, interval, cache, previous, started_ns):
    """Prepare centroids while the OS still has this acquisition's pages in memory."""
    entry = dict(name=path.name, sha256=sha, bytes=token[2], mtime_ns=token[3])
    block, _ = prepare_block(path, entry, token, known_files().get(sha), space, interval,
                             None, cache, previous)
    # NTFS change times can share a clock tick. Recheck recently written files
    # (and platforms without the NTFS clock) by content in the playback stage.
    if token[-1]:
        change_ns = (token[-1][1] - 116444736000000000) * 100
        if started_ns - change_ns > 2_000_000_000:
            return _digest(block)
    return None
