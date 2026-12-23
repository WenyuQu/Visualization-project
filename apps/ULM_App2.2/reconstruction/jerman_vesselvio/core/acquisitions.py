"""Decode each acquisition once. Cache only calibrated observations and track boundaries."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from zipfile import BadZipFile, ZipFile

import numpy as np

from ulm_mat_calibration import describe, has_hdf5_header, invalid_observation
from .inputs import NPZ_INFO, batches, iter_tracks, open_source
from .native_tracks import decode
from ulm_parallel import linked_cells, reader_limit, stamp, watch_parent


# Bump when decoding or the stored representation changes. Grid and segmentation
# parameters are intentionally applied after this cache.
SCHEMA = 1


@dataclass
class Acquisition:
    path: Path
    record: dict
    bounds: list | None
    batches: int
    reader: str


def _save_array(archive, name, array):
    with archive.open(name, "w", force_zip64=True) as stream:
        np.save(stream, array, allow_pickle=False)


def _encode(destination, source, name, calibration, identity, native_path):
    """Write one private archive. Return None to restart an unsupported native layout."""
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    counts = dict(tracks=0, rows=0, finite_rows=0, batches=0)
    with ZipFile(destination, "w", allowZip64=True) as archive:
        def write_batch(points, lengths):
            index = counts["batches"]
            good = np.isfinite(points).all(axis=1)
            if good.any():
                xyz = points[good, :3]
                np.minimum(lower, xyz.min(axis=0), out=lower)
                np.maximum(upper, xyz.max(axis=0), out=upper)
            counts["tracks"] += len(lengths)
            counts["rows"] += len(points)
            counts["finite_rows"] += int(good.sum())
            counts["batches"] += 1
            _save_array(archive, f"{index}/points.npy", points)
            _save_array(archive, f"{index}/lengths.npy", lengths)

        if native_path is not None:
            if not decode(native_path, calibration, write_batch):
                return None
        else:
            source.seek(0)
            tracks = iter_tracks(source, name, None, None, calibration=calibration)
            for group in batches(tracks):
                lengths = np.fromiter(map(len, group), dtype=np.int64, count=len(group))
                points = np.concatenate(group)[:, [1, 2, 0, 3]]
                write_batch(np.ascontiguousarray(points, dtype=np.float64), lengths)

        bounds = [lower.tolist(), upper.tolist()] if counts["finite_rows"] else None
        info = dict(identity=identity, bounds=bounds, **counts)
        archive.writestr("metadata.json", json.dumps(info, allow_nan=False))
    return info


def _cached(path, identity):
    """Reject interrupted, stale or damaged archives before considering their bounds."""
    if not path.is_file():
        return None
    try:
        with ZipFile(path) as archive:
            info = json.loads(archive.read("metadata.json"))
            if info["identity"] != identity or len(archive.infolist()) != 2 * info["batches"] + 1:
                return None
            if archive.testzip() is None:
                return info
    except (OSError, BadZipFile, EOFError, KeyError, ValueError, TypeError):
        pass
    return None


def _reuse(path, previous, identity):
    info = _cached(path, identity)
    if info is not None:
        return info
    for folder in previous:
        candidate = folder / path.name
        info = _cached(candidate, identity)
        if info is None:
            continue
        # Each run owns its link. Deleting the older run cannot remove an active
        # run's data. Use an atomic copy on volumes without hard-link support.
        try:
            os.link(candidate, path)
            return info
        except OSError:
            pass
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                shutil.copyfile(candidate, temp)
                if _cached(temp, identity) is not None:
                    _publish(temp, path, identity)
                    return info
            finally:
                temp.unlink(missing_ok=True)
        except OSError:
            # Another run may have been removed since the directory was listed.
            continue
    return None


def _publish(temp, path, identity):
    try:
        os.replace(temp, path)
    except PermissionError:
        # Windows may have the identical result open in a concurrent run.
        if _cached(path, identity) is None:
            raise


def _stamp(stream):
    stat = os.fstat(stream.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _check_source(stream, before, regular, name):
    if _stamp(stream) != before or (regular and not os.path.samestat(os.stat(stream.name), os.fstat(stream.fileno()))):
        raise ValueError(f"Input changed while reading {name}. Please retry.")


def check_desktop_rows(path, info, kind):
    """Report bad values even when a standalone acquisition cache has been reused."""
    if not info["rows"]:
        raise ValueError("No valid microbubble tracks. Choose a nonempty MAT file.")
    if info["rows"] == info["finite_rows"]:
        return
    fields = (("x_upd X", "x_upd Y", "x_upd Z", "frame") if kind == "SL_linked"
              else ("x_mm", "y_mm", "z_mm", "time_ms"))
    first = 0
    with ZipFile(path) as archive:
        for index in range(info["batches"]):
            with archive.open(f"{index}/points.npy") as stream:
                points = np.load(stream, allow_pickle=False)
            with archive.open(f"{index}/lengths.npy") as stream:
                lengths = np.load(stream, allow_pickle=False)
            if not np.isfinite(points).all():
                raise invalid_observation(points, np.r_[0, np.cumsum(lengths)], fields, first)
            first += len(lengths)
    raise ValueError("Inconsistent observation counts. Check the input and use a new cache.")


def prepare_one(source, name, unit_um, frame_ms, cache, previous=(), playback=None):
    try:
        return _prepare_one(source, name, unit_um, frame_ms, cache, previous, playback)
    except (AttributeError, KeyError) as exc:
        raise ValueError(f"{name}: missing or invalid field {exc}. SL_linked reconstruction requires "
                         "x_upd and frame. Use Render only if only centroids are available.") from exc
    except (ValueError, TypeError, IndexError, EOFError, OverflowError) as exc:
        raise ValueError(f"{name}: {exc or type(exc).__name__}. Check the input file and units.") from exc


def _prepare_one(source, name, unit_um, frame_ms, cache, previous, playback):
    started_ns = time.time_ns()
    with open_source(source, name) as stream:
        regular = source.is_dir() or source.suffix.lower() != ".zip"
        token = stamp(stream) if regular else None
        before = _stamp(stream)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        calibration = None
        if Path(name).suffix.lower() == ".mat":
            calibration = describe(stream).resolve(unit_um, frame_ms)
        report = calibration.report() if calibration is not None else NPZ_INFO
        identity = dict(schema=SCHEMA, sha256=digest, calibration=report)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
        path = cache / (key + ".zip")
        info = _reuse(path, previous, identity)
        reader = "cache"
        if info is None:
            # The native reader opens a regular file via HDF5's own driver. ZIP
            # members and other file-like sources can always use the stream reader.
            native_path = None
            if regular and calibration and calibration.kind == "SL_linked" and has_hdf5_header(stream):
                native_path = Path(stream.name)
            with tempfile.NamedTemporaryFile(dir=cache, suffix=".part", delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                if native_path is not None:
                    info = _encode(temp, stream, name, calibration, identity, native_path)
                    reader = "native"
                if info is None:
                    info = _encode(temp, stream, name, calibration, identity, None)
                    reader = "standard"
                _check_source(stream, before, regular, name)
                if playback is not None and calibration is not None:
                    check_desktop_rows(temp, info, calibration.kind)
                _publish(temp, path, identity)
            finally:
                temp.unlink(missing_ok=True)
        else:
            if playback is not None and calibration is not None:
                check_desktop_rows(path, info, calibration.kind)
            _check_source(stream, before, regular, name)
        if regular and stamp(stream) != token:
            raise ValueError(f"Input changed while reading {name}. Please retry.")
    snapshot = None
    if playback is not None and regular and Path(name).suffix.lower() == ".mat":
        # Playback has its own coordinates and error handling. A missing centroid
        # field must not invalidate an otherwise usable vessel reconstruction.
        try:
            viewer = str(Path(__file__).resolve().parents[3]/"rendering/rat_brain_viewer/app")
            if viewer not in sys.path:
                sys.path.insert(0, viewer)
            from playback_blocks import prime
            path_in = source/name if source.is_dir() else source
            prior_blocks = [p.parent/"playback_blocks" for p in previous]
            snapshot = prime(path_in, digest, token, unit_um, frame_ms, playback, prior_blocks, started_ns)
        except Exception as exc:
            print(f"Playback deferred for {name}: {exc}", flush=True)
    record = dict(file=name, source_stamp=token, sha256=digest, calibration=report,
                  tracks=info["tracks"], rows=info["rows"], finite_rows=info["finite_rows"])
    if snapshot:
        record["playback_snapshot"] = snapshot
    return Acquisition(path, record, info["bounds"], info["batches"], reader)


def observations(acquisition):
    """Restore whole-track batches in source order, including gaps and empty cells."""
    with ZipFile(acquisition.path) as archive:
        for index in range(acquisition.batches):
            with archive.open(f"{index}/points.npy") as stream:
                points = np.load(stream, allow_pickle=False)
            with archive.open(f"{index}/lengths.npy") as stream:
                lengths = np.load(stream, allow_pickle=False)
            ids = np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)
            yield np.ascontiguousarray(points[:, :3]), points[:, 3], ids


def default_readers(source, names):
    if len(names) < 2:
        return 1
    if source.is_dir():
        sizes = [(source / name).stat().st_size for name in names]
        return reader_limit(sizes, streaming=all(linked_cells(source/name) for name in names))
    with ZipFile(source) as archive:
        return reader_limit([archive.getinfo(name).file_size for name in names])


def prepare(source, names, unit_um, frame_ms, cache, previous, workers, playback=None):
    cache.mkdir(parents=True, exist_ok=True)
    workers = min(workers, len(names))
    print(json.dumps(dict(event="decoding", completed=0, total=len(names), workers=workers)), flush=True)
    results = {}

    def completed(item):
        name = item.record["file"]
        results[name] = item
        print(json.dumps(dict(event="decoding", completed=len(results), total=len(names),
                              reader=item.reader, file=name, workers=workers)), flush=True)

    settings = (unit_um, frame_ms, cache, previous, playback)
    if workers == 1:
        for name in names:
            completed(prepare_one(source, name, *settings))
    else:
        # Separate processes let each reader use its own HDF5 library lock.
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                 initializer=watch_parent) as pool:
            try:
                futures = [pool.submit(prepare_one, source, name, *settings) for name in names]
                for future in as_completed(futures):
                    completed(future.result())
            except BaseException:
                pool.terminate_workers()
                raise
    # Completion order depends on I/O. Stable file numbering matters for the report.
    return [results[name] for name in names]
