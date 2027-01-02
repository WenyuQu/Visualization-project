"""Remove the disposable files belonging to one launcher run."""
from __future__ import annotations

from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import stat
from uuid import uuid4

from PySide6.QtCore import QLockFile, QThread

from . import pipeline


def _lock(path):
    lock = QLockFile(str(path))
    lock.setStaleLockTime(0)  # A reconstruction or viewer can stay open for hours.
    if not lock.tryLock(0):
        if lock.error() == QLockFile.LockError.LockFailedError:
            raise OSError("This run is in use. Close its viewer or wait for processing to finish.")
        raise OSError(f"Cannot lock this run. Check write access to {path.parent}.")
    return lock


@contextmanager
def _gate(run):
    # Outside the run so the folder can be removed while the gate is still held.
    gate = _lock(run.parent / f".{run.name}.ulmvis.lock")
    try:
        yield
    finally:
        gate.unlock()


def use_run(run):
    """Register one processing job or viewer. Several viewers may share a run."""
    with _gate(run):
        if not (run / "run.json").is_file():
            raise FileNotFoundError(f"The run no longer exists: {run.name}")
        return _lock(run / f".ulmvis-use-{uuid4().hex}.lock")


def _is_link(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _prune(path):
    try:
        path.rmdir()
    except OSError as error:
        if error.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
            raise


def _clear_tree(folder, protected, *, empty_only=False):
    if not folder.exists() or _is_link(folder):
        return
    for entry in folder.iterdir():
        if entry in protected or _is_link(entry):
            continue
        if entry.is_dir():
            _clear_tree(entry, protected, empty_only=empty_only)
        elif not empty_only and entry.suffix.lower() not in (".mat", ".png", ".mp4"):
            entry.unlink()
    _prune(folder)


def _unlink_prepared_track(path):
    try:
        path.unlink()
        return
    except PermissionError:
        if os.name != "nt" or not (path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY):
            raise

    # A Windows hard link shares the source file's read-only attribute. Unlink
    # this directory entry by handle so the original's permissions stay intact.
    import ctypes
    import _winapi

    delete_access, share_all, open_reparse_point = 0x10000, 0x7, 0x200000
    handle = _winapi.CreateFile(str(path), delete_access, share_all, 0, _winapi.OPEN_EXISTING, open_reparse_point, 0)
    try:
        disposition_info_ex = 21
        flags = ctypes.c_uint32(0x01 | 0x02 | 0x10)  # DELETE | POSIX_SEMANTICS | IGNORE_READONLY_ATTRIBUTE
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel.SetFileInformationByHandle(ctypes.c_void_p(handle), disposition_info_ex,
                                                 ctypes.byref(flags), ctypes.sizeof(flags)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        _winapi.CloseHandle(handle)


def _in_run_inputs(workspace, run, selection):
    """Preserve track paths another saved run or the launcher's file list uses."""
    paths = set(selection)
    for marker in (workspace / "runs").glob("*/run.json"):
        if marker.parent == run or _is_link(marker.parent):
            continue
        try:
            other = pipeline.read_run(marker.parent)
        except (OSError, ValueError):
            continue
        paths.update(Path(t["source"]) for t in other.get("tracks", ()) if t.get("source"))
    return {path for path in paths if path.is_relative_to(run)}


def delete_run(workspace: Path, run: Path, selection=(), *, expected_created=None) -> bool:
    """Delete run-owned cache and history. True means saved files remain at their original paths."""
    workspace = Path(workspace).resolve(strict=True)
    runs = workspace / "runs"
    run = Path(run)
    if run.parent != runs or run.resolve(strict=True) != run or _is_link(runs) or _is_link(run):
        raise ValueError("Select a run folder directly inside this workspace's runs folder.")
    with _gate(run):
        marker = run / "run.json"
        if _is_link(marker):
            raise ValueError("The selected run manifest is a link.")
        info = pipeline.read_run(run)
        if expected_created is not None and info["created"] != expected_created:
            raise ValueError("This run was replaced. Select it again before deleting.")
        # Holding the gate prevents a new viewer from registering between this check and deletion.
        for path in run.glob(".ulmvis-use-*.lock"):
            if _is_link(path):
                raise ValueError("This run has a linked activity lock.")
            # QLockFile recognises dead processes and removes their stale leases.
            _lock(path).unlock()

        protected = _in_run_inputs(workspace, run, selection)
        records = {t["name"].casefold(): t for t in info["tracks"]}
        protected.update(Path(t["source"]) for t in records.values())
        config = run / pipeline.CONFIG_NAME
        exports = run / "outputs/ulmvis/exports"
        if config.exists():
            if _is_link(config):
                raise ValueError("The selected run configuration is a link.")
            relative = json.loads(config.read_text(encoding="utf-8")).get("paths", {}).get("exports")
            if relative:
                exports = (run / relative).resolve()
                if not exports.is_relative_to(run) or exports == run:
                    raise ValueError("This run has an invalid export folder.")
        protected.add(exports)

        def disposable(path):
            # The selected run and every ancestor of an individual cleanup target
            # must still be real directories inside the verified run.
            return (path not in protected and not path.is_relative_to(exports)
                    and path.resolve().is_relative_to(run) and path.resolve() == path
                    and not any(p.exists() and _is_link(p) for p in path.parents if p.is_relative_to(run)))

        tracks = run / "tracks"
        if tracks.is_dir() and disposable(tracks) and not _is_link(tracks):
            # Invalidate before removing data. If a locked file interrupts cleanup
            # the run stays listed, and it cannot appear complete on refresh.
            (tracks / ".complete").unlink(missing_ok=True)
            for entry in tracks.iterdir():
                if _is_link(entry) or entry in protected or not entry.is_file():
                    continue
                record = records.get(entry.with_suffix(".mat").name.casefold())
                if record is None:
                    continue
                if entry.suffix.casefold() in (".mat", ".partial"):
                    source = Path(record["source"])
                    # A moved or incomplete source can leave the prepared copy as the only usable track.
                    if source.is_file() and source.resolve() != entry and source.stat().st_size == record["bytes"]:
                        _unlink_prepared_track(entry)
            _prune(tracks)

        measured = run / pipeline.MEASURED
        report = measured / "bubbles.json"
        if measured.is_dir() and disposable(report):
            report.unlink(missing_ok=True)
        for folder in (measured, run / "cache", run / "failed"):
            if disposable(folder):
                _clear_tree(folder, protected)
        # Preserve the final segmentation, surfaces, graphs and their provenance.
        jerman = run / pipeline.JERMAN
        if jerman.is_dir() and disposable(jerman) and not _is_link(jerman):
            for name in ("track_votes.npy", "file_support.npy", "vesselness.npy"):
                path = jerman / name
                if disposable(path) and not path.is_symlink():
                    path.unlink(missing_ok=True)
            _prune(jerman)

        if exports.exists() and exports.resolve() == exports and not _is_link(exports):
            _clear_tree(exports, set(), empty_only=True)
        for directory in (run / "outputs/ulmvis", run / "outputs"):
            if disposable(directory) and directory.is_dir() and not _is_link(directory):
                _prune(directory)
        # Commit the history change last so an interrupted cleanup is retryable.
        (run / "run.json.tmp").unlink(missing_ok=True)
        config.unlink(missing_ok=True)
        marker.unlink()
        try:
            _prune(run)
        except PermissionError:
            pass  # The history and caches are gone even if an empty folder is open.
        return run.exists()


class DeleteRunJob(QThread):
    def __init__(self, workspace, target, selection, created, parent):
        super().__init__(parent)
        self.workspace, self.target, self.selection = workspace, target, selection
        self.created = created
        self.kept_files = False
        self.error = ""

    def run(self):
        try:
            self.kept_files = delete_run(self.workspace, self.target, self.selection, expected_created=self.created)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.error = str(error)
