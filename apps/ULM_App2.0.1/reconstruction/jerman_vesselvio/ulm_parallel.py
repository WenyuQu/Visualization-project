"""Resource limits and input verification shared by the two importers."""
import ctypes
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import threading


def available_bytes():
    if os.name == "nt":
        # MEMORYSTATUSEX includes two DWORDs and seven 64-bit counters.
        status = (ctypes.c_uint64 * 8)()
        status[0] = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status[2]
    else:
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            pass
    return 4 * 1024**3


def reader_limit(sizes, *, streaming=False):
    # Keep the UI responsive. Classic MAT loaders can materialise object arrays
    # several times larger than the source. Native HDF5 readers work in batches.
    if len(sizes) < 2 or sum(sizes) < 32 * 1024**2:
        return 1
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    gib = 1024**3
    budget = max(0, available_bytes() - 3 * gib)
    cost = max(3 * gib // 2, max(sizes) if streaming else 3 * max(sizes))
    return max(1, min(8, len(sizes), cpus - 1, budget // cost))


def watch_parent():
    """Stop readers if the launcher cancels their parent during a native call."""
    parent = mp.parent_process()

    def stop_on_exit():
        parent.join()
        os._exit(1)

    threading.Thread(target=stop_on_exit, daemon=True).start()


def stamp(stream):
    """File identity for the current import. Only local NTFS has the extra change clock here."""
    st = os.fstat(stream.fileno())
    token = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, None]
    if os.name != "nt" or not st.st_ino:
        return token
    import msvcrt
    api = ctypes.windll.kernel32
    handle = ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
    fs = ctypes.create_unicode_buffer(32)
    # Query the volume of the open handle, including paths that cross a junction.
    if (api.GetDriveTypeW(Path(stream.name).anchor) == 3
            and api.GetVolumeInformationByHandleW(handle, None, 0, None, None, None, fs, len(fs))
            and fs.value == "NTFS"):
        basic = (ctypes.c_int64 * 5)()
        if api.GetFileInformationByHandleEx(handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)) and basic[3]:
            token[-1] = [basic[0], basic[3]]
    return token


def file_stamp(path):
    with open(path, "rb") as stream:
        return stamp(stream)


def checked_source(path, prior=None):
    """Every new decode starts with the content digest of the actual input."""
    with open(path, "rb") as stream:
        before = stamp(stream)
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if stamp(stream) != before or file_stamp(path) != before:
            raise ValueError(f"{path.name} changed during verification. Please retry.")
    if prior and prior.get("sha256") and prior["sha256"] != sha:
        raise ValueError(f"{path.name} differs from the vessel input. Start a new run.")
    return dict(name=path.name, sha256=sha, bytes=before[2], mtime_ns=before[3]), before


def linked_cells(path):
    """Use the larger reader pool only for HDF5 cell layouts handled in batches."""
    import h5py
    try:
        with h5py.File(path, "r") as mat:
            cells = mat.get("SL_linked")
            return isinstance(cells, h5py.Dataset) and h5py.check_dtype(ref=cells.dtype) is not None
    except (OSError, ValueError):
        return False
