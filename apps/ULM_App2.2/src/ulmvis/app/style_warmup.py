"""Prepare immutable lighting and projection data off the display thread."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import ctypes
import logging
import sys

log = logging.getLogger(__name__)


def _can_prepare_volume():
    """Avoid a speculative lighting volume on a machine with little available RAM."""
    if sys.platform != "win32":
        return True
    # MEMORYSTATUSEX has two DWORDs followed by seven 64-bit counters.
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                    ("remaining", ctypes.c_uint64 * 5)]
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    return bool(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
                and status.available >= 1024**3)


def _start_worker():
    # Numba's thread mask is local to the calling thread. Do not change the
    # viewer's thread count or create any D3D/VTK objects in the worker.
    from numba import set_num_threads
    set_num_threads(1)


def _field(data):
    from cinematic import normals
    return normals(data)


def _fit(data, mode, aspect):
    from spectral_flow import fit_height
    cam = data.home(mode, aspect)
    height = fit_height(data.rows["p"], cam.center, cam.axes, aspect, False)
    return max(cam.height, height + .003 * cam.height)


def _kernels(data, support, field_job, stopped):
    """Prime the measured-row signatures with a bounded sample, never an extra frame cache."""
    from renderer import NO_SPEEDS
    from spectral_flow import sparse_floor, pack, count_heads, view_constants
    from layer_gpu import pack_observations, project_grains
    import cinematic
    import numpy as np

    if stopped.is_set() or support is None:
        return
    cam = data.home("side")
    rows = data.rows[:256]
    sparse = sparse_floor(data)
    pack_observations(rows, data.rows, support, NO_SPEEDS)
    bounds, ranges = data.frustum(cam, 160, 90)
    # Empty tile ranges compile the exact on-screen signature without projecting
    # the entire recording or constructing a second rendering device.
    project_grains(data.rows, data.tiles, ranges[:0], 1, cam.axes, cam.center, bounds,
                   160, 90, 80, 45, 0., data.single_acquisition, NO_SPEEDS, data.rows,
                   data.tiles[0], True, False, support)
    if stopped.is_set():
        return
    speeds = NO_SPEEDS
    if "speeds" in data.meta:
        speeds = np.load(data.folder/data.meta["speeds"]["file"], mmap_mode="r")
    pack(rows, support, speeds, sparse)
    count_heads(rows, view_constants(data, cam, 160, 90))
    if stopped.is_set() or field_job is None:
        return
    field = field_job.result()
    cinematic.pack(rows, support, NO_SPEEDS, cinematic.NO_LABELS, *field, sparse)
    params = cinematic.view(cam, 160, 90, False, sparse, data.single_acquisition, data)
    cinematic.count_heads(rows, cam.axes, cam.center, float(cam.height)*16/9,
                          float(cam.height), 0., params)


class StyleWarmup:
    """Short-lived jobs bound to one immutable recording. Only the GUI consumes results."""
    def __init__(self, renderer, mode, aspect):
        self.stopped = Event()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="StylePrep",
                                       initializer=_start_worker)
        data = renderer.full_dataset
        self.key = (mode, aspect, False)
        self.jobs = {}
        if renderer.macro_field is None and renderer.macro is None and _can_prepare_volume():
            self.jobs["field"] = self.pool.submit(_field, data)
        if mode != "detail":
            self.jobs["height"] = self.pool.submit(_fit, data, mode, aspect)
        self.jobs["kernels"] = self.pool.submit(_kernels, data, renderer.support,
                                                self.jobs.get("field"), self.stopped)

    def collect(self, renderer, heights):
        for name, task in list(self.jobs.items()):
            if not task.done():
                continue
            del self.jobs[name]
            try:
                value = task.result()
            except Exception:
                # The ordinary lazy render path will report any persistent error.
                log.debug("Optional style preparation failed for %s", name, exc_info=True)
                continue
            if name == "field" and renderer.macro_field is None:
                renderer.macro_field = value
            elif name == "height":
                heights.setdefault(self.key, value)
        return not self.jobs

    def close(self):
        self.stopped.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.jobs.clear()
