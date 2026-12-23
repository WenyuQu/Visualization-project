"""Share one hardware device inside a viewer, without retaining inactive Lite surfaces."""
import ctypes as C
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import get_ident
import weakref


@lru_cache(maxsize=1)
def style_library():
    """Use the original per-style DLLs on installs without the optional bank."""
    try:
        dll = C.CDLL(str(Path(__file__).with_name("styles_d3d11.dll")))
        p, counter = C.c_void_p, C.POINTER(C.c_uint64)
        dll.styles_create.argtypes = []
        dll.styles_create.restype = p
        dll.styles_destroy.argtypes = [p]
        dll.styles_destroy.restype = None
        dll.styles_bind.argtypes = [p]
        dll.styles_bind.restype = p
        dll.styles_usage.argtypes = [p, counter, counter]
        dll.styles_usage.restype = C.c_int
        dll.styles_trim.argtypes = [p]
        dll.styles_trim.restype = None
        dll.styles_stats.argtypes = [p, C.POINTER(C.c_uint)]
        dll.styles_stats.restype = None
        return dll
    except (OSError, AttributeError):
        return None


def load_device(original):
    return style_library() or C.CDLL(str(original))


def under_pressure(usage, look, width, height):
    """Leave room for display, driver and history buffers when switching in Standard."""
    if not usage:
        return False
    used, budget = usage
    # A conservative allowance per output pixel for the destination's working set.
    per_pixel = {"clear": 160, "clean": 160, "studio": 96, "macro": 80, "spectral": 12}
    reserve = max(256 << 20, budget * 0.15)
    return budget - used < width * height * per_pixel.get(look, 160) + reserve + (128 << 20)


class StyleSession:
    """Own the device independently of texture lifetimes. Never share it across threads."""
    def __init__(self):
        self.owner = get_ident()
        self.library = dll = style_library()
        self.handle = dll.styles_create() if dll else None
        self._destroy = weakref.finalize(self, dll.styles_destroy, self.handle) if self.handle else None

    @contextmanager
    def bind(self):
        if not self.handle or get_ident() != self.owner:
            yield
            return
        previous = self.library.styles_bind(self.handle)
        try:
            yield
        finally:
            self.library.styles_bind(previous)

    def usage(self):
        used, budget = C.c_uint64(), C.c_uint64()
        if self.handle and self.library.styles_usage(self.handle, C.byref(used), C.byref(budget)):
            return used.value, budget.value
        return None

    def trim(self):
        if self.handle:
            self.library.styles_trim(self.handle)

    def stats(self):
        counters = (C.c_uint * 3)()
        if self.handle:
            self.library.styles_stats(self.handle, counters)
        return tuple(counters)

    def close(self):
        if self._destroy:
            self._destroy()
        self.handle = None
