"""An optional display path shared by the Windows materials."""
import ctypes as C

import cv2
import numpy as np


class DisplayDevice:
    def bind_display(self, prefix):
        self.serial = 0
        self.can_present = hasattr(self.dll, prefix + "_present")
        if not self.can_present:
            return
        p, u = C.c_void_p, C.c_uint32
        self._read = getattr(self.dll, prefix + "_read")
        self._present = getattr(self.dll, prefix + "_present")
        self._release = getattr(self.dll, prefix + "_release")
        self._read.argtypes = [p, p, p, u]
        self._present.argtypes = [p, u, p, u]
        self._release.argtypes = [p]
        self._release.restype = None

    def call(self, fn, *args):
        if not fn(self.handle, *args, self.error, len(self.error)):
            raise RuntimeError(self.error.value.decode("utf-8", "replace"))

    def release_display(self):
        if self.can_present and self.close.alive:
            self._release(self.handle)


class DisplayFrame:
    """A short-lived GPU image. Snapshot it before the next draw for a pending click."""
    def __init__(self, device, w, h):
        self.device = device
        self.serial = device.serial
        self.shape = (h, w, 3)

    def _check(self):
        if self.serial != self.device.serial or not self.device.close.alive:
            raise RuntimeError("The display has advanced past this frame")

    def present(self, texture):
        self._check()
        self.device.call(self.device._present, texture)

    def pixels(self):
        self._check()
        image = np.empty((*self.shape[:2], 4), np.uint8)
        self.device.call(self.device._read, image.ctypes.data)
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)


