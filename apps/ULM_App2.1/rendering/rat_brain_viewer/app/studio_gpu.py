"""Full side lighting with camera-independent, GPU-resident measured history."""
import ctypes as C
import math
import weakref

import numpy as np

from bead_gpu import pack_trail
from beads import BeadRenderer
from gpu_display import DisplayDevice, DisplayFrame
from lighting import Params, closeup_strength, light_vector, screen_bins, separate_zoomed_heads, studio_trail
from renderer import EXPOSURE, HERE, smooth
from speed_colour import shader_source


class StudioDevice(DisplayDevice):
    def __init__(self, capacity, warp):
        self.dll = dll = C.CDLL(str(HERE / "studio_d3d11.dll"))
        p, u = C.c_void_p, C.c_uint32
        dll.studio_open.argtypes = [C.c_char_p, C.c_char_p, u, C.c_int, p, u, p, u]
        dll.studio_open.restype = p
        dll.studio_cache.argtypes = [p, u, u, p, p, u]
        dll.studio_draw.argtypes = [p, C.POINTER(Params), p, C.c_int, u, p, p, u, p, p, u, p, p, u]
        dll.studio_close.argtypes = [p]
        dll.studio_close.restype = None
        name = C.create_string_buffer(512)
        self.error = C.create_string_buffer(8192)
        shader = b"#define RESIDENT_TRAILS 1\n" + shader_source(HERE / "particle_light.hlsl")
        trail = (HERE / "studio_trails.hlsl").read_bytes()
        self.handle = dll.studio_open(shader, trail, capacity, int(warp), name, len(name), self.error, len(self.error))
        if not self.handle:
            raise RuntimeError(self.error.value.decode("utf-8", "replace"))
        self.close = weakref.finalize(self, dll.studio_close, self.handle)
        self.label = name.value.decode("utf-8")
        self.backend = "warp" if warp else "gpu"
        self.bind_display("studio")


class ResidentLighting(BeadRenderer):
    def __init__(self, data, support, backend, adaptive_zoom):
        super().__init__(data, support)
        self.capacity = EXPOSURE["studio"][0]
        self.device = StudioDevice(self.capacity, backend == "warp")
        self.adaptive_zoom = adaptive_zoom
        self.source = self.history_key = None
        self.resident = [None] * self.capacity
        self.ref_axes = np.asarray(data.meta["reference"]["axes"])

    def draw(self, cam, f, w, h, side="left", navigating=False, heads=None, *, direct=False):
        # Gestures never change the exposure, sampling, depth, resolution or material.
        source = (self.data, id(self.support), id(self.speeds))
        if self.source != source:
            self.resident = [None] * self.capacity
            self.source = source
            self.key = self.history_key = None
        self.prepare_view(cam, w, h)
        zoom = closeup_strength(cam.height) if self.adaptive_zoom else 0.
        trail, decay = studio_trail(zoom)
        trail = cam.trail(trail)
        key = (self.key, f, zoom, trail, decay)
        rebuild = self.history_key != key
        single = getattr(self.data, "single_acquisition", False)
        frames = np.arange(max(1, f-math.ceil(trail)), f, dtype=np.int64)
        slots = np.asarray(frames % cam.exposure_frames(self.capacity), np.uint32)
        ages = f - frames
        weights = np.asarray(decay**(ages-1) * np.minimum(1., trail-ages+1.), np.float32)
        if rebuild:
            for frame, slot in zip(frames, slots):
                if self.resident[slot] == frame:
                    continue
                lo, hi = self.data.frames[frame-1:frame+1]
                packed = pack_trail(self.data.rows[lo:hi], self.support, self.speeds, single)
                self.device.call(self.device.dll.studio_cache, int(slot), len(packed), packed.ctypes.data)
                self.resident[slot] = frame

        # Current heads keep the reference stable depth order and exact picking geometry.
        points, count = self.samples(f, heads)
        points = points[np.argsort(points[:, 2], kind="stable")]
        if zoom > 0:
            separate_zoomed_heads(points, cam.height, cam.slab, zoom)
        bins, ids = screen_bins(points, w, h)
        bx, by, bz = self.bounds
        ppm = h / cam.height
        detail = 1. - smooth(2., 5.7, cam.height)
        radius_height = cam.height + zoom * max(0., 1.32-cam.height)
        quarter = (w+3)//4 | (0x80000000 if self.speeds.size else 0)
        lamp = light_vector(self.ref_axes, cam.axes, side)
        # Resident trails do not use the legacy retention factor. The same
        # constant selects the cheaper lighting pass without changing the ABI.
        params = Params(w, h, (w+15)//16, quarter, float(cam.performance), ppm, detail,
                        max(.76, 5.85*h/radius_height/(1280/2.18)), (C.c_float*4)(*lamp, zoom))
        center = np.asarray(cam.center, np.float64)
        view = np.asarray([
            [*center, ppm],
            [*(center-center.astype(np.float32)), max(.001, min(.68*bz, max(.33, .46*by)))],
            [*cam.axes[0], bx], [*cam.axes[1], by], [*cam.axes[2], bz],
            [w, h, detail, zoom],
            [ppm/(1280/2.18), 26*max(w,h)/1280, max(.17,min(.33,.32*cam.height)), single],
            [cam.height/radius_height, bool(cam.slab), 0., 0.],
        ], np.float32)
        self.device.serial += 1
        self.device.call(self.device.dll.studio_draw, C.byref(params), view.ctypes.data, rebuild, len(slots),
                         slots.ctypes.data, weights.ctypes.data, len(points), points.ctypes.data,
                         bins.ctypes.data, len(ids), ids.ctypes.data)
        self.history_key = key
        self.frame = f
        image = DisplayFrame(self.device, w, h)
        return (image if direct else image.pixels()), count
