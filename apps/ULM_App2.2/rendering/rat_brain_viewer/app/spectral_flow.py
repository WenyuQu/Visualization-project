"""Spectral flow. Draw measured samples as small, fading discs on charcoal.

The palette is fixed in mm/s across runs. Dot size varies with camera distance
and track support. Optional depth emphasis changes brightness without moving
the camera. Dot size does not measure vessel diameter.
The GPU keeps a bounded ring of observation buffers. The CPU path and picking use
the same footprints, clipping and chronological compositing order.
"""
import ctypes as C
import math
import weakref

import numpy as np
from numba import njit, prange

from gpu_display import DisplayDevice, DisplayFrame
from style_session import load_device
from style_sources import flow_source
from renderer import BLOCK_ROWS, EXPOSURE, HERE, compact_rows, track_visibility
from speed_colour import UNKNOWN

STOPS = np.array([0., 8., 13., 18., 23., 27., 32., 36., 40.])
COLOURS = np.array([
    [66, 251, 229], [12, 223, 255], [24, 153, 255], [98, 92, 255],
    [212, 85, 225], [255, 118, 172], [255, 44, 57], [255, 90, 15], [255, 177, 15],
], np.uint8)
DIRECTION = np.array([[255, 197, 64], [28, 199, 255], [190, 165, 199]], np.uint8)
BACKGROUND = (10, 11, 14)
HISTORY, DECAY = EXPOSURE["spectral"]


@njit(inline="always")
def channel(speed, c):
    if not math.isfinite(speed):
        return float(UNKNOWN[c])
    for i in range(1, len(STOPS)):
        if speed <= STOPS[i]:
            t = max(0., (speed - STOPS[i-1]) / (STOPS[i] - STOPS[i-1]))
            return (1. - t) * COLOURS[i-1, c] + t * COLOURS[i, c]
    return float(COLOURS[-1, c])


@njit(inline="always")
def emphasis(row, table, sparse):
    if sparse == 1.:
        return 1., 1.
    strength = track_visibility(row, table)
    if strength < .021 and sparse == 0.:
        return 0., 0.
    length = min(1., max(0., (int(row["span"]) - 3) / 27.))
    support = row["support"] / 255.
    t = min(1., max(0., (strength - .18) / .66))
    aligned = t*t*(3. - 2.*t)
    ink = min(1., 1.24 * strength ** .75)
    wide = ink * (.16 + .84 * support) * (.52 + .48 * length) * (.05 + .43 * aligned)
    dim = .27 if row["hue"] == 2 else 1.
    near = dim * min(1., ink / .65)
    far = dim * min(1., wide / .28)
    return max(near, sparse), max(far, sparse)


def sparse_floor(data):
    # Small selections have few independent visits. Keep their tracks visible
    # without requiring the repeated support available in a large overlay.
    return 1. if data.single_acquisition else max(0., 1. - math.log2(data.meta["blocks"]) / 4.)


@njit(cache=True, nogil=True)
def _pack_block(rows, table, speeds, sparse, result, start, stop):
    n = start
    for i in range(start, stop):
        row = rows[i]
        detail_gain, wide_gain = emphasis(row, table, sparse)
        if not detail_gain:
            continue
        for c in range(3):
            result[n, c] = row["p"][c]
            value = (channel(speeds[row["uid"]], c) if len(speeds)
                     else float(DIRECTION[min(2, int(row["hue"])), c]))
            result[n, 4+c] = value / 255.
        result[n, 3] = detail_gain
        result[n, 7] = wide_gain
        n += 1
    return n - start


@njit(cache=True, nogil=True, parallel=True)
def pack(rows, table, speeds, sparse):
    """Keep chronological alpha blending exact even when blocks finish out of order."""
    result = np.empty((len(rows), 8), np.float32)
    if len(rows) <= BLOCK_ROWS:
        count = _pack_block(rows, table, speeds, sparse, result, 0, len(rows))
        return result[:count]
    blocks = (len(rows) + BLOCK_ROWS - 1) // BLOCK_ROWS
    starts = np.empty(blocks, np.int64)
    counts = np.empty(blocks, np.int64)
    for job in prange(blocks):
        start = np.int64(job) * BLOCK_ROWS
        starts[job] = start
        counts[job] = _pack_block(rows, table, speeds, sparse, result, start,
                                  min(start + BLOCK_ROWS, len(rows)))
    return compact_rows(result, starts, counts)


# The VTK mesh, film camera and point shader share a vertical field of view.
FOV_DEGREES = 50.
HALF_TAN = math.tan(math.radians(FOV_DEGREES * .5))


@njit(cache=True, nogil=True)
def fit_height(points, center, axes, aspect, turn=False):
    """Fit the full recording at one angle or throughout a complete orbit.

    A point at signed depth z has vertical room (distance - z) * tan(fov/2).
    During an orbit its horizontal position and depth trace a circle, so the
    worst case can be found analytically. No sampled angles or new volume
    are needed. The viewer caches this value outside the playback loop.
    """
    vertical = 1.04 / HALF_TAN
    horizontal = vertical / aspect
    orbit_width = math.hypot(1., horizontal)
    distance = 0.
    for p in points:
        a, b, c = p[0]-center[0], p[1]-center[1], p[2]-center[2]
        x = a*axes[0, 0] + b*axes[0, 1] + c*axes[0, 2]
        y = a*axes[1, 0] + b*axes[1, 1] + c*axes[1, 2]
        z = a*axes[2, 0] + b*axes[2, 1] + c*axes[2, 2]
        if turn:
            radius = math.sqrt(x*x + z*z)
            distance = max(distance, radius + abs(y)*vertical, radius*orbit_width)
        else:
            distance = max(distance, z + max(abs(y)*vertical, abs(x)*horizontal))
    return 2. * HALF_TAN * distance


def clip_range(data, center, toward, distance):
    """Keep positive depths when moving inside the volume, even with no mesh."""
    extent = max(float(np.ptp(data.corners, axis=0).max()), 1.e-7)
    near = max(1.e-9, .0008 * extent, distance * 1.e-5)
    far = distance + max(0., -float(np.min((data.corners - center) @ toward))) + extent
    return near, far


def view_constants(data, cam, w, h):
    # The target and orbit axis stay fixed when the user chooses a depth.
    # A positive offset points from the target towards the eye.
    distance = cam.height / (2. * HALF_TAN)
    extent = max(float(np.ptp(data.corners, axis=0).max()), 1.e-7)
    near, far = clip_range(data, cam.center, cam.axes[2], distance)
    offset = getattr(cam, "focus_offset", None)
    width = 0.
    if offset is not None:
        width = max(near, .32 * (distance - offset) * 2. * HALF_TAN)
        if cam.slab:
            width = min(width, .72 * cam.slab)
    # A physical footprint scales inversely with eye distance. Limit only
    # very large foreground discs so the camera can pass a nearby vessel.
    radius = (2.8 if data.single_acquisition else .78) * extent / cam.height * h / 1080.
    v = np.zeros((7, 4), np.float32)
    v[0, :3], v[0, 3] = cam.center, h / cam.height
    v[1, :3], v[1, 3] = np.asarray(cam.center, float) - v[0, :3], width
    v[2:5, :3] = cam.axes
    v[2, 3], v[3, 3], v[4, 3] = distance, offset or 0., cam.slab
    v[5] = w, h, radius, 7.2 * h / 1080.
    v[6] = near, far, extent / cam.height, float(cam.flow_orthographic)
    return v


@njit(inline="always")
def axis(d0, d1, d2, a):
    return d0 * a[0] + d1 * a[1] + d2 * a[2]


@njit(inline="always")
def project_sample(p, detail_gain, wide_gain, v, head):
    # Match spectral.hlsl. CPU images and mouse coordinates run top to bottom.
    d0 = (p[0] - v[0, 0]) - v[1, 0]
    d1 = (p[1] - v[0, 1]) - v[1, 1]
    d2 = (p[2] - v[0, 2]) - v[1, 2]
    z = axis(d0, d1, d2, v[4])
    depth = v[2, 3] - z
    offset = z - v[3, 3]
    # In a parallel view the perspective eye may lie inside the volume.
    # Keep the physical slab but ignore the perspective near and far planes.
    parallel = v[6, 3] > 0.
    if ((not parallel and (depth <= v[6, 0] or depth >= v[6, 1])) or
            (v[4, 3] > 0 and abs(offset) > v[4, 3])):
        return 0., 0., 0., 0., 0.
    w, h, radius, cap = v[5]
    ratio = 1. if parallel else v[2, 3] / depth
    ppm = v[0, 3] * ratio
    x = w * .5 + ppm * axis(d0, d1, d2, v[2])
    y = h * .5 - ppm * axis(d0, d1, d2, v[3])
    if abs(x - w*.5) > w*.5 + cap + .51 or abs(y - h*.5) > h*.5 + cap + .51:
        return 0., 0., 0., 0., 0.
    scale = .58 + .43 * wide_gain + .25 * detail_gain
    raw = radius * ratio * scale * (1.25 if head else 1.)
    # Preserve inverse distance exactly until a foreground dot is large.
    # The transition to the upper limit has unit slope at the join.
    extra = max(0., raw - .6 * cap)
    r = min(raw, .6 * cap) + extra / (1. + extra / (.4 * cap))
    close = min(1., max(0., (v[6, 2] * ratio - 1.) / 5.))
    close = close*close*(3. - 2.*close)
    gain = wide_gain + close * (detail_gain - wide_gain)
    # Only an explicit focus sets a nonzero width. It never moves a point.
    focus = 1.
    if v[1, 3] > 0:
        focus = 1. / (1. + (abs(offset) / v[1, 3]) ** 3)
    alpha = (.018 + .982 * gain ** 1.32) * (.12 + .88 * focus)
    return x, y, r, alpha, .72 + .28 * focus


@njit(inline="always")
def coverage(dx, dy, radius):
    a = min(1., max(0., radius + .5 - math.sqrt(dx*dx + dy*dy)))
    return a * a * (3. - 2. * a) * min(1., 4. * radius * radius)


@njit(cache=True, nogil=True)
def count_heads(rows, v):
    # Match the viewer counter across styles, including faint tracks in the
    # field of view and excluding historical samples.
    count = 0
    for row in rows:
        p = row["p"]
        x, y, r, _, _ = project_sample(p, 1., 1., v, True)
        if r > 0 and 0 <= x < v[5, 0] and 0 <= y < v[5, 1]:
            count += 1
    return count


@njit(cache=True, nogil=True)
def paint(image, points, v, weight, head):
    h, w = image.shape[:2]
    for p in points:
        x, y, r, alpha, light = project_sample(p, p[3], p[7], v, head)
        if not r:
            continue
        for j in range(max(0, int(y-r-1)), min(h, int(y+r+2))):
            for i in range(max(0, int(x-r-1)), min(w, int(x+r+2))):
                a = weight * alpha * coverage(i+.5-x, j+.5-y, r)
                if a <= 0:
                    continue
                for c in range(3):
                    dye = p[4+c]
                    if head:
                        dye += .10 * (1. - dye)
                    prev = float(image[j, i, c])
                    image[j, i, c] = round(prev + a * (255. * light * dye - prev))


def layers(data, frame, heads, length=HISTORY):
    for f in range(max(1, frame - length + 1), frame + 1):
        age = frame - f
        rows = (heads.rows if age == 0 and heads is not None
                else data.rows[data.frames[f-1]:data.frames[f]])
        yield f, rows, (.91 * DECAY ** (age-1) if age else 1.)


@njit(cache=True, nogil=True)
def hit_layer(rows, table, sparse, v, x, y, weight, head, transmission):
    best, index = 0., -1
    for i in range(len(rows)-1, -1, -1):
        row = rows[i]
        detail_gain, wide_gain = emphasis(row, table, sparse)
        if not detail_gain:
            continue
        cx, cy, r, alpha, light = project_sample(row["p"], detail_gain, wide_gain, v, head)
        if not r or abs(cx-x) > r+.5 or abs(cy-y) > r+.5:
            continue
        a = weight * alpha * coverage(cx-x, cy-y, r)
        score = transmission * a * light
        if score > best:
            best, index = score, i
        transmission *= 1. - a
        if transmission < .001:
            break
    return best, index, transmission


@njit(cache=True, nogil=True)
def nearest_head(rows, table, sparse, v, x, y, tolerance):
    # A nearby trail can be brighter than a tiny current head. Snap a right
    # click only to current samples and resolve overlaps at the chosen pixel.
    limit = tolerance * tolerance
    best, px, py = -1., -1., -1.
    for row in rows:
        detail, wide = emphasis(row, table, sparse)
        if not detail:
            continue
        cx, cy, r, alpha, light = project_sample(row["p"], detail, wide, v, True)
        if not r or abs(cx-x) > tolerance+r or abs(cy-y) > tolerance+r:
            continue
        dx, dy = x-cx, y-cy
        fraction = min(1., max(0., r-.5) / max(.001, math.hypot(dx, dy)))
        ix = math.floor(cx + dx*fraction) + .5
        iy = math.floor(cy + dy*fraction) + .5
        if not (0 <= ix < v[5, 0] and 0 <= iy < v[5, 1]):
            continue
        distance = (ix-x)**2 + (iy-y)**2
        strength = alpha * light * coverage(cx-ix, cy-iy, r)
        if strength >= .04 and (distance < limit or (distance == limit and strength > best)):
            limit, best, px, py = distance, strength, ix, iy
    return px, py


def pick(data, cam, frame, heads, table, w, h, x, y, tolerance, hit, current_track):
    v = view_constants(data, cam, w, h)
    sparse = sparse_floor(data)
    history = list(layers(data, frame, heads, cam.exposure_frames(HISTORY)))
    if current_track:
        rows = history[-1][1]
        px, py = nearest_head(rows, table, sparse, v, x, y, tolerance)
        if px < 0:
            return None
        _, i, _ = hit_layer(rows, table, sparse, v, px, py, 1., True, 1.)
        return int(rows[i]["uid"]) if i >= 0 else None
    x, y = hit[:2]
    selected, best, transmission = None, 0., 1.
    for f, rows, weight in reversed(history):
        score, i, transmission = hit_layer(rows, table, sparse, v, x, y,
                                           weight, f == frame, transmission)
        if score > best:
            selected, best = (rows[i]["p"].astype(float), f), score
        if transmission <= best:
            break
    return selected


class SpectralDevice(DisplayDevice):
    def __init__(self, warp):
        self.dll = dll = load_device(HERE / "spectral_d3d11.dll")
        p, u = C.c_void_p, C.c_uint32
        dll.spectral_open.argtypes = [C.c_char_p, u, C.c_int, p, u, p, u]
        dll.spectral_open.restype = p
        dll.spectral_cache.argtypes = [p, u, u, p, p, u]
        dll.spectral_draw.argtypes = [p, u, u, p, u, p, p, p, u]
        dll.spectral_close.argtypes = [p]
        dll.spectral_close.restype = None
        name = C.create_string_buffer(512)
        self.error = C.create_string_buffer(8192)
        shader = flow_source()
        self.handle = dll.spectral_open(shader, HISTORY+1, int(warp), name, len(name),
                                        self.error, len(self.error))
        if not self.handle:
            raise RuntimeError(self.error.value.decode("utf-8", "replace"))
        self.close = weakref.finalize(self, dll.spectral_close, self.handle)
        self.label = name.value.decode("utf-8")
        self.backend = "warp" if warp else "gpu"
        self.bind_display("spectral")

    def upload(self, slot, points):
        self.call(self.dll.spectral_cache, slot, len(points), points.ctypes.data)

    def draw(self, w, h, v, slots, weights, direct):
        ids = np.asarray(slots, np.uint32)
        fades = np.asarray(weights, np.float32)
        self.serial += 1
        self.call(self.dll.spectral_draw, w, h, v.ctypes.data, len(ids),
                  ids.ctypes.data, fades.ctypes.data)
        frame = DisplayFrame(self, w, h)
        return frame if direct else frame.pixels()


class SpectralRenderer:
    def __init__(self, backend="auto"):
        self.backend, self.device, self.error = backend, None, None
        self.source = self.speeds = self.table = None
        self.cache = {}
        if backend != "cpu":
            try:
                self.device = SpectralDevice(backend == "warp")
            except (OSError, RuntimeError) as exc:
                if backend != "auto":
                    raise
                self.error = str(exc)

    def draw(self, data, table, speeds, cam, frame, heads, w, h, direct):
        if self.source is not data or self.speeds is not speeds or self.table is not table:
            self.cache.clear()
            self.source, self.speeds, self.table = data, speeds, table
        v = view_constants(data, cam, w, h)
        slots, weights = [], []
        try:
            sparse = sparse_floor(data)
            length = cam.exposure_frames(HISTORY)
            for f, rows, weight in layers(data, frame, heads, length):
                # A separate slot keeps interpolated heads out of measured history.
                moving = f == frame and heads is not None
                slot, key = (HISTORY, heads) if moving else (f % length, f)
                saved = self.cache.get(slot)
                match = saved is not None and (saved[0] is key if moving else saved[0] == key)
                if not match:
                    points = pack(rows, table, speeds, sparse)
                    if self.device:
                        self.device.upload(slot, points)
                    self.cache[slot] = key, points
                slots.append(slot)
                weights.append(weight)
            count = count_heads(rows, v)  # The last layer contains the displayed heads.
            if self.device:
                return self.device.draw(w, h, v, slots, weights, direct), count
        except (OSError, RuntimeError) as exc:
            if not self.device or self.backend != "auto":
                raise
            self.error = str(exc)
            self.device.close()
            self.device = None
            return self.draw(data, table, speeds, cam, frame, heads, w, h, False)
        image = np.empty((h, w, 3), np.uint8)
        image[:] = BACKGROUND
        for slot, weight in zip(slots, weights):
            paint(image, self.cache[slot][1], v, weight, slot == slots[-1])
        return image, count
