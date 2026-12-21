"""Macro lighting and full-resolution depth layers for measured, dotted trajectories."""
import ctypes as C
import weakref
import math

import numpy as np
from numba import njit, prange

from gpu_display import DisplayDevice, DisplayFrame
from renderer import BLOCK_ROWS, compact_rows, EXPOSURE, HERE, smooth, track_visibility, transform
from speed_colour import shader_source, speed_code

HISTORY, DECAY = EXPOSURE["macro"]

NO_LABELS = np.empty(0, np.uint8)


@njit(cache=True, nogil=True)
def _accumulate(rows, lo, step, mass):
    for row in rows:
        p = row['p']
        i = int(round((p[0]-lo[0])/step))
        j = int(round((p[1]-lo[1])/step))
        k = int(round((p[2]-lo[2])/step))
        if 0 <= i < mass.shape[0] and 0 <= j < mass.shape[1] and 0 <= k < mass.shape[2]:
            mass[i, j, k] += .12 + row['support']/255.


def normals(data):
    """Camera-independent lighting only. Never turn the density into extra glyphs."""
    from scipy.ndimage import gaussian_filter
    lo = data.corners.min(axis=0)
    extent = data.corners.max(axis=0) - lo
    step = max(float(extent.max())/200, 1.e-6)
    lo = lo-4*step
    shape = np.ceil(extent/step).astype(int)+9
    mass = np.zeros(shape, np.float32)
    _accumulate(data.rows, lo, step, mass)
    result = np.zeros((*shape, 3), np.float32)
    for sigma, scale in ((.79, .4), (1.58, .6)):
        smooth = gaussian_filter(mass, sigma, truncate=3.)
        grad = np.gradient(smooth)
        norm = np.sqrt(sum(a*a for a in grad)) + .002
        for axis, g in enumerate(grad):
            result[..., axis] -= scale*g/norm
    return lo, step, result


@njit(inline='always')
def _wide(support, span, vis):
    return (.26+.74*support)*(.62+.38*span)*(.5+.5*vis)


@njit(cache=True, nogil=True)
def _pack_block(rows, start, end, out, table, speeds, labels, lo, step, volume, sparse):
    n = start
    for index in range(start, end):
        row = rows[index]
        vis = track_visibility(row, table)
        if vis < .021 and not sparse:
            continue
        p, uid = row['p'], row['uid']
        colour = row['hue']
        if len(labels) and labels[uid] < 2:
            colour = labels[uid]
        for axis in range(3):
            out[n, axis] = p[axis]
        support = row['support']/255.
        span = min(1., max(0., (int(row['span'])-3)/27.))
        seed = (np.uint64(uid)*1664525+1013904223)//8192 % 4096/4095.
        r = (4.55+1.15*support+.75*span+1.2*seed)/(1280/2.18)
        out[n, 3] = r*(.77 if row['hue'] == 2 else 1.)
        # Trilinear interpolation keeps the broad highlight fixed during subframes.
        x, y, z = (p[0]-lo[0])/step, (p[1]-lo[1])/step, (p[2]-lo[2])/step
        a, b, c = int(x), int(y), int(z)
        if 0 <= a < volume.shape[0]-1 and 0 <= b < volume.shape[1]-1 and 0 <= c < volume.shape[2]-1:
            for i in range(2):
                for j in range(2):
                    for k in range(2):
                        weight = (1.-abs(x-a-i))*(1.-abs(y-b-j))*(1.-abs(z-c-k))
                        for axis in range(3):
                            out[n, axis+4] += weight*volume[a+i,b+j,c+k,axis]
        out[n, 7] = vis
        out[n, 8] = colour
        if len(speeds):
            out[n, 9] = speed_code(speeds[uid])
        out[n, 10] = _wide(support, span, vis)
        n += 1
    return n - start


@njit(cache=True, nogil=True, parallel=True)
def pack(rows, table, speeds, labels, lo, step, volume, sparse):
    """Interpolate normals in parallel without changing the order of depth ties."""
    out = np.zeros((len(rows), 12), np.float32)
    jobs = (len(rows) + BLOCK_ROWS - 1) // BLOCK_ROWS
    starts = np.empty(jobs, np.int64)
    counts = np.empty(jobs, np.int64)
    for job in prange(jobs):
        start = np.int64(job) * BLOCK_ROWS
        starts[job] = start
        counts[job] = _pack_block(rows, start, min(start + BLOCK_ROWS, len(rows)), out,
                                  table, speeds, labels, lo, step, volume, sparse)
    return compact_rows(out, starts, counts)


def _focus_window(params, cam, data):
    """Build a soft foreground cutaway in millimetres, anchored to the picked point."""
    if cam.focus_point is None or cam.focus_strength <= 0.:
        return
    point = np.asarray(cam.focus_point, float)
    x, y, z = cam.axes @ (point - cam.center)
    # The default round window also works with render-only data. A matching
    # centreline can guide the orientation, but never moves the clicked point.
    guard = .115
    radius = max(.24*cam.height, .18)
    axis = (1., 0., 1., 0.)
    source = getattr(data, 'full_dataset', data)
    if getattr(source, 'folder', None) is not None:
        if not hasattr(source, '_macro_graph'):
            from branch_colours import _graph
            source._macro_graph = _graph(source)
        if source._macro_graph is not None:
            tree, _, tangents, radii, _ = source._macro_graph
            distance, i = tree.query(point)
            r = radii[i]
            if distance <= max(.045, 1.55*r):
                # Allow for a click on the far wall of a thick or tilted branch.
                offset = (tree.data[i] - point) @ cam.axes[2]
                guard = max(guard, 1.15*r + offset + .025)
                dx, dy, dz = cam.axes @ tangents[i]
                length = math.hypot(dx, dy)
                if length > .45:
                    # Shorten the ellipse continuously when viewing the branch end-on.
                    stretch = float(smooth(.45, .90, length))
                    radius = max((.24-.06*stretch)*cam.height, 2.*r, .18)
                    axis = (dx/length, dy/length, 1.-.48*stretch, dz/length*stretch)
    params[6, 3] = min(1., cam.focus_strength)
    # During a film move the optical plane may still be approaching the anchor.
    params[7] = x, y, radius, guard + max(0., z)
    params[8] = axis


@njit(inline='always')
def _transmission(x, y, z, params):
    """Same foreground attenuation as Project in macro_layers.hlsl, including hidden picks."""
    strength = params[6, 3]
    if strength <= 0. or z <= params[7, 3]:
        return 1.
    x, y = x-params[7, 0], y-params[7, 1]
    radius, guard = params[7, 2], params[7, 3]
    u, v = params[8, 0], params[8, 1]
    along = x*u + y*v
    distance = math.hypot(along*params[8, 2], y*u-x*v)
    edge = guard + min(2.*guard, max(0., along*params[8, 3]))
    amount = (1.-smooth(radius, 2.05*radius, distance))*smooth(edge, edge+.155, z)
    return 1.-strength*amount


def view(cam, w, h, speed, sparse, single, data=None):
    # Nine float4 rows shared with macro_layers.hlsl and the D3D11 backend.
    params = np.zeros((9, 4), 'f4')
    params[0, :3] = cam.center
    params[0, 3] = h/cam.height
    params[1, :3] = cam.center-params[0, :3].astype(float)
    # Widen the background depth range in the overview. Near-side visibility
    # uses distance in mm and remains independent of the zoom factor.
    detail = np.clip((9.-cam.height)/5., 0., 1.)
    detail = detail*detail*(3.-2.*detail)
    params[1, 3] = 1./(1.+(1.-detail)*.78*cam.height)
    params[2:5, :3] = cam.axes
    params[2:5, 3] = speed, sparse, cam.slab
    params[5] = w, h, np.clip(cam.macro_depth, 0., 1.), float(cam.performance)
    params[6] = detail,26*max(w,h)/1280,2.5*max(.8,h/720.) if single else 0.,0.
    _focus_window(params, cam, data)
    return params


@njit(cache=True, nogil=True, parallel=True)
def count_heads(rows, axes, center, width, height, slab, params):
    count = 0
    for index in prange(len(rows)):
        x, y, z = transform(rows[index]['p'], axes, center)
        if abs(x) <= width/2 and abs(y) <= height/2 and (slab <= 0 or abs(z) <= slab):
            if _transmission(x, y, z, params) > .0001:
                count += 1
    return count


class MacroDevice(DisplayDevice):
    def __init__(self, warp):
        try:
            self.dll = dll = C.CDLL(str(HERE / "macro_d3d11_v4.dll"))
        except OSError:
            self.dll = dll = C.CDLL(str(HERE / "macro_d3d11_v3.dll"))
        self.local_order = False
        self.supports_local = warp and hasattr(dll, "macro_draw_preview")
        p, u = C.c_void_p, C.c_uint32
        dll.macro_open.argtypes = [C.c_char_p, u, C.c_int, p, u, p, u]
        dll.macro_open.restype = p
        dll.macro_cache.argtypes = [p, u, u, p, p, u]
        dll.macro_draw.argtypes = [p, u, u, p, u, p, p, p, u]
        if self.supports_local:
            dll.macro_cache_preview.argtypes = dll.macro_cache.argtypes
            dll.macro_draw_preview.argtypes = dll.macro_draw.argtypes
        dll.macro_close.argtypes = [p]
        dll.macro_close.restype = None
        name = C.create_string_buffer(512)
        self.error = C.create_string_buffer(8192)
        shader = (b"#define SORTED_EXPOSURE 1\n" + shader_source(HERE / "macro_layers.hlsl")
                  + b"\n" + (HERE / "macro_order.hlsl").read_bytes())
        self.handle = dll.macro_open(shader, HISTORY+1, int(warp), name, len(name),
                                        self.error, len(self.error))
        if not self.handle:
            raise RuntimeError(self.error.value.decode("utf-8", "replace"))
        self.close = weakref.finalize(self, dll.macro_close, self.handle)
        self.label = name.value.decode("utf-8")
        self.backend = "warp" if warp else "gpu"
        self.bind_display("macro")

    def upload(self, slot, points):
        cache = self.dll.macro_cache_preview if self.local_order else self.dll.macro_cache
        self.call(cache, slot, len(points), points.ctypes.data)

    def draw(self, w, h, v, slots, weights, direct):
        ids = np.asarray(slots, np.uint32)
        fades = np.asarray(weights, np.float32)
        self.serial += 1
        draw = self.dll.macro_draw_preview if self.local_order else self.dll.macro_draw
        self.call(draw, w, h, v.ctypes.data, len(ids),
                  ids.ctypes.data, fades.ctypes.data)
        frame = DisplayFrame(self, w, h)
        return frame if direct else frame.pixels()


class MacroRenderer:
    """Keep the same 28 observation buffers at rest and during interaction."""

    def __init__(self, data, backend='auto'):
        self.error = None
        self.policy = backend
        try:
            self.device = MacroDevice(backend in ('warp', 'cpu'))
        except (OSError, RuntimeError) as exc:
            if backend != 'auto':
                raise
            self.error = str(exc)
            self.device = MacroDevice(True)
        self.field = normals(data)
        self.state = None
        self.cache = {}

    def draw(self, data, table, speeds, labels, cam, frame, heads, w, h, direct):
        args = data, table, speeds, labels, cam, frame, heads, w, h, direct
        try:
            return self._draw(*args)
        except (OSError, RuntimeError) as exc:
            if self.policy != "auto" or self.device.backend != "gpu":
                raise
            # Device loss also invalidates all resident frame slots. Retry this
            # frame exactly once, with the original dimensions and observations.
            self.error = str(exc)
            software = MacroDevice(True)
            self.device.close()
            self.device = software
            self.cache.clear()
            return self._draw(*args)

    def _draw(self, data, table, speeds, labels, cam, frame, heads, w, h, direct):
        from spectral_flow import sparse_floor
        # Switching between device and host buffers invalidates all slot identities.
        # The full view benefits from keeping all frames resident. Rebuild a
        # compact list only when zoom or a depth slice can reject whole quads.
        self.device.local_order = bool(cam.performance and self.device.supports_local
                                       and (cam.height < 9. or cam.slab > 0.))
        identity = (data, table, speeds, labels, self.device.local_order)
        if self.state is None or any(a is not b for a, b in zip(identity, self.state)):
            self.state = identity
            self.cache.clear()
        sparse = sparse_floor(data)
        v = view(cam, max(8,w), max(8,h), bool(len(speeds)), sparse, data.single_acquisition, data)
        slots, weights = [], []
        length = cam.exposure_frames(HISTORY)
        for f in range(max(1, frame-length+1), frame+1):
            age = frame-f
            moving = not age and heads is not None
            rows = heads.rows if moving else data.rows[data.frames[f-1]:data.frames[f]]
            slot, key = (HISTORY, heads) if moving else (f % length, f)
            old = self.cache.get(slot)
            if not (old is key if moving else old == key):
                self.device.upload(slot, pack(rows, table, speeds, labels, *self.field, sparse))
                self.cache[slot] = key
            slots.append(slot)
            weights.append(.96*DECAY**(age-1) if age else 1.)
        count = count_heads(rows, cam.axes, cam.center, cam.height*w/h, cam.height, cam.slab, v)
        tiny = min(w,h) < 8
        image = self.device.draw(max(8,w), max(8,h), v, slots, weights, direct and not tiny)
        if tiny:
            import cv2
            image = cv2.resize(image, (w,h))
        return image, count


@njit(inline='always')
def _pick_weight(vis, wide, sparse, z, depth_scale, detail, age):
    """Rank the three depth layers independently of the display palette."""
    conf = smooth(.021, .701, vis)
    weight = .96*DECAY**(age-1) if age else 1.
    alpha = min(1., (.054+.946*max(sparse, vis)**.83)*weight*(1.38+.35*conf))
    alpha *= (1.-detail)*max(sparse, wide)+detail
    alpha *= 1.-detail*.38*(1.-max(conf, sparse))
    if z > 0.:
        signal = max(sparse, smooth(.11, .64, wide))
        near = smooth(.15, .62, z)
        # Account for the transmission of the separate foreground layer.
        return alpha*(1.-near*(1.-(.145+.49*signal)))*(1.-.18*.87*near*detail)
    # A sharp dot in the rear layer may be covered by another layer.
    # Apply its display gain and a depth preference for picking only.
    back = smooth(.20, .66, -z*depth_scale)
    display_gain = 1.-.36*back
    return alpha*display_gain*(1.-.5*back)


@njit(cache=True, nogil=True)
def _hit(rows, offsets, ranges, table, sparse, single, centre, axes, slab, scale,
         x, y, limit, height, settings, tolerance, age):
    """Rank recorded centres by visible coverage, proximity and focus."""
    best, selected = 0., -1
    covered, nearby = [], []
    for a, b in ranges:
        for i in range(offsets[a], offsets[b]):
            row = rows[i]
            dx, dy, z = transform(row['p'], axes, centre)
            if slab > 0 and abs(z) > slab:
                continue
            distance = math.hypot(dx*scale-x, dy*scale-y)
            if distance > tolerance+limit*1.46+1.:
                continue
            vis = track_visibility(row, table)
            if not sparse and vis < .021:
                continue
            span = min(1., max(0., (int(row['span'])-3)/27.))
            seed = (np.uint64(row['uid'])*1664525+1013904223)//8192 % 4096/4095.
            r = (4.55+1.15*row['support']/255.+.75*span+1.2*seed)/(1280/2.18)
            r *= .77 if row['hue'] == 2 else 1.
            r = max(.68, min(limit, r*scale))*1.275*(1. if age else 1.14)
            if single:
                r = max(r, 2.5*max(.8,height/720.))
            detail_scale = smooth(1.15, 3.25, r)
            zoom = max(0., r-1.)/1.38
            # Match Project, with smaller dots along the trail than at its head.
            size = .50 if age else .56
            r *= 1.-(1.-size)*zoom*zoom/(1.+zoom*zoom)
            if distance > r+.5+tolerance:
                continue
            wide = _wide(row['support']/255., span, vis)
            transmission = _transmission(dx, dy, z, settings)
            if transmission <= .0001:
                continue
            # Match the optical depth used for display, after physical clipping.
            optical_z = z * settings[5, 2]
            gain = transmission*_pick_weight(vis, wide, sparse, optical_z,
                                             settings[1, 3], settings[6, 0], age)
            if age:
                gain *= 1.-.20*detail_scale
            # With the lens off, reproduce the disc coverage at this pixel.
            # The physical depth still orders the hits, including older trails.
            if settings[5, 2] == 0.:
                feather = .72 + (max(.98, .00048*height)-.72)*detail_scale
                if distance < r+feather:
                    coverage = 1.-smooth(max(0., r-feather), r+feather, distance)
                    opacity = coverage*gain
                    if row['hue'] == 2 and settings[2, 3] == 0.:
                        opacity *= .47
                    if opacity > 0.:
                        covered.append((z, i, opacity))
                        continue
            # Keep a nearby candidate when the pointer misses the actual discs.
            score = gain / (1.+(distance/max(r,1.))**2)
            if not age and settings[5, 2] == 0.:
                nearby.append((z, i, score))
            if score > best:
                best, selected = score, i
    return selected, best, covered, nearby


def _visible_sample(fragments, current_track):
    """Choose the strongest visible contribution, using the reverse of GPU draw order."""
    remaining = 1.
    choice, best = None, 0.
    for z, age, i, alpha, rows in sorted(fragments, key=lambda f: (f[0], -f[1], f[2]),
                                         reverse=True):
        visible = remaining * alpha
        # Trails occlude heads too. Only a current head can identify a live track.
        if (not current_track or age == 0) and visible > best:
            choice, best = (rows[i], age), visible
        remaining *= 1.-alpha
        if remaining <= max(best, .5/255.):
            break
    return choice


def pick(data, cam, frame, heads, table, rgb, x, y, tolerance, current_track, *, speed=False):
    from picking import ink_under_pointer
    from renderer import Camera
    from spectral_flow import sparse_floor
    ink = ink_under_pointer(rgb, x, y, tolerance, (13, 6, 35))
    if ink is None:
        return None
    h, w = rgb.shape[:2]
    sparse = sparse_floor(data)
    settings = view(cam, w, h, speed, sparse, data.single_acquisition, data)
    lens_off = settings[5, 2] == 0.
    if lens_off:
        x, y = ink[:2]
    cap = max(settings[6, 1], settings[6, 2])
    ppm = h/cam.height
    offset_x, offset_y = x-w/2, h/2-y
    ray = cam.center+(cam.axes[0]*offset_x+cam.axes[1]*offset_y)/ppm
    region = Camera(ray, cam.axes, 2*(cap*1.46+2+tolerance)/ppm, cam.slab)
    _, ranges = data.frustum(region, 1, 1)
    top, choice = 0., None
    fragments = []
    for age in range(1 if current_track and not lens_off else min(frame, cam.exposure_frames(HISTORY))):
        f = frame-age
        rows, tiles = ((heads.rows, heads.tiles[0]) if not age and heads is not None
                       else (data.rows, data.tiles[f-1]))
        i, score, covered, nearby = _hit(
            rows, tiles, ranges, table, sparse, data.single_acquisition, cam.center,
            cam.axes, cam.slab, ppm, offset_x, offset_y, cap, h, settings, tolerance, age)
        if not age:
            live, candidates = rows, nearby
        fragments.extend((z, age, j, alpha, rows) for z, j, alpha in covered)
        if (age == 0 or not current_track) and i >= 0 and score > top:
            top = score
            choice = int(rows[i]['uid']) if current_track else (rows[i]['p'].astype(float), f)
    if fragments:
        hit = _visible_sample(fragments, current_track)
        if hit is not None:
            row, age = hit
            return int(row['uid']) if current_track else (row['p'].astype(float), frame-age)
        # A visible trail can cover a different vessel. Limit the usual snap
        # to live heads within the same physical tolerance along the view ray.
        trail, _ = _visible_sample(fragments, False)
        anchor = (trail['p']-cam.center) @ cam.axes[2]
        valid = ((score, j) for z, j, score in candidates if abs(z-anchor)*ppm <= tolerance)
        best = max(valid, default=None)
        return int(live[best[1]]['uid']) if best is not None else None
    return choice
