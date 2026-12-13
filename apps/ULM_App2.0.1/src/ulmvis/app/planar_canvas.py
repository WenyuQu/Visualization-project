"""Equal-scale planar rendering shared by the viewer, screenshots and movies."""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import gaussian_filter
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

BG = (6, 10, 21)
GOLD, BLUE, NEUTRAL = (255, 182, 65), (38, 183, 254), (166, 158, 193)
Q = C.Qt


def palette(velocity, mode, axis=None):
    valid = np.isfinite(velocity).all(axis=1)
    rgb = np.tile(NEUTRAL, (len(velocity), 1))
    limit = None
    if mode == "direction":
        component=velocity[:,1] if axis is None else velocity @ np.asarray(axis)
        rgb[component > 0] = GOLD
        rgb[component < 0] = BLUE
    elif mode == "speed":
        speed = np.linalg.norm(velocity[valid], axis=1)
        limit = float(np.percentile(speed, 98)) if speed.size else 0.
        t = np.clip(speed / (limit or 1.), 0, 1)
        ramp = [(71, 112, 241), (30, 202, 227), (255, 181, 59), (255, 242, 201)]
        rgb[valid] = np.stack([np.interp(t, np.linspace(0, 1, 4), col) for col in zip(*ramp)], axis=1)
    else:
        rgb[:] = (181, 217, 255)
    return rgb.astype(np.uint8), limit


def bounds(points):
    lo, hi = points.min(0), points.max(0)
    span = max(hi - lo) or 1.
    # Keep a finite viewport for a single point or a straight line.
    return (lo + hi) / 2, np.maximum(hi - lo, span * .06) + span * .045


def reference(points, groups, colours, centre, span, resolution=2600):
    """Bin the selected source in physical space. Blur and tone mapping are display only."""
    width, height = np.maximum(2, np.round(resolution * span / max(span)).astype(int))
    u, v = ((points - centre) / span + .5).T
    pixel = (np.clip(((1-v) * height).astype(int), 0, height-1) * width
             + np.clip((u * width).astype(int), 0, width-1))
    shape = (height, width)

    def field(weights=None):
        a = np.bincount(pixel, weights=weights, minlength=width*height).reshape(shape).astype("f")
        return gaussian_filter(a, 1.05) + .24 * gaussian_filter(a, 3.2)

    mass = field()
    nonzero = mass[mass > .01 * mass.max()]
    white = max(float(np.percentile(nonzero, 99.7)), 1e-10)
    strength = np.clip((np.arcsinh(32 * mass / white) / np.arcsinh(32.))**.68, 0, 1.12)
    gain = strength / np.maximum(mass, 1e-7)
    image = np.empty((height, width, 3), np.uint8)
    for j, base in enumerate(BG):
        signal = field(colours[groups, j].astype("f") / 255.) * gain
        image[:, :, j] = np.clip(base + 262 * signal + 18 * strength**4, 0, 255)
    return G.QImage(image.data, width, height, image.strides[0], G.QImage.Format.Format_RGB888).copy()


def nice_length(mm):
    order = 10. ** math.floor(math.log10(mm))
    return max(f * order for f in (.5, 1., 2., 5.) if f * order <= mm)


class Plane(W.QWidget):
    picked = C.Signal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(330, 260)
        self.setCursor(Q.CursorShape.OpenHandCursor)
        self.drag = None
        self.measure = None
        self.axis=self.research=None
        self.raw=False
        self.ruler=True
        self.pending_point = None
        self.data = None
        self.map = G.QImage()
        self.mode = "direction"
        self.layer = "points"
        self.flip = False
        self.show_live = True
        self.trail = 10
        self.selected = None
        self.brightness = .96
        self._navigation_hint(False)

    def load(self, arrays, info):
        if self.measure is not None:
            self.measure.clear()
        self.pending_point = self.drag = None
        self.data, self.info = arrays, info
        self.frame = info["first"]
        self.dense = len(arrays["frame"]) / (info["last"] - info["first"] + 1) > 1200
        self.selected = None
        self.picked.emit("")
        self.origin, self.span = bounds(np.vstack([arrays[k] for k in ("xy", "path_xy") if k in arrays]))
        self.typical = bounds(np.percentile(arrays["xy"], [.15, 99.85], axis=0))
        self.typical[1][:] *= 1.08
        self.frame_tracks(remember=False)
        self.rebuild()

    def frame_tracks(self, *, remember=True):
        if remember and self.research and hasattr(self,"centre"):self.research.mark()
        centre, span = self.typical
        w, h = self.width(), self.height()
        self.centre = centre.copy()
        self.zoom = min(150., min(w / span[0], h / span[1]) / min(w / self.span[0], h / self.span[1]))
        self.update()

    def fit(self):
        if self.research and hasattr(self,"centre"):self.research.mark()
        if self.data is not None:
            self.centre, self.zoom = self.origin.copy(), 1.
            self.update()

    def rebuild(self):
        if self.data is None:
            return
        self.colours, self.limit = palette(self.data["velocity"], self.mode,self.axis)
        if self.layer == "off":
            self.map = G.QImage()
        else:
            prefix = "path_" if self.layer == "path" and "path_xy" in self.data else ""
            self.map = reference(self.data[prefix+"xy"], self.data[prefix+"group"], self.colours,
                                 self.origin, self.span)
        self.update()

    def transform(self, width, height):
        scale = min(width / self.span[0], height / self.span[1]) * self.zoom
        return np.array([width, height]) * .5, scale * np.array([1., 1. if self.flip else -1.])

    def visible(self, frame):
        f = self.data["frame"]
        return slice(f.searchsorted(frame-self.trail), f.searchsorted(frame, side="right"))

    def draw_dense(self, painter, screen, frames, groups, frame, size):
        """Batch equal-colour points in Qt. Keep all visible samples, even during a drag."""
        painter.save()
        try:
            for when in np.unique(frames):
                mask = frames == when
                pos = screen[mask]
                rgb = self.colours[groups[mask]]
                # Sort a packed colour key once per frame. This preserves the exact speed palette.
                code = rgb.astype(np.int32) @ np.array([65536, 256, 1], dtype=np.int32)
                order = np.argsort(code, kind="stable")
                edges = np.r_[0, np.flatnonzero(np.diff(code[order])) + 1, len(order)]
                age = frame - when
                alpha = int(115 * (1 - age / (self.trail + 1))) if age else 245
                for a, b in zip(edges[:-1], edges[1:]):
                    take = order[a:b]
                    colour = G.QColor(*rgb[take[0]].tolist(), alpha)
                    x, y = np.ascontiguousarray(pos[take].T)
                    # A small antialiased footprint keeps overlapping heads individually visible.
                    # The same offsets and opacity apply to screen and exported frames.
                    painter.setPen(G.QPen(colour, 1.))
                    painter.drawPointsNp(x, y)
                    if age:
                        continue
                    colour.setAlpha(180)
                    painter.setPen(G.QPen(colour, 1.))
                    radius = min(1.25, max(.68, .6 * size))
                    for dx, dy in ((-radius, 0), (radius, 0), (0, -radius), (0, radius)):
                        painter.drawPointsNp(x+dx, y+dy)
                    if size > 1.45:
                        colour.setAlpha(133)
                        painter.setPen(G.QPen(colour, 1.))
                        for dx in (-radius, radius):
                            for dy in (-radius, radius):
                                painter.drawPointsNp(x+dx, y+dy)
            if self.selected is not None:
                painter.setBrush(Q.BrushStyle.NoBrush)
                painter.setPen(G.QPen(G.QColor("white"), 1.5))
                for x, y in screen[(groups == self.selected) & (frames == frame)]:
                    painter.drawEllipse(C.QPointF(x, y), 8*size, 8*size)
        finally:
            painter.restore()

    def paintEvent(self, event):
        with G.QPainter(self) as painter:
            self.draw(painter, self.width(), self.height(), getattr(self, "frame", 0))

    def draw(self, p, w, h, frame, caption=False, measurement=True):
        p.fillRect(0, 0, w, h, G.QColor(*BG))
        if self.data is None:
            return
        p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
        p.setRenderHint(G.QPainter.RenderHint.SmoothPixmapTransform)
        mid, scale = self.transform(w, h)
        if self.raw:
            measurement=False
            f=self.data["frame"]
            xy=mid+(self.data["xy"][np.searchsorted(f,frame):np.searchsorted(f,frame,"right")]-self.centre)*scale
            p.setPen(G.QPen(G.QColor("#d7ebff"),2))
            p.drawPoints(G.QPolygonF([C.QPointF(*point) for point in xy]))
        if not self.raw and not self.map.isNull():
            p.save()
            p.setOpacity(.36 if self.dense and self.show_live else self.brightness)
            p.translate(*map(float, mid + (self.origin - self.centre) * scale))
            if self.flip:
                p.scale(1., -1.)
            sw, sh = self.span * abs(scale)
            p.drawImage(C.QRectF(-sw/2, -sh/2, sw, sh), self.map)
            p.restore()
        size = max(.85, min(w / 1250, h / 800))
        if self.show_live and not self.raw:
            s = self.visible(frame)
            screen = mid + (self.data["xy"][s] - self.centre) * scale
            inside = ((screen[:, 0] >= -24) & (screen[:, 0] <= w+24)
                      & (screen[:, 1] >= -24) & (screen[:, 1] <= h+24))
            frames = self.data["frame"][s][inside]
            groups = self.data["group"][s][inside]
            screen = screen[inside]
            if self.dense and len(screen) > 3000:
                self.draw_dense(p, screen, frames, groups, frame, size)
            else:
                p.setPen(Q.PenStyle.NoPen)
                for (x, y), when, group in zip(screen, frames, groups):
                    c = self.colours[group].tolist()
                    at = C.QPointF(x, y)
                    age = frame - when
                    if age:
                        weight = 1 - age / (self.trail + 1)
                        p.setBrush(G.QColor(*c, int(45 + 180*weight)))
                        p.drawEllipse(at, size*(1+weight), size*(1+weight))
                        continue
                    for r, alpha in ((10, 24), (6, 72), (3.6, 255)):
                        p.setBrush(G.QColor(*c, alpha))
                        p.drawEllipse(at, size*r, size*r)
                    p.setBrush(G.QColor("#fffdf5"))
                    p.drawEllipse(at, size*1.6, size*1.6)
                    if self.selected == group:
                        p.save()
                        p.setBrush(Q.BrushStyle.NoBrush)
                        p.setPen(G.QPen(G.QColor("white"), 1.5))
                        p.drawEllipse(at, 11*size, 11*size)
                        p.restore()
        # The bar shares the actual viewport transform, including movie aspect changes.
        mm = nice_length(min(145*size, w*.22) / scale[0])
        label = f"{mm:g} mm" if mm >= 1 else f"{1000*mm:g} µm"
        font = G.QFont("Segoe UI")
        font.setPixelSize(round(15*size))
        p.setFont(font)
        p.setPen(G.QPen(G.QColor("#e5ebf6"), 2))
        pad = 22*size
        y = h-pad
        if self.ruler:
            p.drawLine(C.QPointF(pad, y), C.QPointF(pad+mm*scale[0], y))
            p.drawText(C.QPointF(pad, y-9*size), label)
        if caption:
            axis = self.info["axis"]
            layer = {"path": "Supplied paths", "points": "Localisations", "off": "No map"}[self.layer]
            dt = (frame-self.info["first"]) / self.info["fps"]
            motion = f"   ·   Frame {frame}   ·   {dt:.4f} s   ·   {self.trail} prior frames" if self.show_live else ""
            horizontal = self.info.get("horizontal", "X")
            p.drawText(C.QPointF(pad, pad+7*size), f"{horizontal} →   {axis} {'↓' if self.flip else '↑'}   ·   {layer}{motion}")
            count = self.info.get("overlay_files", 1)
            if count > 1:
                detail = f"Frame overlay   ·   {count} acquisitions"
                if "slab_y_mm" in self.info:
                    lo, hi = self.info["slab_y_mm"]
                    detail += f"   ·   {lo:g} ≤ Y < {hi:g} mm"
                p.drawText(C.QPointF(pad, pad+30*size), detail)
            if self.mode == "direction":
                axis=getattr(self,"axis_text",axis)
                for i, (colour, name) in enumerate([(GOLD, f"+{axis}"), (BLUE, f"−{axis}"), (NEUTRAL, "Zero / unknown")]):
                    p.setPen(G.QColor(*colour))
                    p.drawText(C.QPointF(w-pad-128*size, pad+(7+i*23)*size), "●  " + name)
            elif self.mode == "speed":
                p.drawText(C.QPointF(w-pad-250*size, y), f"Net speed   0 – {self.limit:.2f} mm/s")

        occupied=[]
        if measurement and self.research is not None:
            from .distance_tool import paint_distance,distance_label
            for row in self.research.records.saved:
                if row["visible"] and row["context"]["file"]==self.research.v.file.currentIndex()+1:
                    pts=mid+(np.array(row["points"])-self.centre)*scale
                    length=np.linalg.norm(np.subtract(*row["points"]))
                    paint_distance(p,pts,row["name"]+"  "+distance_label(length),w,h,size,occupied)
        if measurement and self.measure is not None and self.measure.points:
            from .distance_tool import paint_distance
            points = mid + (np.asarray(self.measure.points) - self.centre) * scale
            paint_distance(p, points, self.measure.label, w, h, size,occupied)

    def image(self, w, h, frame=None, *, measurement=True):
        out = G.QImage(w, h, G.QImage.Format.Format_RGB888)
        with G.QPainter(out) as p:
            self.draw(p, w, h, self.frame if frame is None else frame, caption=True, measurement=measurement)
        return out

    def _navigation_hint(self, active):
        action = "Right-click to mark a distance" if active else "Right-click a live point to inspect"
        self.setToolTip(f"Wheel to zoom  ·  Left-drag to pan  ·  {action}  ·  Double-click to fit")

    def measure_cursor(self):
        self.pending_point = self.drag = None
        active = self.measure is not None and self.measure.active
        self._navigation_hint(active)
        self.setCursor(Q.CursorShape.CrossCursor if active else Q.CursorShape.OpenHandCursor)
        self.update()

    def wheelEvent(self, e):
        self.pending_point = None
        if self.research:self.research.mark(True)
        mid, old = self.transform(self.width(), self.height())
        offset = np.array(e.position().toTuple()) - mid
        self.zoom = float(np.clip(self.zoom * 1.2**(e.angleDelta().y()/120), .25, 150))
        _, new = self.transform(self.width(), self.height())
        self.centre += offset / old - offset / new
        self.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Q.MouseButton.LeftButton:
            self.fit()

    def mousePressEvent(self, e):
        self.pending_point = self.drag = None
        here = np.array(e.position().toTuple())
        if e.button() == Q.MouseButton.LeftButton:
            if self.research:self.research.mark()
            self.drag = here
            self.setCursor(Q.CursorShape.ClosedHandCursor)
        elif e.button() == Q.MouseButton.RightButton:
            if self.measure is not None and self.measure.active:
                if self.research and len(self.measure.points)==2:
                    mid,scale=self.transform(self.width(),self.height())
                    if self.research.records.start_drag(here,mid+(np.asarray(self.measure.points)-self.centre)*scale):
                        return
                self.pending_point = here
            else:
                self.inspect(here)

    def mouseMoveEvent(self, e):
        here = np.array(e.position().toTuple())
        if self.pending_point is not None and np.abs(here - self.pending_point).sum() > 4:
            self.pending_point = None
        if self.drag is not None:
            self.centre -= (here - self.drag) / self.transform(self.width(), self.height())[1]
            self.drag = here
            self.update()

    def mouseReleaseEvent(self, e):
        if self.research and self.research.records.drag is not None:
            mid,scale=self.transform(self.width(),self.height())
            self.research.records.finish_drag(self.centre+(np.array(e.position().toTuple())-mid)/scale)
        if e.button() == Q.MouseButton.RightButton and self.pending_point is not None:
            if self.measure.active and np.abs(np.array(e.position().toTuple()) - self.pending_point).sum() <= 4:
                mid, scale = self.transform(self.width(), self.height())
                self.measure.add(self.centre + (self.pending_point - mid) / scale)
        self.measure_cursor()

    def inspect(self, at):
        mid, scale = self.transform(self.width(), self.height())
        s = self.visible(self.frame)
        distances = np.linalg.norm(mid + (self.data["xy"][s] - self.centre) * scale - at, axis=1)
        self.selected = None
        text = ""
        if self.show_live and distances.size and distances.min() <= 13:
            i = s.start + int(distances.argmin())
            g = self.selected = self.data["group"][i]
            x, y = self.data["xy"][i]
            speed = np.linalg.norm(self.data["velocity"][g])
            value = f"{speed:.2f} mm/s" if np.isfinite(speed) else "Unavailable"
            text = (f"Track {self.data['ids'][g]}   ·   Frame {self.data['frame'][i]}\n"
                    f"{self.info.get('horizontal', 'X')} {x:.3f} mm    {self.info['axis']} {y:.3f} mm\nNet speed   {value}")
        self.picked.emit(text)
        self.update()
        if self.research:
            if self.selected is not None:
                self.research.inspect_pick(self, C.QPoint(round(at[0]),round(at[1])), self.data["frame"][i])
            else:
                self.research.dismiss_track()
