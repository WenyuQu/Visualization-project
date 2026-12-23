"""Use the open recording, camera and bookmarks for both preview and export."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from PySide6 import QtGui as G

from .bookmark_store import camera_view
from .measurement_overlays import scale_label, scale_length
from .tour_search import AUTO, Search, automatic
from .view_bookmarks import capture
from ulmvis.measured import film
from ulmvis.measured.styles import camera_axes
from ulmvis.measured.view_presets import viewer_home

ASPECT = 16/9


@dataclass
class Pose:
    center: np.ndarray
    axes: np.ndarray
    height: float
    slab: float = 0.
    focus: np.ndarray | None = None
    focus_strength: float = 1.
    transition_depth: float | None = None
    # Automatic shots focus on a target even without a user-picked point.
    macro_depth: float = 1.

    @classmethod
    def of(cls, shot):
        return cls(np.asarray(shot.center, float), np.asarray(shot.axes, float),
                   float(shot.height), float(shot.slab or 0.))

    def depth(self):
        if self.transition_depth is not None:
            return self.transition_depth
        if self.focus is None:
            return 0.
        return float((self.focus - self.center) @ self.axes[2])

    def orbit(self, degrees):
        matrix = film.rotation(self.axes[1], math.radians(degrees))
        return replace(self, axes=self.axes @ matrix.T)


@dataclass(frozen=True)
class Plan:
    mode: str = "auto"
    first: str = "Full view (side)"
    last: str = AUTO
    times: tuple = (9., 4., 2.)
    angle: int = 60
    start: int = film.DEFAULT_START_FRAME
    start_file: int = 0
    rate: float = film.DEFAULT_PLAYBACK_RATE
    look: str = "beads"
    colour: str = "direction"
    ruler: bool = False
    full_depth: bool = False
    fps: int = film.FPS
    size: tuple = film.SIZE
    quality: int = film.QUALITY

    @property
    def length(self):
        return sum(self.times)

    @property
    def count(self):
        return max(1, round(self.length * self.fps))

    @property
    def stages(self):
        labels = {"move": ("Hold", "Move", "Hold"), "auto": ("Orbit", "Move", "Hold"),
                  "fixed": ("Fixed view",), "orbit": ("Orbit",)}
        return [(name, t) for name, t in zip(labels[self.mode], self.times) if t > 0]

    def sample(self, t):
        return max(0, min(self.count-1, round(t * self.fps))) / self.fps


def pose_from_view(view, slab=0.):
    focus = np.array(view["focus"]) if view["focus"] is not None else None
    return Pose(np.asarray(view["target"]), camera_axes(view["position"], view["target"], view["up"]),
                view["height_mm"], slab, focus, macro_depth=float(focus is not None))


def starting_frame(length):
    """Frame numbers in the UI are one-based and local to the selected file."""
    return min(film.DEFAULT_START_FRAME, max(1, int(length)))


class Scene:
    def __init__(self, viewer):
        self.viewer = viewer
        self.name = viewer.run_name
        self.data = viewer.data
        self.styles = viewer.styles
        self.ordered = bool(viewer.ordered)
        self.timeline = "File order" if self.ordered else "Frame overlay"
        self.initial_file = viewer.last_block if self.ordered else 0
        self.light = viewer.light
        self.frames = self.data.frames(self.ordered)
        self.corners = self.data.data.corners
        self.vessels = bool(viewer.vessel_box.isChecked() and viewer.vessel_mesh.n_cells)
        self.opacity = float(viewer.vessel_actor.prop.opacity)
        self.surface = None
        self.search = Search(self)
        self.issue = ""
        slab = viewer.slab_depth if viewer.depth_slice else 0.
        self.views = {"Current view": pose_from_view(capture(viewer), slab)}
        for label, mode in (("Full view (side)", "side"), ("Full view (front)", "front"),
                            ("Gold/blue close-up", "detail")):
            self.views[label] = Pose.of(viewer_home(self.data.data, mode, ASPECT))
        try:
            for item in viewer.bookmarks.store.views():
                try:
                    view = camera_view(item["view"])
                except ValueError:
                    self.issue = "One saved camera could not be read."
                    continue
                self.views["Bookmark · " + item["name"]] = pose_from_view(view, slab)
        except (ValueError, OSError) as exc:
            self.issue = str(exc)

    def close(self):
        for future, _ in self.search.pending.values():
            future.cancel()
        if self.surface is not None:
            self.surface.close()
            self.surface = None

    def local_frames(self, block):
        return self.data.file_frames(block) if self.ordered else self.frames

    def start_position(self, p):
        local = max(1, min(p.start, self.local_frames(p.start_file)))
        return self.data.position(p.start_file, local) if self.ordered else local

    def start_time(self, p):
        return self.data.clock(self.start_position(p), 0., self.ordered)

    def clock(self, p, t):
        if t == 0. or p.rate == 0.:
            return self.start_position(p), 0.
        elapsed = self.start_time(p) + t*p.rate
        where = self.data.from_seconds(elapsed, self.ordered)
        # Round off floating point noise at file boundaries before selecting a frame.
        if abs(where-round(where)) < 1.e-8:
            where = round(where)
        if not self.ordered and where >= self.frames + 1:
            where = 1.
        index = max(1, min(self.frames, int(where)))
        phase = 0. if self.data.interval(index, self.ordered)[1] else max(0., min(where-index, .999999))
        return index, phase

    def frame_label(self, index):
        block, local = self.data.locate(index, self.ordered)
        if self.ordered:
            return f"File {block+1}  ·  Frame {local} / {self.local_frames(block)}"
        return f"Frame {local} / {self.frames}"

    def view(self, p, key):
        if automatic(key):
            return Pose.of(self.search.target(p,key))
        if p.look=="spectral" and key in ("Full view (side)", "Full view (front)"):
            mode = "side" if key == "Full view (side)" else "front"
            return Pose.of(self.viewer._view_shot(mode, ASPECT, turn=p.mode in ("orbit","auto"), look=p.look))
        return self.views[key]

    def between(self, a, b, u, automatic=False):
        if u<=0.: return a
        if u>=1.: return b
        # Use the same smooth aim and depth transition as the original automatic tour.
        if automatic:
            return Pose.of(film.shot(film.TURN_END+u*(film.ZOOM_END-film.TURN_END),a,b,self.corners))
        f = film.smoothstep(u)
        center = (1-f)*a.center+f*b.center
        axes = film.blend_axes(a.axes,b.axes,f)
        height = a.height**(1-f)*b.height**f
        depth = (1-f)*a.depth()+f*b.depth()
        focus = center+depth*axes[2] if a.focus is not None or b.focus is not None else None
        slab = 0.
        if a.slab or b.slab:
            extent = float(np.max(np.abs((self.corners-center)@axes[2]-depth)))+.001
            slab = (a.slab or extent)**(1-f)*(b.slab or extent)**f
        return Pose(center,axes,height,slab,focus)

    @staticmethod
    def _macro_focus(pose, a, b, u):
        """Keep the cutaway on a real endpoint, never a guessed point between vessels."""
        if u <= 0. or u >= 1.:
            return pose
        f = film.smoothstep(u)
        # Ease the lens independently of the local cutaway. A move between two
        # selected vessels should keep its depth of field as the anchor changes.
        pose = replace(pose, macro_depth=(1.-f)*a.macro_depth + f*b.macro_depth)
        if a.focus is None and b.focus is None:
            return pose
        depth = (1.-f)*a.depth() + f*b.depth()
        if a.focus is None:
            point, strength = b.focus, f
        elif b.focus is None:
            point, strength = a.focus, 1.-f
        elif np.allclose(a.focus, b.focus):
            point, strength = a.focus, 1.
            depth = float((point-pose.center) @ pose.axes[2])
        else:
            # Fade out before switching anchors so no unrelated branch flashes into view.
            point = a.focus if u < .5 else b.focus
            strength = film.smoothstep(abs(2.*u-1.))
        return replace(pose, focus=point, focus_strength=strength, transition_depth=depth)

    def pose(self,p,t):
        a = self.view(p,p.first)
        if p.mode=="fixed":
            result=a
        elif p.mode=="orbit":
            # Include the requested final angle on the last encoded frame.
            u = min(1.,max(0.,t/max(1./p.fps,(p.count-1)/p.fps)))
            result=a.orbit(p.angle*film.smoothstep(u))
        else:
            first,move,hold=p.times
            auto=p.mode=="auto"
            if t<first:
                result=a.orbit(360.*film.smoothstep(t/first)) if auto else a
            else:
                b=self.view(p,p.last)
                length=move if hold else max(1./p.fps,(p.count-1)/p.fps-first)
                u = (t-first)/length
                result=self.between(a,b,u,auto and automatic(p.last))
                if p.look == "macro":
                    result = self._macro_focus(result, a, b, u)
        return replace(result,slab=0.) if p.full_depth else result

    def draw(self,p,t,size):
        return self.render_pose(p,t,size,self.pose(p,t))

    def render_pose(self,p,t,size,v, *, flow_orthographic=False):
        from renderer import Camera
        w,h=size
        index,phase=self.clock(p,t)
        center=v.center if p.look=="spectral" else v.center+v.depth()*v.axes[2]
        # Scientific stills follow the live ruler. Film plans keep Flow perspective.
        perspective = p.look == "spectral" and not flow_orthographic
        camera=Camera(center,v.axes,v.height,v.slab,flow_orthographic=flow_orthographic)
        if p.look == "macro":
            camera.macro_depth = v.macro_depth
            if v.focus is not None:
                camera.focus_point = tuple(v.focus)
                camera.focus_strength = v.focus_strength
        rgb,count=self.styles.draw(camera,index,phase,self.ordered,w,h,p.look,self.light,colour=p.colour)
        if not isinstance(rgb,np.ndarray):
            rgb=rgb.pixels()
        if self.vessels:
            if self.surface is None:
                from .film_surface import FilmSurface
                self.surface = FilmSurface(self.viewer, size, self.opacity)
            rgb = self.surface.compose(rgb, v, center, perspective)
        rgb=np.ascontiguousarray(rgb,dtype=np.uint8)
        image=G.QImage(rgb.data,w,h,rgb.strides[0],G.QImage.Format.Format_RGB888).copy()
        if p.ruler:
            self.scale(image,v.height,perspective)
        return image,index,count,v

    @staticmethod
    def scale(image,height,perspective):
        w,h=image.width(),image.height()
        mm,length=scale_length(height,w,h)
        unit=max(1.,h/540)
        pen=G.QPainter(image)
        pen.setRenderHint(G.QPainter.RenderHint.Antialiasing)
        font=G.QFont("Segoe UI")
        font.setPixelSize(round(15*unit))
        pen.setFont(font)
        text=scale_label(mm)+(" at target plane" if perspective else "")
        x,y=round(20*unit),h-round(20*unit)
        for col,thick in (("#17141f",5),("#ffffff",2)):
            pen.setPen(G.QPen(G.QColor(col),thick*unit))
            pen.drawLine(x,y,x+round(length),y)
            for at in (x,x+round(length)):
                pen.drawLine(at,y-round(4*unit),at,y+round(3*unit))
        for dx,dy,col in ((1,1,"#070713"),(0,0,"#ffffff")):
            pen.setPen(G.QColor(col))
            pen.drawText(x+dx,y-round(8*unit)+dy,text)
        pen.end()


def rgb_array(image):
    image=image.convertToFormat(G.QImage.Format.Format_RGB888)
    return np.frombuffer(bytes(image.constBits()),np.uint8).reshape(image.height(),image.bytesPerLine())[:,:image.width()*3].reshape(image.height(),image.width(),3)
