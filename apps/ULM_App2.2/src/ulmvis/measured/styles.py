"""The rat-brain viewer's styles, drawn by its own renderer (rendering/rat_brain_viewer/app).

Its ``Renderer.draw`` paints one picture per frame from the run's playback cache (written by its
``selection.prepare_selection`` in the *Measured bubbles* stage). The run viewer shows that picture
behind Wenyu's vessels. Works for every selection its preparation accepts.
Same steps as its ``viewer.Worker.run``: the file (or the overlay), its ``motion.between_frames`` for the
step between two frames, then ``Renderer.draw``. The camera stores the centre, axes (right, up,
towards the viewer), field height at the target in mm and an optional depth slice. Flow (spectral)
uses perspective outside the ruler. All five styles measure in parallel projection.
Needs numba and opencv-python-headless (``pip install -e ".[viewer]"``). On Windows, Original soft
light uses the bundled Direct3D layer renderer for its 48-frame history. The original compositor
and CPU renderer provide fallbacks.
"""
from __future__ import annotations
from copy import copy
from functools import partial
from pathlib import Path

import numpy as np

# The Style menu: (label, look). The first entry is the default.
LOOKS = (("Side lighting", "studio"), ("Clear", "clear"), ("Vessels", "clean"),
         ("Cinematic", "macro"), ("Flow", "spectral"))
# Microbubble close-up and Original soft light left the menu. The renderer keeps
# them, and projects saved with either open in Clear.
RETIRED_LOOKS = ("beads", "soft")
# Branch grouping is an option within Flow direction. The renderer and film
# plans still use "branch" to distinguish grouped frames in their caches.
COLOURS = (("Flow direction", "direction"), ("Track speed", "speed"))


def current_look(look):
    """The menu entry for a saved style, including one no longer in the menu."""
    return "clear" if look in RETIRED_LOOKS else look


DEPTH_SLICE_MM = .76  # viewer.toggle_slab: positions within 0.76 mm on either side of the focus


def viewer_app() -> Path:
    for parent in Path(__file__).resolve().parents:
        folder = parent/"rendering"/"rat_brain_viewer"/"app"
        if (folder/"renderer.py").is_file():
            return folder
    raise FileNotFoundError("rendering/rat_brain_viewer/app not found: install the project from a checkout (pip install -e .)")


def camera_axes(position, focal_point, view_up) -> np.ndarray:
    """PyVista camera -> its Camera.axes rows: right, up, towards the viewer (as in Dataset.home)."""
    toward = np.asarray(position, float)-np.asarray(focal_point, float)
    toward /= np.linalg.norm(toward)
    up = np.asarray(view_up, float)
    up = up-toward*(up@toward)
    up /= np.linalg.norm(up)
    right = np.cross(up, toward)
    return np.stack([right, up, toward])


class RatStyles:
    """Its Renderer on the data already loaded by ``RatPlayback`` (same Dataset and AcquisitionSequence)."""

    def __init__(self, playback):
        from renderer import Camera, Renderer
        from style_session import StyleSession
        self.session = StyleSession()
        self._camera = Camera
        self.playback = playback
        self.renderer = Renderer(playback.data)
        self.pick_frame = None
        self.palette = self.pending = None
        self._original = self._tinted = None

        self.vector=self.axis_labels=self._axis_source=self._axis_copy=None

    def set_direction(self,vector):
        from ulmvis.app.directions import directional_labels
        labels=directional_labels(self.playback.data.rows,vector) if vector is not None else None
        self.vector,self.axis_labels=vector,labels
        self.palette=self.pending=self._original=self._tinted=self._axis_source=self._axis_copy=None

    def paint_axis(self,rows):
        coloured=rows.copy()
        coloured["hue"]=self.axis_labels[rows["uid"]]
        return coloured

    def axis_source(self,source):
        if self.axis_labels is None:return source
        if self._axis_source is not source:
            tinted=copy(source)
            tinted.rows=self.paint_axis(source.rows)
            self._axis_source,self._axis_copy=source,tinted
        return self._axis_copy

    def branch_palette(self):
        """Resolve the palette once for the entire selection, even in File order."""
        if self.palette is None:
            from branch_colours import build
            self.palette = self.pending.result() if self.pending else build(self.axis_source(self.playback.data))
            self.pending = None
        return self.palette

    def _coloured_source(self, source, heads, palette):
        # The six original renderers read the packed hue directly. Keep the
        # original observations for inspection, measurements and speed estimates.
        if source is not self._original:
            tinted = copy(source)
            tinted.rows = palette.paint(source.rows)
            tinted.rows.flags.writeable = source.rows.flags.writeable
            self._original, self._tinted = source, tinted
        if heads is not None:
            heads = heads._replace(rows=palette.paint(heads.rows))
        return self._tinted, heads

    @property
    def device_label(self) -> str:
        return self.renderer.device_label

    def camera(self, position, focal_point, view_up, height: float, slab: float):
        return self._camera(np.asarray(focal_point, float), camera_axes(position, focal_point, view_up),
                            float(height), float(slab))

    def draw(self, cam, position: int, phase: float, ordered: bool, w: int, h: int, look: str,
             light: str = "left", navigating: bool = False, colour: str = "speed", *, remember_frame: bool = False, direct: bool = False, viewport=None):
        """As its viewer.Worker.run: the file (or the overlay), its between_frames, then Renderer.draw.
        Returns (rgb h x w x 3, count)."""
        source = self.playback.source(position, ordered)
        _, local = self.playback.sequence.locate(position, ordered)
        heads = self.playback._between(source, local, phase)
        if self.axis_labels is not None and colour in ("branch","direction"):
            source=self.axis_source(source)
            if heads is not None:heads=heads._replace(rows=self.paint_axis(heads.rows))
        labels = None
        if colour == "branch":
            palette = self.branch_palette()
            if look == "macro":
                labels = palette.labels
            elif palette.assigned:
                source, heads = self._coloured_source(source, heads, palette)
        self.renderer.use_source(source)
        with self.session.bind():
            rgb, count = self.renderer.draw(cam, local, w, h, look, light, navigating=navigating,
                                            colour="direction" if colour == "branch" else colour,
                                            heads=heads, direct=direct, branch_labels=labels)
        if remember_frame:
            from picking import pick_displayed
            # Bind the displayed image and interpolated heads together, including during playback.
            self.pick_frame = partial(pick_displayed, source, cam, local, rgb, look=look, table=self.renderer.support,
                                      colour=colour, heads=heads, viewport=viewport)
        return rgb, count

    @staticmethod
    def capture_pick(pick):
        """Freeze the pressed frame before playback or the camera can replace its texture."""
        if pick is None:
            return None
        image = pick.args[3]
        if isinstance(image, np.ndarray):
            return pick
        return partial(pick.func, *pick.args[:3], image.pixels(), **pick.keywords)
