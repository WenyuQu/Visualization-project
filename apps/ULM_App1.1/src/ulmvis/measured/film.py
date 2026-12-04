"""Export film: one MP4 shot that turns once around the whole data, then zooms into the close-up.

The wide shot uses the viewer's full side view. The close-up looks along a thin slice containing a
continuous vessel segment selected from the measured positions. Resolution, frame rate and quality
are chosen when exporting (defaults 1080p, 30 fps, 8).

* 0-9 s: one full turn (360°) around the full view's vertical axis, through the data's centre;
* 9-13 s: zoom from the full view into the close-up (centre and orientation blended, field of view
  and focal depth shrinking geometrically);
* 13-15 s: hold on the close-up.

The bubbles start at the time shown in the viewer. Film playback defaults to 0.05× acquisition
speed and can be changed in the export dialog.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np

FPS, SECONDS, SIZE, QUALITY = 30, 15., (1920, 1080), 8  # defaults
DEFAULT_PLAYBACK_RATE = 0.05  # acquisition seconds per second of film
RESOLUTIONS = (("720p", (1280, 720)), ("1080p", (1920, 1080)), ("1440p", (2560, 1440)), ("4K", (3840, 2160)))
FPS_RANGE = (15, 60)
QUALITY_RANGE = (1, 10)  # imageio-ffmpeg quality: 10 is best, larger files
TURN_END, ZOOM_END = 9., 13.


@dataclass
class Shot:
    center: np.ndarray
    axes: np.ndarray  # rows: right, up, towards the viewer (the rat-brain viewer's Camera)
    height: float     # field height in mm
    slab: float = 0.  # focal half-depth in mm; zero shows the entire depth


def smoothstep(x: float) -> float:
    x = float(np.clip(x, 0., 1.))
    return x*x*(3.-2.*x)


def rotation(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, float)/np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3)+s*k+(1-c)*k@k


def blend_axes(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Shortest rotation from orientation a to b (rows right, up, towards), a fraction t of the way."""
    from scipy.spatial.transform import Rotation, Slerp
    turn = Slerp([0., 1.], Rotation.from_matrix(np.stack([a.T, b.T])))
    return turn([t]).as_matrix()[0].T


def shot(t: float, full: Shot, detail: Shot, corners=None) -> Shot:
    """Camera at film time t (s)."""
    if t <= TURN_END:
        turn = rotation(full.axes[1], 2*np.pi*smoothstep(t/TURN_END))
        return Shot(np.asarray(full.center, float), np.asarray(full.axes, float)@turn.T, float(full.height))
    if t >= ZOOM_END:
        return detail
    progress = (t-TURN_END)/(ZOOM_END-TURN_END)
    s = smoothstep(progress)
    # Acquire the target before the depth slice becomes thin.
    aim = smoothstep(1.22*progress) if detail.slab > 0. else s
    center = (1-aim)*np.asarray(full.center, float)+aim*np.asarray(detail.center, float)
    height = float(full.height**(1-s)*detail.height**s)
    axes = blend_axes(np.asarray(full.axes, float), np.asarray(detail.axes, float), s)
    slab = 0.
    if detail.slab > 0.:
        # Start with the full depth at the moving camera so the first zoom frame has no depth cut.
        extent = full.height if corners is None else np.max(np.abs((corners-center)@axes[2]))+.001
        extent = max(float(extent), detail.slab)
        offset = abs((np.asarray(detail.center)-center)@axes[2])
        slab = extent*(detail.slab/extent)**s+s*offset
    return Shot(center, axes, height, slab)


def frame_times(fps: int = FPS) -> np.ndarray:
    if not FPS_RANGE[0] <= fps <= FPS_RANGE[1]:
        raise ValueError(f"Frame rate must be {FPS_RANGE[0]}-{FPS_RANGE[1]} fps")
    return np.arange(int(round(fps*SECONDS)))/fps
