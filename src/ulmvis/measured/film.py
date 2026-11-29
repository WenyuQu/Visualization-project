"""Export film: one MP4 shot that turns once around the whole data, then zooms into the close-up.

The two ends are the rat-brain viewer's own views (``Dataset.home``): *Full view (side)* and
*Gold/blue close-up*. 1920 x 1080, 30 fps, 15 s:

* 0-9 s: one full turn (360°) around the full view's vertical axis, through the data's centre;
* 9-13 s: zoom from the full view into the close-up (centre and orientation blended, field of view
  shrinking geometrically);
* 13-15 s: hold on the close-up.

The bubbles keep playing at the viewer's playback rate (acquired seconds per real second), from the
time shown when the export starts. Its depth slice is not applied in the film.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np

FPS, SECONDS, SIZE = 30, 15., (1920, 1080)
TURN_END, ZOOM_END = 9., 13.


@dataclass
class Shot:
    center: np.ndarray
    axes: np.ndarray  # rows: right, up, towards the viewer (the rat-brain viewer's Camera)
    height: float     # field height in mm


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


def shot(t: float, full: Shot, detail: Shot) -> Shot:
    """Camera at film time t (s)."""
    if t <= TURN_END:
        turn = rotation(full.axes[1], 2*np.pi*smoothstep(t/TURN_END))
        return Shot(np.asarray(full.center, float), np.asarray(full.axes, float)@turn.T, float(full.height))
    s = smoothstep((t-TURN_END)/(ZOOM_END-TURN_END))
    center = (1-s)*np.asarray(full.center, float)+s*np.asarray(detail.center, float)
    height = float(full.height**(1-s)*detail.height**s)
    return Shot(center, blend_axes(np.asarray(full.axes, float), np.asarray(detail.axes, float), s), height)


def frame_times() -> np.ndarray:
    return np.arange(int(round(FPS*SECONDS)))/FPS
