"""Accumulate mouse deltas and apply one time-based camera update per display frame."""
from __future__ import annotations

import math
import numpy as np


def half_height(camera):
    """Return half the vertical field at the orbit target in world units."""
    if camera.GetParallelProjection():
        return camera.GetParallelScale()
    return camera.GetDistance() * math.tan(math.radians(camera.GetViewAngle() * .5))


class CameraMotion:
    """Keep the entire requested displacement. Damping changes only when it arrives."""

    def __init__(self):
        self.remaining = np.zeros(5, dtype=float)
        self.stop()

    def stop(self):
        self.remaining.fill(0.)
        self.last = None
        self.due = 0.

    @property
    def active(self):
        return self.last is not None

    def add(self, now, *, yaw=0., pitch=0., zoom=0., pan_x=0., pan_y=0.):
        if not self.active:
            # Respond on the first tick, even when the preceding frame was idle.
            self.last = now - 1./60.
            self.due = now
        self.remaining += (yaw, pitch, zoom, pan_x, pan_y)

    def advance(self, camera, now, hz, *, paced=False):
        if not self.active or (not paced and now < self.due):
            return False
        interval = 1. / max(60., min(144., hz))
        dt = max(0., now-self.last)
        self.last = now
        # A scheduled preview already has a display deadline shared with playback.
        self.due = now if paced else max(now + interval*.4, self.due + interval)
        # A short exponential response works equally for high-rate mice and trackpads.
        # Finish below a fraction of a screen pixel, avoiding a long tail of tiny redraws.
        delta = self.remaining * (-math.expm1(-dt/.026))
        self.remaining -= delta
        if (max(abs(self.remaining[:2])) < .002 and max(abs(self.remaining[2:])) < .00002):
            delta += self.remaining
            self.stop()
        yaw, pitch, zoom, px, py = delta
        if yaw or pitch:
            camera.Azimuth(yaw)
            camera.Elevation(pitch)
            camera.OrthogonalizeViewUp()
        if zoom:
            old = half_height(camera)
            scale = max(1.e-8, min(1.e8, old * math.exp(max(-16., min(16., zoom)))))
            if not camera.GetParallelProjection():
                # Move the eye along the view axis. The field angle and orbit
                # target stay fixed, so different depths move by different amounts.
                camera.Dolly(old / scale)
            camera.SetParallelScale(scale)
        if px or py:
            up = np.asarray(camera.GetViewUp())
            right = np.cross(camera.GetDirectionOfProjection(), up)
            shift = 2.*half_height(camera)*(py*up-px*right)
            pos = np.asarray(camera.GetPosition())+shift
            target = np.asarray(camera.GetFocalPoint())+shift
            camera.SetPosition(*pos)
            camera.SetFocalPoint(*target)
        return True
