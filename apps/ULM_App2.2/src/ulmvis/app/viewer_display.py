"""Keep the interactive background on the display adapter when the driver permits it."""
from __future__ import annotations

from weakref import WeakSet


def preview_size(width: int, height: int) -> tuple[int, int]:
    """Fit the bubble texture inside 1080p without enlarging a small viewport."""
    scale = min(1.0, 1920 / width, 1080 / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


class PreviewPacer:
    """Pace live paints by the display period and recent end-to-end render time."""

    def __init__(self):
        self.started = None
        self.cost = 0.
        self.previous = self.older = 0.

    @staticmethod
    def display_period(hz):
        # Qt may report zero before the window has a screen. Leave a little
        # time per update for input, composition and other windows.
        return 1. / (hz if 1. <= hz <= 1000. else 60.)

    def interval(self, hz):
        return max(self.display_period(hz), self.cost / .94)

    def pending(self, now):
        # A hidden or minimised widget can discard a requested paint entirely.
        return self.started is not None and now - self.started < max(.25, 3 * self.cost)

    def begin(self, now, due, hz):
        self.started = now
        step = self.interval(hz)
        # Retain the ideal phase across timer jitter, never queue a missed frame.
        return max(due + step, now + .5 * step)

    def finish(self, now, due):
        if self.started is None:
            return due
        elapsed = now - self.started
        self.started = None
        if elapsed <= 0. or elapsed > max(1., 3 * self.cost):
            return due
        # The first interpolated frame can include a one-off shader or JIT
        # compilation. Require two expensive paints before reducing cadence.
        typical = sorted((self.older, self.previous, elapsed))[1]
        self.older, self.previous = self.previous, elapsed
        self.cost += .5 * (typical - self.cost)
        return max(due, now, now - elapsed + self.cost / .94)


class ViewerDisplay:
    def __init__(self):
        self.texture = self.size = self.device = None
        self.error = None
        self.presented = 0
        self._registered = WeakSet()

    def detach(self):
        """Unregister interop before retiring a material. Keep the last GL image."""
        for device in list(self._registered):
            if device is not self.device:
                device.release_display()
        self._registered.clear()
        if self.device is not None:
            self.device.release_display()
            self.device = None

    def release(self):
        self.detach()
        self.size = self.texture = None

    def present(self, renderer, frame) -> bool:
        if self.error is not None:
            return False
        window = renderer.GetRenderWindow()
        try:
            # VTK creates its context during the first render on some platforms.
            if not window.GetInitialized():
                return False
            from vtkmodules.vtkCommonCore import VTK_UNSIGNED_CHAR
            from vtkmodules.vtkCommonDataModel import vtkImageData
            from vtkmodules.vtkRenderingCore import vtkTexture

            window.MakeCurrent()
            if not window.IsCurrent():
                return False
            h, w = frame.shape[:2]
            if self.size != (w, h):
                self.detach()
            # Each Standard renderer owns its registered source texture. Reuse
            # the registration while that renderer is resident. Lite detaches
            # before eviction, and weak references cannot keep an engine alive.
            if self.device is not frame.device:
                self.device = frame.device
                self._registered.add(frame.device)
            if self.texture is None or self.size != (w, h):
                image = vtkImageData()
                image.SetDimensions(w, h, 1)
                image.AllocateScalars(VTK_UNSIGNED_CHAR, 4)
                image.GetPointData().GetScalars().Fill(0)
                texture = vtkTexture()
                # Match VTK's textured-background sampler before loading. A later
                # sampler change would reload the empty allocation on the first draw.
                texture.InterpolateOn()
                texture.RepeatOff()
                texture.SetColorModeToDirectScalars()
                texture.SetInputData(image)
                self.texture, self.size = texture, (w, h)
            if renderer.GetBackgroundTexture() is not self.texture:
                renderer.SetBackgroundTexture(self.texture)
            obj = self.texture.GetTextureObject()
            if obj is None or not obj.GetHandle():
                self.texture.Load(renderer)
                self.texture.PostRender(renderer)
                obj = self.texture.GetTextureObject()
            if obj is None or (obj.GetWidth(), obj.GetHeight()) != (w, h):
                raise RuntimeError("VTK could not allocate a full-size display texture")
            frame.present(obj.GetHandle())
            self.presented += 1
            return True
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            # The CPU transfer uses the very same rendered pixels, including all history.
            self.error = str(exc)
            self.release()
            return False
