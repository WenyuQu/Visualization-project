"""Keep the interactive background on the display adapter when the driver permits it."""
from __future__ import annotations


class ViewerDisplay:
    def __init__(self):
        self.texture = self.size = self.device = None
        self.error = None
        self.presented = 0

    def release(self):
        if self.device is not None:
            self.device.release_display()
        self.device = self.size = self.texture = None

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
            if self.device is not frame.device or self.size != (w, h):
                self.release()
                self.device = frame.device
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
