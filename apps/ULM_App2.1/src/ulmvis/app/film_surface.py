"""Composite the open run's optional vessel mesh in the film camera."""
import numpy as np


class FilmSurface:
    def __init__(self, viewer, size, opacity):
        import pyvista as pv
        from vtkmodules.vtkCommonDataModel import vtkPlane, vtkPlaneCollection
        from vtkmodules.vtkRenderingCore import vtkTexture, vtkWindowToImageFilter
        from ulmvis.rendering.fittedflow_look import add_release_lights

        self.viewer = viewer
        self.off = pv.Plotter(off_screen=True, window_size=size, lighting="none")
        try:
            add_release_lights(self.off)
            self.actor = self.off.add_mesh(
                viewer.vessel_mesh, color="#9fb3c8", opacity=opacity, smooth_shading=True,
                ambient=.35, diffuse=.75/3.9, specular=.1/3.9, reset_camera=False)
            self.planes = vtkPlaneCollection()
            self.planes.AddItem(vtkPlane())
            self.planes.AddItem(vtkPlane())
            self.texture = vtkTexture()
            self.texture.InterpolateOff()
            self.off.renderer.SetBackgroundTexture(self.texture)
            self.off.renderer.TexturedBackgroundOn()
            self.window = self.off.ren_win
            self.window.SetOffScreenRendering(1)
            self.grab = vtkWindowToImageFilter()
            self.grab.SetInput(self.window)
            self.grab.SetInputBufferTypeToRGB()
            self.grab.ReadFrontBufferOff()
            self.grab.ShouldRerenderOff()
        except Exception:
            self.close()
            raise

    def compose(self, rgb, pose, slice_center, perspective):
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from .run_viewer import apply_camera

        h, w = rgb.shape[:2]
        if self.window.GetSize() != (w, h):
            self.window.SetSize(w, h)
        camera = self.off.camera
        distance = 1.1 * np.linalg.norm(self.viewer.data.data.corners-pose.center, axis=1).max()
        apply_camera(camera, pose, perspective=perspective, parallel_distance=max(1., float(distance)))
        if pose.slab:
            for sign, plane in zip((1., -1.), self.planes):
                normal = sign * pose.axes[2]
                plane.SetNormal(*normal)
                plane.SetOrigin(*(slice_center-pose.slab*normal))
            self.actor.mapper.SetClippingPlanes(self.planes)
        else:
            self.actor.mapper.RemoveAllClippingPlanes()
        if perspective:
            self.viewer._set_perspective_clip(camera)
        else:
            self.off.renderer.ResetCameraClippingRange()
        self.viewer._set_background(self.off.renderer, rgb, self.texture)
        self.window.Render()
        self.grab.Modified()
        self.grab.Update()
        image = self.grab.GetOutput()
        if image.GetDimensions()[:2] != (w, h):
            raise RuntimeError("The vessel layer has a different size from the film frame.")
        # Copy before VTK reuses the readback buffer. Its first row is the bottom row.
        pixels = vtk_to_numpy(image.GetPointData().GetScalars()).reshape(h, w, -1)
        return np.ascontiguousarray(pixels[::-1, :, :3])

    def close(self):
        self.off.close()
