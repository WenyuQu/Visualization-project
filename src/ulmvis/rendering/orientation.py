"""Optional world-space references and cameras, excluded from fixed comparisons."""
import numpy as np


class SpatialAids:
    def __init__(self, scene):
        self.scene = scene
        self.actors = {}
        self.axes_enabled = self.box_enabled = self.roi_enabled = self.marker_enabled = False

    def update(self, *, axes=None, box=None, roi=None, marker=None):
        import pyvista as pv
        pl = self.scene.plotter
        if axes is not None:
            self.axes_enabled = bool(axes)
            pl.add_axes(interactive=False) if axes else pl.hide_axes()
        for name, value in (("box",box),("roi",roi),("marker",marker)):
            if value is not None:
                setattr(self,name+"_enabled",bool(value))
        for name, actor in self.actors.items():
            pl.remove_actor(actor,render=False)
        self.actors.clear()
        if self.box_enabled:
            xyz=self.scene.reference_xyz
            bounds=np.column_stack((xyz.min(axis=0),xyz.max(axis=0))).ravel()
            self.actors["box"]=pl.add_mesh(pv.Box(bounds=bounds).outline(),color="#596575",line_width=1,lighting=False,reset_camera=False,name="r3_cloud_extent")
        if self.roi_enabled:
            bounds=np.asarray(self.scene.depth_controller.parameters.focus_roi).ravel()
            self.actors["roi"]=pl.add_mesh(pv.Box(bounds=bounds).outline(),color="#eeeeee",line_width=1.5,lighting=False,reset_camera=False,name="r3_focus_box")
        if self.marker_enabled:
            centre=self.scene.plotter.camera.focal_point
            radius=.012*np.linalg.norm(np.ptp(self.scene.reference_xyz,axis=0))
            self.actors["marker"]=pl.add_mesh(pv.Sphere(radius=radius,center=centre,theta_resolution=12,phi_resolution=12),color="white",style="wireframe",reset_camera=False,name="r3_focal_marker")

    def clipping(self):
        c=self.scene.plotter.camera
        direction=np.asarray(c.focal_point)-c.position
        direction/=np.linalg.norm(direction)
        d=(self.scene.reference_xyz-np.asarray(c.position))@direction
        margin=max(.1,.1*np.ptp(d))
        c.clipping_range=(max(.001,float(d.min()-margin)),max(.01,float(d.max()+margin)))

    def preset(self, name):
        if name=="Reset":
            self.scene.restore_camera(self.scene.view)
        else:
            c=self.scene.plotter.camera
            direction,up={"Front":((0,-1,0),(0,0,1)),"Side":((1,0,0),(0,0,1)),"Top":((0,0,1),(0,1,0))}[name]
            distance=np.linalg.norm(np.asarray(c.position)-c.focal_point)
            c.position=np.asarray(c.focal_point)+distance*np.asarray(direction)
            c.up=up
            self.clipping()
            self.scene.refresh_camera(force=True)
        self.update()

    def perspective(self, enabled):
        c=self.scene.plotter.camera
        distance=np.linalg.norm(np.asarray(c.position)-c.focal_point)
        if enabled:
            c.view_angle=float(np.degrees(2*np.arctan(c.parallel_scale/distance)))
        else:
            c.parallel_scale=distance*np.tan(np.radians(c.view_angle/2))
        c.parallel_projection=not enabled
        self.clipping()
        self.scene.refresh_camera(force=True)

    def focus_roi(self):
        c=self.scene.plotter.camera
        roi=np.asarray(self.scene.depth_controller.parameters.focus_roi)
        centre=roi.mean(axis=1)
        backward=np.asarray(c.position)-c.focal_point
        backward/=np.linalg.norm(backward)
        span=np.linalg.norm(roi[:,1]-roi[:,0])
        c.focal_point=centre
        c.position=centre+backward*max(2*span,2.)
        c.parallel_scale=.60*span
        if not c.parallel_projection:
            c.view_angle=float(np.degrees(2*np.arctan(c.parallel_scale/max(2*span,2.))))
        self.clipping()
        self.scene.refresh_camera(force=True)
        self.update()
