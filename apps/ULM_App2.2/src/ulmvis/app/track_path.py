"""A single measured trajectory projected over the 3D run viewer."""
from __future__ import annotations

import numpy as np
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPlane
from vtkmodules.vtkFiltersCore import vtkClipPolyData
from vtkmodules.vtkRenderingCore import vtkActor2D, vtkCoordinate, vtkPolyDataMapper2D

from .measurement_overlays import segments


def path_geometry(frames, xyz):
    """Link adjacent observations only. Retain isolated observations as points."""
    joined = np.diff(frames) == 1
    edges = np.flatnonzero(joined)
    shape = segments(len(xyz), ((int(i), int(i + 1)) for i in edges))
    points = shape.GetPoints()
    for i, point in enumerate(xyz):
        points.SetPoint(i, point)
    vertices = vtkCellArray()
    for i in range(len(xyz)):
        if not (i and joined[i-1]) and not (i < len(joined) and joined[i]):
            vertices.InsertNextCell(1)
            vertices.InsertCellPoint(i)
    shape.SetVerts(vertices)
    return shape


class TrackPath:
    """Keep XYZ fixed and let VTK project it at the full viewport resolution."""

    def __init__(self, renderer):
        world = vtkCoordinate()
        world.SetCoordinateSystemToWorld()
        self.mapper = vtkPolyDataMapper2D()
        self.mapper.SetTransformCoordinate(world)
        self.mapper.TransformCoordinateUseDoubleOn()
        self.mapper.ScalarVisibilityOff()
        self.shadow, self.line = vtkActor2D(), vtkActor2D()
        for actor in (self.shadow, self.line):
            actor.SetMapper(self.mapper)
            actor.PickableOff()
            actor.SetVisibility(False)
            renderer.AddViewProp(actor)
        self.shadow.GetProperty().SetColor(.025, .03, .045)
        self.shadow.GetProperty().SetOpacity(.8)
        self.line.GetProperty().SetColor(1., 1., 1.)
        self.shape = None
        self.block = None
        self._planes = (vtkPlane(), vtkPlane())
        self._cuts = (vtkClipPolyData(), vtkClipPolyData())
        for cut, plane in zip(self._cuts, self._planes):
            cut.SetClipFunction(plane)
        self._cuts[1].SetInputConnection(self._cuts[0].GetOutputPort())
        self._clip_count = None

    def set_track(self, block, frames, xyz):
        self.clear()
        if len(frames):
            self.shape = path_geometry(frames, xyz)
            self.block = block
            self._cuts[0].SetInputData(self.shape)

    def clear(self):
        self.line.SetVisibility(False)
        self.shadow.SetVisibility(False)
        self.mapper.RemoveAllInputConnections(0)
        self._cuts[0].RemoveAllInputConnections(0)
        self._clip_count = self.shape = self.block = None

    def update(self, camera, height, *, raw, block, centre=None, half_depth=0.):
        show = self.shape is not None and not raw and (block is None or block == self.block)
        self.line.SetVisibility(show)
        self.shadow.SetVisibility(show)
        if not show:
            return
        # Clip in world space before projecting. In particular, a point behind
        # a perspective camera would otherwise reappear on the opposite side.
        count = 0
        if centre is not None or not camera.GetParallelProjection():
            direction = np.asarray(camera.GetDirectionOfProjection())
            eye = np.asarray(camera.GetPosition())
            near = camera.GetClippingRange()[0]
            if centre is not None:
                depth = (np.asarray(centre) - eye) @ direction
                near = max(near, depth - half_depth)
                self._planes[1].SetNormal(-direction)
                self._planes[1].SetOrigin(eye + (depth + half_depth) * direction)
                count = 2
            else:
                count = 1
            self._planes[0].SetNormal(direction)
            self._planes[0].SetOrigin(eye + near * direction)
        if self._clip_count != count:
            if count:
                self.mapper.SetInputConnection(self._cuts[count-1].GetOutputPort())
            else:
                self.mapper.SetInputData(self.shape)
            self._clip_count = count
        scale = max(1., height / 1080.)
        for actor, width in ((self.shadow, 4.5), (self.line, 2.25)):
            actor.GetProperty().SetLineWidth(width * scale)
            actor.GetProperty().SetPointSize((width + 2.) * scale)
