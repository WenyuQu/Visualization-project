"""Small VTK overlays shared by the interactive viewer and off-screen captures."""
from __future__ import annotations

import math

from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkRenderingCore import (vtkActor2D, vtkPolyDataMapper,
                                         vtkPolyDataMapper2D, vtkTextActor)

from .camera_motion import half_height


def scale_length(height_mm, width_px, height_px):
    """Return a readable 1, 2 or 5 length and its exact projected pixel length."""
    if min(height_mm, width_px, height_px) <= 0 or not math.isfinite(height_mm):
        raise ValueError("The image and physical field must have positive dimensions.")
    target = min(.21 * width_px, .23 * height_px) * height_mm / height_px
    unit = 10. ** math.floor(math.log10(target))
    mm = min((m * unit for m in (1., 2., 5., 10.)), key=lambda x: abs(math.log(x / target)))
    return mm, mm * height_px / height_mm


def scale_label(mm):
    return f"{mm:g} mm" if mm >= 1. else f"{mm * 1000:g} µm"


def segments(n, edges):
    points = vtkPoints()
    points.SetDataTypeToDouble()
    points.SetNumberOfPoints(n)
    lines = vtkCellArray()
    for i,j in edges:
        lines.InsertNextCell(2)
        lines.InsertCellPoint(i)
        lines.InsertCellPoint(j)
    data = vtkPolyData()
    data.SetPoints(points)
    data.SetLines(lines)
    return data


class ScaleBar:
    """Keep the ruler in display pixels. Its length refers to the orbit target."""
    def __init__(self, renderer):
        self.shape = segments(6,[(0,1),(2,3),(4,5)])
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(self.shape)
        self.shadow, self.line = vtkActor2D(), vtkActor2D()
        self.text = vtkTextActor()
        self.actors = (self.shadow,self.line,self.text)
        for actor in (self.shadow,self.line):
            actor.SetMapper(mapper)
        self.shadow.GetProperty().SetColor(.025,.03,.045)
        self.line.GetProperty().SetColor(.96,.98,1.)
        style = self.text.GetTextProperty()
        style.SetFontFamilyToArial()
        style.SetColor(.96,.98,1.)
        style.SetShadow(True)
        style.SetBackgroundColor(.025,.03,.045)
        style.SetBackgroundOpacity(.65)
        style.SetJustificationToLeft()
        style.SetVerticalJustificationToBottom()
        for actor in self.actors:
            actor.PickableOff()
            actor.SetVisibility(False)
            renderer.AddViewProp(actor)
        self.key = None
        self.length = self.pixels = 0.

    def update(self,camera,w,h,enabled):
        height = 2*half_height(camera)
        perspective = not camera.GetParallelProjection()
        key = (w,h,height,perspective,enabled)
        if key == self.key:
            return
        self.key = key
        show = enabled and w>=110 and h>=80 and height>0
        for actor in self.actors:
            actor.SetVisibility(show)
        if not show:
            return
        self.length,self.pixels = scale_length(height,w,h)
        k = max(.75,min(w/1250.,h/780.))
        x,y = round(22*k),round(24*k)
        right = x+self.pixels
        pts = self.shape.GetPoints()
        for i,(u,v) in enumerate(((x,y),(right,y),(x,y-4*k),(x,y+5*k),(right,y-4*k),(right,y+5*k))):
            pts.SetPoint(i,u,v,0.)
        pts.Modified()
        self.shadow.GetProperty().SetLineWidth(max(4.,5*k))
        self.line.GetProperty().SetLineWidth(max(2.,2.5*k))
        self.text.GetTextProperty().SetFontSize(round(17*k))
        self.text.SetDisplayPosition(x,y+round(10*k))
        suffix = " at target plane" if perspective else ""
        if perspective and w<200:
            suffix = "\nat target plane"
        self.text.SetInput(scale_label(self.length)+suffix)
