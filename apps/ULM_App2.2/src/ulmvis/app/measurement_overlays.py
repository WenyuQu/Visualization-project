"""Small VTK overlays shared by the interactive viewer and off-screen captures."""
from __future__ import annotations

import math

# Register the text renderer before vtkTextActor.GetSize, even without PyVista.
import vtkmodules.vtkRenderingFreeType  # noqa: F401
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkRenderingCore import (vtkActor2D, vtkPolyDataMapper,
                                         vtkPolyDataMapper2D, vtkTextActor)

from .camera_motion import half_height


def view_plane(camera):
    """Return the normal and signed offset of the plane used by the scale bar."""
    normal = camera.GetDirectionOfProjection()
    offset = sum(a*b for a, b in zip(normal, camera.GetFocalPoint()))
    return (*normal, offset)


def on_same_plane(first, current):
    """Ignore round-off from an in-plane pan, camera dolly or resize."""
    return first is not None and all(math.isclose(a, b, abs_tol=1.e-8, rel_tol=1.e-12)
                                     for a, b in zip(first, current))


def view_pixel(renderer, point):
    """Project a fixed marker to the top-down device coordinates used by the ruler."""
    camera = renderer.GetActiveCamera()
    if not camera.GetParallelProjection():
        eye = camera.GetPosition()
        if sum((x-e)*d for x, e, d in zip(point, eye, camera.GetDirectionOfProjection())) <= 0:
            return None
    ox, oy = renderer.GetOrigin()
    height = renderer.GetSize()[1]
    renderer.SetWorldPoint(*point, 1.)
    renderer.WorldToDisplay()
    x, y, _ = renderer.GetDisplayPoint()
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x-ox, height-(y-oy)


def point_on_view_plane(renderer, x, y):
    """Unproject a top-down device pixel at the target depth, independent of scene geometry."""
    camera = renderer.GetActiveCamera()
    ox, oy = renderer.GetOrigin()
    _, height = renderer.GetSize()
    renderer.SetWorldPoint(*camera.GetFocalPoint(), 1.)
    renderer.WorldToDisplay()
    depth = renderer.GetDisplayPoint()[2]
    renderer.SetDisplayPoint(ox+x, oy+height-y, depth)
    renderer.DisplayToWorld()
    *xyz, weight = renderer.GetWorldPoint()
    if not weight or not all(math.isfinite(v) for v in (*xyz, weight)):
        raise ValueError("The camera cannot resolve the view plane at this zoom.")
    return tuple(v / weight for v in xyz)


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


def distance_caption(points, preferred, half_width, half_height, width, height, gap):
    """Keep the text rectangle clear of the line and prefer the side with room."""
    (ax, ay), (bx, by) = points
    mx, my = (ax+bx)/2, (ay+by)/2
    dx, dy = preferred[0]-mx, preferred[1]-my
    length = math.hypot(dx, dy)
    nx, ny = (dx/length, dy/length) if length else (0., -1.)
    offset = max(length, abs(nx)*half_width + abs(ny)*half_height + gap)

    def candidate(side):
        x = max(half_width, min(width-half_width, mx+side*nx*offset))
        y = max(half_height, min(height-half_height, my+side*ny*offset))
        clearance = side * ((x-mx)*nx + (y-my)*ny)
        return clearance, x, y

    first, second = candidate(1), candidate(-1)
    return (second if second[0] > first[0]+.5 else first)[1:]


class DistanceOverlay:
    """Project fixed world endpoints on each camera change, including perspective views."""

    sides = 28

    def __init__(self, renderer):
        self.renderer = renderer
        self.key = None
        self.pixels = ()
        edges = [(0, 1)]
        for start in (2, 2 + self.sides):
            edges.extend((start + i, start + (i + 1) % self.sides) for i in range(self.sides))
        self.shape = segments(2 + 2*self.sides, edges)
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(self.shape)
        self.shadow, self.line = vtkActor2D(), vtkActor2D()
        for actor in (self.shadow, self.line):
            actor.SetMapper(mapper)
        self.shadow.GetProperty().SetColor(.025, .07, .09)
        self.line.GetProperty().SetColor(.46, 1., .86)
        self.labels = [vtkTextActor() for _ in range(3)]
        for actor in self.labels:
            style = actor.GetTextProperty()
            style.SetFontFamilyToArial()
            style.BoldOn()
            style.SetColor(.46, 1., .86)
            style.SetBackgroundColor(.025, .07, .09)
            style.SetBackgroundOpacity(.96)
            style.SetJustificationToCentered()
            style.SetVerticalJustificationToCentered()
        self.actors = (self.shadow, self.line, *self.labels)
        for actor in self.actors:
            actor.PickableOff()
            actor.SetVisibility(False)
            renderer.AddViewProp(actor)

    def update(self, camera, width, height, points, label, occupied=None):
        from .distance_tool import label_positions
        key = (points, label, width, height, camera.GetMTime(),tuple(occupied or ())) if points else ()
        if self.key == key:
            if occupied is not None and getattr(self,"box",None):occupied.append(self.box)
            return
        self.box=None
        self.key = key
        self.pixels = ()
        for actor in self.actors:
            actor.SetVisibility(False)
        if not points or min(width, height) < 2:
            return
        r = self.renderer
        projected = []
        for point in points:
            pixel = view_pixel(r, point)
            if pixel is None:
                return
            projected.append(pixel)
        self.pixels = tuple(projected)
        size = max(.86, min(width / 1250., height / 800.))
        pts = self.shape.GetPoints()
        for i in range(2):
            x, top = projected[min(i, len(projected)-1)]
            y = height - top
            pts.SetPoint(i, x, y, 0.)
            for j in range(self.sides):
                angle = math.tau*j/self.sides
                pts.SetPoint(2+i*self.sides+j, x+6*size*math.cos(angle), y+6*size*math.sin(angle), 0.)
        pts.Modified()
        for actor, thickness in ((self.shadow, 4.6), (self.line, 2.)):
            actor.GetProperty().SetLineWidth(thickness*size)
            actor.SetVisibility(True)
        for i, ((x, y), text) in enumerate(zip(label_positions(projected, 1.25*size), ("A", "B", label))):
            if i < len(projected) and not (0 <= projected[i][0] <= width and 0 <= projected[i][1] <= height):
                continue
            actor = self.labels[i]
            actor.SetInput(" " + text + " ")
            actor.GetTextProperty().SetFontSize(round(15*size))
            extent = [0., 0.]
            actor.GetSize(r, extent)
            mx, my = extent[0]/2 + 2*size, extent[1]/2 + 2*size
            if i == 2:
                x, y = distance_caption(projected, (x, y), mx, my, width, height, 14*size)
                if occupied is not None:
                    from .distance_tool import clear_caption
                    x,y=clear_caption(x,y,mx,my,height,occupied)
                    self.box=occupied[-1]
            else:
                x = max(mx, min(width-mx, x))
                y = max(my, min(height-my, y))
            actor.SetDisplayPosition(round(x), round(height-y))
            actor.SetVisibility(True)
