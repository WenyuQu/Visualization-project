"""GPU image formation for the original soft look, using the CPU optical history."""
import ctypes as C
from functools import lru_cache
import weakref

import cv2
import numpy as np
from numba import njit, prange

from lighting import screen_bins
from speed_colour import NO_SPEEDS, STOPS, shader_source, speed_code
from renderer import (BLOCK_ROWS, compact_rows, BEAD_DARK, BEAD_LIGHT, DEPTH, DISTANT, HERE, LIGHT,
                      SHADOW, blur_widths, focal_weight, grain_appearance, grain_life, layer, track_visibility, transform)


@lru_cache(maxsize=12)
def gaussian_weights(focal_pixels,look='soft'):
    widths,fog=blur_widths(focal_pixels,look)
    fine,broad=zip(*widths)
    # Read OpenCV's actual float kernel, including its automatic support size.
    # For the largest sigma (28) the nonzero half-width is 112 pixels.
    impulse=np.zeros((1,257),'f4');impulse[0,128]=1
    result=np.zeros((15,114),'f4')
    for i,sigma in enumerate((*fine,*broad,fog)):
        line=cv2.GaussianBlur(impulse,(0,1),sigma,borderType=cv2.BORDER_CONSTANT)[0,128:]
        radius=int(np.flatnonzero(line)[-1])
        if radius>112:raise RuntimeError('Soft-light kernel exceeds GPU support')
        result[i,0]=radius;result[i,1:radius+2]=line[:radius+1]
    return result


@njit(cache=True, nogil=True)
def _project_block(points_at_frame, start, end, points, dest, age, detail, clear, clean,
                   axes, center, bounds, ppm, design, w, h, nx, ny, single_file, speeds, evidence):
    used, seen = dest, 0
    life = grain_life(age, detail, clear)
    for idx in range(start, end):
        p=points_at_frame[idx]
        if age and p['span']==1:continue
        x,y,z=transform(p['p'],axes,center)
        if abs(x)>bounds[0] or abs(y)>bounds[1] or abs(z)>bounds[2]:continue
        if age==0:seen+=1
        zn=z/bounds[2]
        visibility=1.
        focus=1.
        if clean and evidence is not None:
            visibility=track_visibility(p,evidence)
            if visibility<.021 and not (single_file and age==0):continue
            focus=focal_weight(z,bounds)
        rad,blur,opacity,floor=grain_appearance(p,zn,design,detail,age,life,clear,clean,
                                               visibility,focus,single_file,w,h)
        if max(opacity,floor)<.014:continue
        q=points[used]
        px=x*ppm+w/2;py=h/2-y*ppm
        q[0]=px;q[1]=py;q[2]=blur;q[3]=rad
        # Resolve the central transmission cell before rounding XY for upload.
        ix=min(nx-1,max(0,int(px*nx/w)));iy=min(ny-1,max(0,int(py*ny/h)))
        q[4]=opacity;q[5]=int(p['hue'])+4*(layer(zn)+(8 if age else 0))
        if speeds.size:
            speed=speeds[p['uid']]
            if clear:
                # Preserve the continuous speed alongside the integral hue/depth/age tag.
                q[5]+=.5*min(1.,speed/STOPS[-1]) if np.isfinite(speed) else .75
            else:
                q[5]+=64*speed_code(speed)
        q[6]=iy*nx+ix;q[7]=floor
        used+=1
    return used - dest, seen


@njit(cache=True, nogil=True, parallel=True)
def project_grains(rows,tiles,ranges,frame,axes,center,bounds,w,h,nx,ny,detail,single_file,speeds=NO_SPEEDS,head_rows=None,head_offsets=None,clear=False,clean=False,evidence=None):
    """Preserve the CPU compositor's old-to-new order, including within each tile."""
    past=round(1+5*detail) if clear else round(2+16*detail)
    first=max(1,frame-past);last=min(len(tiles),frame)
    capacity, jobs = 0, 0
    for f in range(first, last+1):
        offsets = head_offsets if f == frame and head_offsets is not None else tiles[f-1]
        for left, right in ranges:
            size = offsets[right] - offsets[left]
            capacity += size
            jobs += (size + BLOCK_ROWS - 1) // BLOCK_ROWS

    blocks = np.empty((jobs, 4), np.int64)
    job, dest = 0, 0
    for f in range(first, last+1):
        offsets = head_offsets if f == frame and head_offsets is not None else tiles[f-1]
        for left, right in ranges:
            for start in range(offsets[left], offsets[right], BLOCK_ROWS):
                end = min(start + BLOCK_ROWS, offsets[right])
                blocks[job, 0], blocks[job, 1] = start, end
                blocks[job, 2], blocks[job, 3] = dest, frame - f
                dest += end - start
                job += 1

    points = np.empty((capacity, 8), np.float32)
    counts = np.empty(jobs, np.int64)
    ppm = h / (2 * bounds[1])
    design = ppm / (1280 / 2.18)
    seen = 0
    for j in prange(jobs):
        age = blocks[j, 3]
        source = head_rows if age == 0 and head_rows is not None else rows
        count, visible = _project_block(
            source, blocks[j, 0], blocks[j, 1], points, blocks[j, 2], age,
            detail, clear, clean, axes, center, bounds, ppm, design, w, h, nx, ny,
            single_file, speeds, evidence)
        counts[j] = count
        seen += visible
    return compact_rows(points, blocks[:, 2], counts), seen


class Params(C.Structure):
    _fields_=[(k,C.c_uint32) for k in ('w','h','low_w','low_h')]+[
        ('detail',C.c_float),('gain',C.c_float),('tile_columns',C.c_uint32),('speed_colour',C.c_uint32)]


def layer_palette():
    focus=1-np.abs((DEPTH[:-1]+DEPTH[1:])*.5)*.884
    lens=np.column_stack((focus,(1-focus)**1.4*.51,(1-focus)**1.4*.11))
    return np.vstack((SHADOW,LIGHT,DISTANT,BEAD_DARK,BEAD_LIGHT,lens)).astype('f4')


class SoftDevice:
    def __init__(self):
        dll=C.CDLL(str(HERE/'soft_d3d11.dll'))
        ptr,uint=C.c_void_p,C.c_uint32
        dll.soft_open.argtypes=[C.c_char_p,ptr,ptr,uint,ptr,uint]
        dll.soft_open.restype=ptr
        dll.soft_draw.argtypes=[ptr,C.POINTER(Params),ptr,ptr,ptr,uint,ptr,ptr,uint,ptr,ptr,uint]
        dll.soft_draw.restype=C.c_int
        dll.soft_close.argtypes=[ptr];dll.soft_close.restype=None
        palette=layer_palette()
        source=shader_source(HERE/'soft_light.hlsl')
        name=C.create_string_buffer(512);self.error=C.create_string_buffer(8192)
        self.handle=dll.soft_open(source,palette.ctypes.data,name,len(name),self.error,len(self.error))
        if not self.handle:raise RuntimeError(self.error.value.decode('utf-8','replace'))
        self.close=weakref.finalize(self,dll.soft_close,self.handle)
        self.label=name.value.decode('utf-8');self.render=dll.soft_draw

    def draw(self,optical,gain,focal_pixels,rows,tiles,ranges,frame,axes,center,bounds,w,h,detail,single_file,speeds=NO_SPEEDS,head_rows=None,head_offsets=None):
        ny,nx=optical.shape[1:3]
        points,count=project_grains(rows,tiles,ranges,frame,axes,center,bounds,w,h,nx,ny,detail,single_file,speeds,head_rows,head_offsets)
        bins,ids=screen_bins(points,w,h)
        view=Params(w,h,nx,ny,detail,gain,(w+15)//16,int(speeds.size!=0))
        weights=gaussian_weights(focal_pixels)
        rgba=np.empty((h,w,4),'u1')
        ok=self.render(self.handle,C.byref(view),optical.ctypes.data,weights.ctypes.data,
                       points.ctypes.data,len(points),bins.ctypes.data,ids.ctypes.data,len(ids),
                       rgba.ctypes.data,self.error,len(self.error))
        if not ok:raise RuntimeError(self.error.value.decode('utf-8','replace'))
        return cv2.cvtColor(rgba,cv2.COLOR_RGBA2RGB),count
