"""Measured finite exposures for Original soft light, Vessel focus and Crisp on Direct3D 11."""
import ctypes as C
import weakref

import cv2
import numpy as np
from numba import njit, prange

from gpu_display import DisplayDevice, DisplayFrame
from lighting import screen_bins
from renderer import DEPTH, EXPOSURE, HERE, layer, shutter_samples, track_visibility, transform
from soft_lighting import Params, gaussian_weights, layer_palette, project_grains
from speed_colour import STOPS, shader_source


@njit(cache=True, nogil=True, parallel=True)
def pack_observations(rows,measured,evidence,speeds):
    """Only camera-independent values live in the frame cache."""
    packed=np.empty((len(rows),11),np.float32)
    for index in prange(len(rows)):
        p, out = rows[index], packed[index]
        for axis in range(3):
            out[axis] = p['p'][axis]
        support=p['support']/255.
        span=min(1.,max(0.,(int(p['span'])-3)/27.))
        strength=(.54+1.1*support)*(.63+.37*span)
        hue=p['hue']
        if hue==2:strength*=.25 if p['span']==1 else .48
        out[3]=strength
        prev=p['prev']
        for axis in range(3):
            out[axis+4] = measured[prev]['p'][axis] if prev >= 0 else p['p'][axis]
        out[7]=(.16+.84*support)*(.52+.48*span)
        out[8]=track_visibility(p,evidence) if evidence.size else 1.
        out[9]=int(hue)+(4 if prev>=0 else 0)
        speed=speeds[p['uid']] if speeds.size else np.nan
        out[10]=min(1.,speed/STOPS[-1]) if np.isfinite(speed) else -1.
    return packed


@njit(cache=True,nogil=True)
def _fill_shutter(indices, rows, offsets, ranges, start, measured, axes, center, bounds, nx, ny, clear):
    # Use the reference renderer's double precision at layer boundaries and at
    # integral shutter lengths. One fewer tap can move a bright grain in a close-up.
    used=0
    sx,sy=nx/(2*bounds[0]),ny/(2*bounds[1])
    for a,b in ranges:
        for i in range(offsets[a],offsets[b]):
            p=rows[i]
            x,y,z=transform(p['p'],axes,center)
            if abs(x)>bounds[0] or abs(y)>bounds[1] or abs(z)>bounds[2]:continue
            steps=1
            if p['prev']>=0:
                px,py,pz=transform(measured[p['prev']]['p'],axes,center)
                if abs(px)<=bounds[0] and abs(py)<=bounds[1] and abs(pz)<=bounds[2]:
                    shutter,steps=shutter_samples((x-px)*sx,(py-y)*sy,clear)
            indices[used,0]=i-start
            indices[used,1]=steps+8*layer(z/bounds[2])
            used+=1
    return used


@njit(cache=True, nogil=True)
def _tile_count(offsets, ranges):
    total = 0
    for a, b in ranges:
        total += offsets[b] - offsets[a]
    return total


@njit(cache=True, nogil=True)
def shutter_indices(rows, offsets, ranges, start, measured, axes, center, bounds, nx, ny, clear=True):
    out = np.empty((_tile_count(offsets, ranges), 2), np.uint32)
    size = _fill_shutter(out, rows, offsets, ranges, start, measured, axes, center, bounds, nx, ny, clear)
    return out[:size]


@njit(cache=True, nogil=True, parallel=True)
def _shutter_batch(rows, tiles, frames, missing, ranges, axes, center, bounds, nx, ny, clear):
    # Moving the camera invalidates the projected history. Prepare each
    # acquisition in its own span, keeping Direct3D calls on the viewer thread.
    starts = np.empty(len(missing)+1, np.int64)
    starts[0] = 0
    for i, frame in enumerate(missing):
        starts[i+1] = starts[i] + _tile_count(tiles[frame-1], ranges)
    out = np.empty((starts[-1], 2), np.uint32)
    counts = np.empty(len(missing), np.int64)
    for i in prange(len(missing)):
        j = missing[i]-1
        counts[i] = _fill_shutter(out[starts[i]:starts[i+1]], rows, tiles[j], ranges,
                                  frames[j], rows, axes, center, bounds, nx, ny, clear)
    return out, starts, counts


class CameraParams(C.Structure):
    vec=C.c_float*4
    _fields_=[(key,C.c_float*4) for key in ('eye','residual','right','up','depth','focus')]

    @classmethod
    def for_view(cls,cam,bounds):
        center=cam.center
        # Subtract the lost low bits when selected MATs have a large world origin.
        remainder=center-center.astype(np.float32).astype(np.float64)
        width=max(.001,min(.68*bounds[2],max(.33,.46*bounds[1])))
        return cls(cls.vec(*center,0),cls.vec(*remainder,0),
                   *(cls.vec(*axis,extent) for axis,extent in zip(cam.axes,bounds)),
                   cls.vec(width,0,0,0))


class LayerRenderer(DisplayDevice):
    def __init__(self,backend):
        # A running Windows viewer can keep the earlier DLL mapped during an upgrade.
        try:
            dll=C.CDLL(str(HERE/'layer_d3d11_v2.dll'))
        except OSError:
            dll=C.CDLL(str(HERE/'layer_d3d11.dll'))
        ptr,uint=C.c_void_p,C.c_uint32
        dll.layers_open.argtypes=[C.c_char_p,ptr,C.c_int,ptr,uint,ptr,uint]
        dll.layers_open.restype=ptr
        dll.layers_draw.argtypes=[ptr,C.POINTER(Params),C.POINTER(CameraParams),C.c_int,uint,
                                  ptr,ptr,uint,ptr,ptr,uint,ptr,ptr,uint,ptr,ptr,uint]
        dll.layers_draw.restype=C.c_int
        self.overlap=hasattr(dll,'layers_prepare') and hasattr(dll,'layers_finish')
        if self.overlap:
            dll.layers_prepare.argtypes=[ptr,C.POINTER(Params),C.POINTER(CameraParams),C.c_int,uint,
                                         ptr,ptr,uint,ptr,ptr,uint]
            dll.layers_finish.argtypes=[ptr,C.POINTER(Params),ptr,uint,ptr,ptr,uint,ptr,ptr,uint]
            dll.layers_prepare.restype=dll.layers_finish.restype=C.c_int
        dll.layers_cache.argtypes=[ptr,uint,uint,ptr,ptr,uint]
        dll.layers_cache.restype=C.c_int
        dll.layers_indices.argtypes=dll.layers_cache.argtypes
        dll.layers_indices.restype=C.c_int
        dll.layers_close.argtypes=[ptr];dll.layers_close.restype=None
        edges=','.join(f'{x:.12f}' for x in DEPTH[1:-1])
        source=(f'#define GPU_EXPOSURE 1\nstatic const float depthEdges[6]={{{edges}}};\n'.encode('ascii')
                +shader_source(HERE/'soft_light.hlsl')+b'\n'+(HERE/'layer_exposure.hlsl').read_bytes())
        label=C.create_string_buffer(512)
        self.error=C.create_string_buffer(8192)
        palette=layer_palette()
        self.handle=dll.layers_open(source,palette.ctypes.data,backend=='warp',label,len(label),self.error,len(self.error))
        if not self.handle:raise RuntimeError(self.error.value.decode('utf-8','replace'))
        self.close=weakref.finalize(self,dll.layers_close,self.handle)
        self.label=label.value.decode('utf-8')
        self.backend='warp' if backend=='warp' else 'gpu'
        self.dll=dll
        self.bind_display("layers")
        capacity = getattr(dll, 'layers_history_capacity', None)
        self.capacity = capacity() if capacity is not None else 36  # earlier Direct3D library
        self.resident=[None]*self.capacity
        self.source=None
        self.past_key=None
        self.indexed_camera=None
        self.indexed_frames=[None]*self.capacity

    def upload(self,slot,rows,measured,evidence,speeds):
        packed=pack_observations(rows,measured,evidence,speeds)
        if not self.dll.layers_cache(self.handle,slot,len(rows),packed.ctypes.data,self.error,len(self.error)):
            raise RuntimeError(self.error.value.decode('utf-8','replace'))

    def upload_indices(self,slot,rows,offsets,ranges,start,measured,cam,bounds,nx,ny,clear):
        indices=shutter_indices(rows,offsets,ranges,start,measured,cam.axes,cam.center,bounds,nx,ny,clear)
        self._send_indices(slot, indices)

    def _send_indices(self, slot, indices):
        if not self.dll.layers_indices(self.handle,slot,len(indices),indices.ctypes.data,self.error,len(self.error)):
            raise RuntimeError(self.error.value.decode('utf-8','replace'))

    def draw(self,data,cam,frame,w,h,look,bounds,ranges,detail,gain,focal_pixels,shape,evidence,speeds,heads,*,direct=False):
        history,decay=EXPOSURE[look]
        history=cam.exposure_frames(history)
        if history > self.capacity:
            raise RuntimeError(f"The installed layer renderer supports {self.capacity} frames; {look} needs {history}")
        source=(data,id(evidence),id(speeds))
        if self.source!=source:
            self.resident=[None]*self.capacity
            self.past_key=None
            self.source=source
        ny,nx=shape
        clear=look!='soft'
        indexed=detail>.08
        # The original soft shutter is longer than the two sharper styles.
        camera_key=(data,w,h,nx,ny,cam.height,cam.slab,cam.axes.tobytes(),cam.center.tobytes(),clear)
        if indexed and camera_key!=self.indexed_camera:
            self.indexed_frames=[None]*self.capacity
            self.indexed_camera=camera_key
        key=(frame,look,camera_key,history)
        rebuild=self.past_key!=key
        capacity=cam.exposure_frames(self.capacity)
        first=max(1,frame-history+1)
        frames=np.arange(first,frame,dtype=np.uint32)
        # Cache measured frames by frame number modulo capacity. Nearby frames share most of their history.
        slots=frames%capacity
        weights=np.asarray(decay**(frame-frames),dtype=np.float32)
        missing = []
        for f in range(first,frame+(heads is None)):
            slot=f%capacity
            if self.resident[slot]!=f:
                lo,hi=data.frames[f-1:f+1]
                self.upload(slot,data.rows[lo:hi],data.rows,evidence,speeds)
                self.resident[slot]=f
            if indexed and self.indexed_frames[slot]!=f:
                missing.append(f)
        if len(missing) >= 3 and cam.performance and clear:
            ids, starts, counts = _shutter_batch(data.rows, data.tiles, data.frames,
                np.asarray(missing, np.int64), ranges, cam.axes, cam.center, bounds, nx, ny, clear)
            for f, offset, count in zip(missing, starts, counts):
                self._send_indices(f % capacity, ids[offset:offset+count])
                self.indexed_frames[f % capacity] = f
        else:
            for f in missing:
                self.upload_indices(f % capacity, data.rows, data.tiles[f-1], ranges, data.frames[f-1],
                                    data.rows, cam, bounds, nx, ny, clear)
                self.indexed_frames[f % capacity] = f
        if heads is None:
            current_slot=frame%capacity
            rows,offsets=data.rows,data.tiles[frame-1]
        else:
            # Interpolated heads vary within one acquired frame. Give them a separate slot so the
            # measured samples remain available when this frame becomes part of the shutter history.
            current_slot=self.capacity
            rows,offsets=heads.rows,heads.tiles[0]
            self.upload(current_slot,rows,data.rows,evidence,speeds)
            if indexed:self.upload_indices(current_slot,rows,offsets,ranges,0,data.rows,cam,bounds,nx,ny,clear)
        style_flags={'soft':0,'clear':2,'clean':4}[look]
        flags=style_flags|int(bool(speeds.size))|(8 if indexed else 0)
        view=Params(w,h,nx,ny,detail,gain,(w+15)//16,flags)
        camera=CameraParams.for_view(cam,bounds)
        kernels=gaussian_weights(focal_pixels,look)
        self.serial+=1
        rgba=None if direct and self.can_present else np.empty((h,w,4),np.uint8)
        view_args=(self.handle,C.byref(view))
        history_args=(C.byref(camera),rebuild,len(slots),slots.ctypes.data,weights.ctypes.data,
                      current_slot,kernels.ctypes.data)
        error_args=(self.error,len(self.error))
        # The GPU can finish the entire light field while the CPU prepares the
        # current grains. Both stages use the same immutable camera and frame.
        if self.overlap:
            self.past_key=None
            if not self.dll.layers_prepare(*view_args,*history_args,*error_args):
                raise RuntimeError(self.error.value.decode('utf-8','replace'))
        focused=look=='clean'
        points,count=project_grains(data.rows,data.tiles,ranges,frame,cam.axes,cam.center,bounds,
                                    w,h,nx,ny,detail,getattr(data,'single_acquisition',False),
                                    speeds,rows,offsets,clear,focused,evidence)
        bins,ids=screen_bins(points,w,h)
        grains=(points.ctypes.data,len(points),bins.ctypes.data,ids.ctypes.data,len(ids),
                None if rgba is None else rgba.ctypes.data)
        if self.overlap:
            ok=self.dll.layers_finish(*view_args,*grains,*error_args)
        else:
            ok=self.dll.layers_draw(*view_args,*history_args,*grains,*error_args)
        if not ok:raise RuntimeError(self.error.value.decode('utf-8','replace'))
        self.past_key=key
        if rgba is None:return DisplayFrame(self,w,h),count
        return cv2.cvtColor(rgba,cv2.COLOR_RGBA2RGB),count
