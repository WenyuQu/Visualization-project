"""Time-indexed D3D11 lighting. Only projected measurements are uploaded."""
import ctypes as C
import weakref

import cv2
import numpy as np
from numba import njit

from beads import BeadRenderer
from renderer import EXPOSURE, HERE, ZOOM_START_MM, smooth
from speed_colour import shader_source


def closeup_strength(height):
    # Field height in world units, independent of screen size and Windows DPI.
    return 1.-smooth(.78,ZOOM_START_MM,height)


def studio_trail(zoom):
    length,decay=EXPOSURE['beads']
    return length-1-13*zoom, np.exp(-1./(12.-5.*zoom)) if zoom>0 else decay


def navigation_trail(frame,trail,decay):
    # Preserve each group's exposure using a real sample near its middle.
    past=min(int(trail),frame-1)
    for age in range(1,past+1,5):
        count=min(5,past+1-age)
        yield age+(count-1)//2,decay**(age-1)*(1.-decay**count)/(1.-decay)


@njit(nogil=True,cache=True)
def separate_zoomed_heads(points,height,slab,strength):
    # Change only the display radius, opacity and focus of the projected glyphs.
    radius_factor=height/(height+strength*max(0.,1.32-height))
    depth_width=max(.17,min(.33,.32*height))
    for point in points:
        old_focus=point[7]
        focus=old_focus
        if slab>0:
            focused=1./(1.+(abs(point[2])/depth_width)**4)
            focus+=strength*(focused-old_focus)
        point[3]*=radius_factor*(.82+.18*focus)/(.82+.18*old_focus)
        active_floor=.065-.032*strength
        point[5]*=(active_floor+(1.-active_floor)*focus)/(.065+.935*old_focus)
        # Preserve the head on a supported focal track, even where several
        # weak peripheral tracks project behind it.
        point[5]+=strength*.29*focus*point[5]*(1.-point[5])
        history_floor=.14-.055*strength
        point[4]*=(history_floor+(1.-history_floor)*focus)/(.14+.86*old_focus)
        point[7]=focus


@njit(nogil=True,cache=True)
def screen_bins(points,w,h):
    cols,rows=(w+15)//16,(h+15)//16
    offsets=np.zeros(cols*rows+1,'u4')
    boxes=np.empty((len(points),4),'i4')
    for i,p in enumerate(points):
        r=max(.63,p[3])+.51
        left=max(0,int((p[0]-r)//16));right=min(cols-1,int((p[0]+r)//16))
        top=max(0,int((p[1]-r)//16));bottom=min(rows-1,int((p[1]+r)//16))
        boxes[i,0]=left;boxes[i,1]=right;boxes[i,2]=top;boxes[i,3]=bottom
        for y in range(top,bottom+1):
            for x in range(left,right+1):offsets[y*cols+x+1]+=1
    for k in range(1,len(offsets)):offsets[k]+=offsets[k-1]
    cursor=offsets[:-1].copy()
    indices=np.empty(offsets[-1],'u4')
    for i,b in enumerate(boxes):
        for y in range(b[2],b[3]+1):
            for x in range(b[0],b[1]+1):
                t=y*cols+x
                indices[cursor[t]]=i
                cursor[t]+=1
    return offsets,indices


class Params(C.Structure):
    _fields_=[(name,C.c_uint32) for name in ('w','h','tiles','quarter_width')]+[
        (name,C.c_float) for name in ('retain','ppm','detail','radius')]+[('lamp',C.c_float*4)]


class Device:
    def __init__(self,backend):
        dll=C.CDLL(str(HERE/'particle_d3d11.dll'))
        ptr,uint=C.c_void_p,C.c_uint32
        dll.lighting_open.argtypes=[C.c_int,C.c_char_p,ptr,uint,ptr,uint]
        dll.lighting_open.restype=ptr
        dll.lighting_draw.argtypes=[ptr,C.POINTER(Params),C.c_int,ptr,uint,ptr,ptr,uint,ptr,ptr,uint]
        dll.lighting_draw.restype=C.c_int
        dll.lighting_close.argtypes=[ptr];dll.lighting_close.restype=None
        src=shader_source(HERE/'particle_light.hlsl')
        label=C.create_string_buffer(512);self.error=C.create_string_buffer(8192)
        handle=dll.lighting_open(int(backend=='warp'),src,label,len(label),self.error,len(self.error))
        if not handle:raise RuntimeError(self.error.value.decode('utf-8','replace'))
        self.call=dll.lighting_draw
        self.handle=handle;self.backend=backend;self.label=label.value.decode('utf-8')
        self.close=weakref.finalize(self,dll.lighting_close,handle)

    def render(self,params,geometry,arrays):
        pts,bins,ids=arrays
        image=np.empty((params.h,params.w,4),'u1')
        ok=self.call(self.handle,C.byref(params),geometry,pts.ctypes.data,len(pts),
                     bins.ctypes.data,ids.ctypes.data,len(ids),image.ctypes.data,self.error,len(self.error))
        if not ok:raise RuntimeError(self.error.value.decode('utf-8','replace'))
        return cv2.cvtColor(image,cv2.COLOR_RGBA2RGB)


def light_vector(reference,axes,side):
    if side not in ('left','right'):raise ValueError('Unknown light direction')
    sign=-1. if side=='left' else 1.
    world=(sign*.76*reference[0]+.45*reference[1]+.47*reference[2])
    screen=(axes@world)*[1.,-1.,1.]
    # A small camera-relative fill component keeps the key readable in reverse views.
    key=.88*screen+.12*np.array([sign*.65,-.43,.62])
    return key/np.linalg.norm(key)


class LightingRenderer(BeadRenderer):
    def __init__(self,data,support,backend='auto',adaptive_zoom=True):
        super().__init__(data,support)
        self.policy=backend
        self.adaptive_zoom=adaptive_zoom
        self.zoom=0.
        self.preview_history=False
        self.last_heads=None
        if backend not in ('auto','gpu','warp'):raise ValueError('Unknown rendering backend')
        try:
            self.device=Device('warp' if backend=='warp' else 'gpu')
        except (OSError,RuntimeError):
            if backend!='auto':raise
            self.device=Device('warp')
        self.ref_axes=np.asarray(data.meta['reference']['axes'])
        self.empty=(np.empty((0,8),'f4'),np.empty(0,'u4'),np.empty(0,'u4'))

    def project_frame(self,f,heads=None):
        points,n=super().project_frame(f,heads)
        if self.zoom>0:
            separate_zoomed_heads(points,2*self.bounds[1],self.slab,self.zoom)
        return points,n

    def draw(self,cam,f,w,h,side='left',navigating=False,heads=None):
        self.zoom=closeup_strength(cam.height) if self.adaptive_zoom else 0.
        self.slab=cam.slab
        self.prepare_view(cam,w,h)
        preview_history=navigating and cam.height>=3.
        if preview_history!=self.preview_history:
            self.frame=None
            self.preview_history=preview_history
        try:
            return self._draw(cam,f,w,h,side,heads)
        except RuntimeError:
            if self.policy!='auto' or self.device.backend!='gpu':raise
            self.device.close()
            self.device=Device('warp')
            self.frame=None
            return self._draw(cam,f,w,h,side,heads)

    def _draw(self,cam,f,w,h,side,heads):
        current,n=self.samples(f,heads)
        trail,decay=studio_trail(self.zoom)
        whole=int(trail);fraction=trail-whole
        geometry=f!=self.frame or heads is not self.last_heads
        retain=1.
        arrays=self.empty
        if geometry:
            parts=[]
            def add(k,weight):
                if not 1<=k<=len(self.data.tiles):return
                source=self.samples(k)[0]
                if len(source):
                    part=source.copy()
                    part[:,4]*=np.float32(weight);part[:,5]=-1
                    if self.zoom>0:
                        part[:,3]*=1.-.16*self.zoom
                    parts.append(part)

            if f==self.frame:
                # A display-only subframe replaces the heads; exposure advances
                # only when a new measured frame enters the trail.
                pass
            elif self.preview_history:
                # Each group represents real historical frames during a wide-field
                # gesture. Preserve the group's exposure and every current head.
                retain=0.
                for age,weight in navigation_trail(f,trail,decay):add(f-age,weight)
            elif self.frame is not None and 0<f-self.frame<=4:
                retain=decay**(f-self.frame)
                for j in range(self.frame+1,f+1):
                    add(j-1,decay**(f-j))
                    add(j-whole-1,-(1.-fraction)*decay**(whole+f-j))
                    if fraction>0:
                        add(j-whole-2,-fraction*decay**(whole+1+f-j))
            else:
                retain=0.
                if fraction>0:add(f-whole-1,fraction*decay**whole)
                for j in range(max(1,f-whole),min(len(self.data.tiles)+1,f)):
                    add(j,decay**(f-j-1))
            parts.append(current[np.argsort(current[:,2],kind='stable')])
            points=np.concatenate(parts)
            bins,indices=screen_bins(points,w,h)
            arrays=(points,bins,indices)
        key=light_vector(self.ref_axes,cam.axes,side)
        ppm=h/cam.height
        radius_height=cam.height+self.zoom*max(0.,1.32-cam.height)
        # The high bit is free at every supported image size. Retain compatibility
        # with the shipped host and its 48-byte constant buffer.
        quarter_width_and_mode=(w+3)//4 | (0x80000000 if self.speeds.size else 0)
        params=Params(w,h,(w+15)//16,quarter_width_and_mode,retain,ppm,1.-smooth(2.,5.7,cam.height),
                      max(.76,5.85*h/radius_height/(1280/2.18)),(C.c_float*4)(*key,self.zoom))
        image=self.device.render(params,geometry,arrays)
        self.frame=f
        self.last_heads=heads
        return image,n

