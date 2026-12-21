"""Direct3D matte particles and measured ink trails, sharing the CPU look's material and picking."""
import ctypes as C
import weakref

import cv2
import numpy as np
from numba import njit

from gpu_display import DisplayDevice, DisplayFrame
from beads import BeadRenderer, INK_DARK, INK_LIGHT, HEAD_DARK, HEAD_LIGHT
from renderer import EXPOSURE,HERE,smooth,track_visibility
from speed_colour import shader_source,speed_code


@njit(nogil=True,cache=True)
def pack_trail(rows,evidence,speeds,single_file):
    """Camera-independent attributes; each observation is uploaded once while resident."""
    packed=np.empty((len(rows),10),np.float32)
    count=0
    for p in rows:
        visibility=track_visibility(p,evidence)
        if not single_file and visibility<.021:continue
        uid=np.uint64(p['uid'])
        seed=(uid*1664525+1013904223)//8192%4096/4095.
        span=min(1.,max(0.,(int(p['span'])-3)/27.))
        strength=p['support']/255.
        tag=int(p['hue'])
        if speeds.size:tag+=4*(1+speed_code(speeds[uid]))
        v=packed[count]
        v[:3]=p['p']
        v[3]=4.55+1.15*strength+.75*span+1.20*seed
        v[4]=min(1.,1.28*visibility**.74)
        v[5]=min(1.,1.24*visibility**.75)
        v[6]=(.24+.76*strength)*(.60+.40*span)
        v[7]=(.16+.84*strength)*(.52+.48*span)
        v[8]=smooth(.18,.84,visibility)
        v[9]=tag
        count+=1
    return packed[:count]


@njit(nogil=True,cache=True)
def head_bins(points,order,w,h):
    """Tile lists follow the CPU's stable back-to-front order, including the shadow margin."""
    nx,ny=(w+7)//8,(h+7)//8
    starts=np.zeros(nx*ny+1,np.uint32)
    boxes=np.empty((len(order),4),np.int32)
    for j,i in enumerate(order):
        x,y,r=points[i,0],points[i,1],points[i,3]
        left=max(0,int(x-r-1))//8
        right=(min(w,int(x+1.30*r+2))-1)//8
        top=max(0,int(y-r-1))//8
        bottom=(min(h,int(y+1.35*r+2))-1)//8
        boxes[j,0]=left;boxes[j,1]=right;boxes[j,2]=top;boxes[j,3]=bottom
        for yy in range(top,bottom+1):
            for xx in range(left,right+1):starts[yy*nx+xx+1]+=1
    for j in range(1,len(starts)):starts[j]+=starts[j-1]
    indices=np.empty(starts[-1],np.uint32)
    cursor=starts[:-1].copy()
    for j,i in enumerate(order):
        l,r,t,b=boxes[j]
        for yy in range(t,b+1):
            for xx in range(l,r+1):
                tile=yy*nx+xx
                indices[cursor[tile]]=i
                cursor[tile]+=1
    return starts,indices


class View(C.Structure):
    vec=C.c_float*4
    _fields_=([(k,C.c_uint32) for k in ('w','h','tiles','small_w')]+
              [(k,C.c_float*4) for k in ('eye','right','up','depth','center_residual')]+
              [(k,C.c_float) for k in ('detail','scale','radius_cap','focus_width')]+
              [(k,C.c_uint32) for k in ('single','small_h','pad1','pad2')]+[('kernel',C.c_float*4)])


def material_shader():
    palette=[]
    for name,colours in [('inkDark',INK_DARK),('inkLight',INK_LIGHT),('headDark',HEAD_DARK),('headLight',HEAD_LIGHT)]:
        entries=','.join('float3(%d,%d,%d)'%tuple(rgb) for rgb in colours)
        palette.append(f'static const float3 {name}[3]={{{entries}}};')
    return ('\n'.join(palette)+'\n').encode('ascii')+shader_source(HERE/'bead_closeup.hlsl')


class CloseupDevice(DisplayDevice):
    def __init__(self,length,warp=False):
        dll=C.CDLL(str(HERE/'bead_d3d11.dll'))
        ptr,uint=C.c_void_p,C.c_uint32
        dll.closeup_open.argtypes=[C.c_char_p,uint,C.c_int,ptr,uint,ptr,uint]
        dll.closeup_open.restype=ptr
        dll.closeup_cache.argtypes=[ptr,uint,uint,ptr,ptr,uint]
        dll.closeup_cache.restype=C.c_int
        dll.closeup_draw.argtypes=[ptr,C.POINTER(View),C.c_int,uint,ptr,ptr,uint,ptr,ptr,uint,ptr,ptr,ptr,uint]
        dll.closeup_draw.restype=C.c_int
        dll.closeup_close.argtypes=[ptr];dll.closeup_close.restype=None
        label=C.create_string_buffer(512)
        self.error=C.create_string_buffer(8192)
        self.handle=dll.closeup_open(material_shader(),length,int(warp),label,len(label),self.error,len(self.error))
        if not self.handle:raise RuntimeError(self.error.value.decode('utf-8','replace'))
        self.dll=dll
        self.label=label.value.decode('utf-8')
        self.close=weakref.finalize(self,dll.closeup_close,self.handle)
        self.backend='warp' if warp else 'gpu'
        self.bind_display('closeup')

    def upload(self,slot,points):
        if not self.dll.closeup_cache(self.handle,slot,len(points),points.ctypes.data,self.error,len(self.error)):
            raise RuntimeError(self.error.value.decode('utf-8','replace'))

    def draw(self,view,rebuild,slots,weights,points,bins,indices,direct=False):
        self.serial+=1
        image=None if direct and self.can_present else np.empty((view.h,view.w,4),'u1')
        ok=self.dll.closeup_draw(self.handle,C.byref(view),rebuild,len(slots),slots.ctypes.data,
                                 weights.ctypes.data,len(points),points.ctypes.data,bins.ctypes.data,
                                 len(indices),indices.ctypes.data,None if image is None else image.ctypes.data,self.error,len(self.error))
        if not ok:raise RuntimeError(self.error.value.decode('utf-8','replace'))
        if image is None:return DisplayFrame(self,view.w,view.h)
        return cv2.cvtColor(image,cv2.COLOR_RGBA2RGB)


class GpuBeadRenderer(BeadRenderer):
    def __init__(self,data,support,backend='gpu'):
        super().__init__(data,support)
        self.length,self.decay=EXPOSURE['beads']
        self.device=CloseupDevice(self.length,warp=backend=='warp')
        self.resident=[None]*self.length
        self.source=None
        kernel=cv2.getGaussianKernel(9,.84,cv2.CV_64F).ravel()
        self.kernel=View.vec(*kernel[5:])

    def draw(self,cam,f,w,h,heads=None,*,direct=False):
        changed=self.prepare_view(cam,w,h)
        source=(self.data,bool(self.speeds.size))
        if self.source!=source:
            self.resident=[None]*self.length
            self.source=source
            changed=True
        rebuild=changed or self.frame!=f
        single=getattr(self.data,'single_acquisition',False)
        length=cam.exposure_frames(self.length)
        frames=np.arange(max(1,f-length+1),f,dtype=np.uint32)
        slots=frames%length
        weights=np.asarray(self.decay**(f-1-frames),dtype=np.float32)
        if rebuild:
            for frame,slot in zip(frames,slots):
                if self.resident[slot]==frame:continue
                lo,hi=self.data.frames[int(frame)-1:int(frame)+1]
                packed=pack_trail(self.data.rows[lo:hi],self.support,self.speeds,single)
                self.device.upload(int(slot),packed)
                self.resident[slot]=frame
        points,n=self.samples(f,heads)
        order=np.argsort(points[:,2],kind='stable')
        bins,indices=head_bins(points,order,w,h)
        bx,by,bz=self.bounds
        ppm=h/(2*by)
        params=View(w,h,(w+7)//8,(w+3)//4,View.vec(*cam.center,ppm),
                    View.vec(*cam.axes[0],bx),View.vec(*cam.axes[1],by),View.vec(*cam.axes[2],bz),
                    View.vec(*(cam.center-cam.center.astype(np.float32).astype(np.float64)),0),
                    1.-smooth(2.,5.7,cam.height),ppm/(1280/2.18),26*max(w,h)/1280,
                    max(.001,min(.68*bz,max(.33,.46*by))),single,(h+3)//4,0,0,self.kernel)
        img=self.device.draw(params,rebuild,slots,weights,points,bins,indices,direct)
        self.frame=f
        return img,n
