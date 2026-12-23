"""Native-pixel matte glyphs for current measurements with a finite measured trail."""
from collections import OrderedDict
import math

import cv2
import numpy as np
from numba import njit, prange

from renderer import EXPOSURE, focal_weight, smooth, track_visibility, transform
from speed_colour import NO_SPEEDS, ramp_channel, speed_code

# Pigments are fixed by the original trajectory hue. The same light illuminates
# each glyph; a localized diffuse highlight avoids a luminous halo or white glint.
INK_DARK = np.array([[131,52,3],[5,50,129],[55,40,74]], 'f4')
INK_LIGHT = np.array([[255,204,30],[10,190,250],[142,104,159]], 'f4')
HEAD_DARK = np.array([[96,36,3],[3,44,111],[62,47,81]], 'f4')
HEAD_LIGHT = np.array([[255,228,64],[60,235,255],[186,157,193]], 'f4')


@njit(nogil=True,cache=True)
def project(rows,tiles,ranges,frame,axes,center,bounds,w,h,support,single_acquisition=False,speeds=NO_SPEEDS,
            row_indices=None):
    capacity=0
    for a,b in ranges:
        capacity+=tiles[frame-1,b]-tiles[frame-1,a]
    out=np.empty((capacity,8),'f4')
    ppm=h/(2*bounds[1])
    scale=ppm/(1280/2.18)
    detail=1.-smooth(2.0,5.7,2*bounds[1])
    used=0
    seen=0
    for a,b in ranges:
        for idx in range(tiles[frame-1,a],tiles[frame-1,b]):
            p=rows[idx]
            x,y,z=transform(p['p'],axes,center)
            if abs(x)>bounds[0] or abs(y)>bounds[1] or abs(z)>bounds[2]:continue
            seen+=1
            visibility=track_visibility(p,support)
            if not single_acquisition and visibility<.021:continue
            focus=focal_weight(z,bounds)
            span=min(1.,max(0.,(int(p['span'])-3)/27.))
            uid=np.uint64(p['uid'])
            seed=(uid*1664525+1013904223)//8192%4096/4095.
            # Illustrative diameters scale with the camera, independent of speed.
            visual_radius=(4.55+1.15*p['support']/255.+.75*span+1.20*seed)*scale
            radius=max(.68,min(visual_radius,26*max(w,h)/1280))*(.82+.18*focus)
            if p['hue']==2:radius*=.77
            active=min(1.,1.28*visibility**.74)*(.065+.935*focus)
            strength=p['support']/255.
            active*=detail+(1.-detail)*(.24+.76*strength)*(.60+.40*span)
            ink=min(1.,1.24*visibility**.75)*(.14+.86*focus)
            ink*=detail+(1.-detail)*(.16+.84*strength)*(.52+.48*span)
            aligned=smooth(.18,.84,visibility)
            active*=detail+(1.-detail)*(.12+.68*aligned)
            ink*=detail+(1.-detail)*(.050+.43*aligned)
            if p['hue']==2:
                active*=.63
                ink*=.48
            if single_acquisition:
                # One acquisition is sparse. Keep each measured head visible at
                # whole-brain scale even when repeat visits by other tracks are rare.
                radius=max(radius,(2.1 if p['hue']==2 else 2.6)*max(.80,h/720.))
                active=max(active,(.72 if p['hue']==2 else .90)*(.85+.15*focus))
                ink=max(ink,(.07 if p['hue']==2 else .14)*(.70+.30*focus))
            if max(active,ink)<.016:continue
            out[used,0]=w*.5+x*ppm
            out[used,1]=h*.5-y*ppm
            out[used,2]=z
            out[used,3]=radius
            out[used,4]=ink
            out[used,5]=active
            out[used,6]=p['hue']
            if speeds.size:out[used,6]+=4*(1+speed_code(speeds[p['uid']]))
            out[used,7]=focus
            if row_indices is not None:
                row_indices[used]=idx
            used+=1
    return out[:used].copy(),seen


@njit(inline='always')
def coverage(distance,radius):
    return min(1.,max(0.,radius+.5-distance))


@njit(inline='always')
def diffuse(u,v):
    normal_z=math.sqrt(max(0.,1.-u*u-v*v))
    lit=max(0.,-.47*u-.57*v+.67*normal_z)
    return min(1.,.105+.87*lit+.075*normal_z)


@njit(nogil=True,cache=True)
def deposit(history,pts,age_weight):
    h,w=history.shape[:2]
    for p in pts:
        x,y=p[0],p[1]
        r=max(.63,.94*p[3])
        tag=int(p[6]);hue=tag&3;speed=tag>=4
        opacity=p[4]*(2.3 if hue==1 else 1.65)*age_weight
        if opacity==0.:continue
        tint=(0.,0.,0.)
        if speed:
            code=(tag>>2)-1;t=(code-1)/1000. if code else np.nan
            tint=(ramp_channel(t,0),ramp_channel(t,1),ramp_channel(t,2))
        for yy in range(max(0,int(y-r-1)),min(h,int(y+r+1))):
            dy=yy+.5-y
            for xx in range(max(0,int(x-r-1)),min(w,int(x+r+1))):
                dx=xx+.5-x
                dist=math.sqrt(dx*dx+dy*dy)
                a=opacity*coverage(dist,r)
                if a==0.:continue
                l=.19+.79*diffuse(dx/max(r,.9),dy/max(r,.9))
                history[yy,xx,0]+=a
                for c in range(3):
                    pigment=tint[c]*(.40+.70*l) if speed else INK_DARK[hue,c]+l*(INK_LIGHT[hue,c]-INK_DARK[hue,c])
                    history[yy,xx,1+c]+=a*pigment


@njit(nogil=True,parallel=True,cache=True)
def backdrop(history,context,detail):
    h,w=history.shape[:2]
    image=np.empty((h,w,3),'u1')
    for y in prange(h):
        v=2*(y+.5)/h-1
        for x in range(w):
            u=2*(x+.5)/w-1
            vignette=1.-.13*(u*u+v*v)
            mass=history[y,x,0]
            alpha=1.-math.exp(-2.20*max(0.,mass)) if mass>.0005 else 0.
            alpha*=detail+(1.-detail)*(.16+.84*smooth(.018,.42,mass))
            m=context[y,x,0]
            body=.75*(1.-math.exp(-2.3*m))*smooth(.025,.30,m) if m>.025 else 0.
            for c in range(3):
                bg=((9.+8.*detail) if c==0 else ((10.+5.*detail) if c==1 else (21.+10.*detail)))*vignette
                if body>0.:
                    bg+=body*(context[y,x,c+1]/m-bg)
                color=bg
                if alpha>0.:
                    color+=alpha*(history[y,x,c+1]/mass-bg)
                image[y,x,c]=min(255.,max(0.,color))+.001
    return image


@njit(nogil=True,cache=True)
def draw_heads(image,points,order):
    h,w=image.shape[:2]
    for idx in order:
        p=points[idx]
        x,y,r=p[0],p[1],p[3]
        a,focus,tag=p[5],p[7],int(p[6])
        hue=tag&3;speed=tag>=4
        tint=(0.,0.,0.)
        if speed:
            code=(tag>>2)-1;t=(code-1)/1000. if code else np.nan
            tint=(ramp_channel(t,0),ramp_channel(t,1),ramp_channel(t,2))
        inv=1./max(r,.83)
        for yy in range(max(0,int(y-r-1)),min(h,int(y+1.35*r+2))):
            dy=yy+.5-y
            for xx in range(max(0,int(x-r-1)),min(w,int(x+1.30*r+2))):
                dx=xx+.5-x
                dist=math.sqrt(dx*dx+dy*dy)
                face=a*coverage(dist,r)
                # A short, soft contact shadow is visible on bright neighbouring
                # grains only. It does not create a luminous rim on empty space.
                sd=math.sqrt((dx-.19*r)**2+(dy-.27*r)**2)/max(.01,1.12*r)
                shadow=.47*a*focus*(1.-smooth(.66,1.08,sd))*(1.-face)
                if face==0. and shadow==0.:continue
                l=diffuse(dx*inv,dy*inv)
                for c in range(3):
                    below=float(image[yy,xx,c])
                    bg=17. if c==0 else (15. if c==1 else 31.)
                    below-=shadow*max(0.,below-bg)
                    col=tint[c]*(.47+.69*l) if speed else HEAD_DARK[hue,c]+l*(HEAD_LIGHT[hue,c]-HEAD_DARK[hue,c])
                    image[yy,xx,c]=min(255.,max(0.,below+face*(col-below)))+.001


class BeadRenderer:
    def __init__(self,data,support):
        self.data=data
        self.speeds=NO_SPEEDS
        self.support=support
        self.key=None
        self.projected=OrderedDict()
        self.history=None
        self.frame=None

    def project_frame(self,f,heads=None):
        rows,tiles=(self.data.rows,self.data.tiles) if heads is None else heads
        # Borrow interpolated rows read-only. They then share the compiled
        # projection signature of the recording's memory-mapped positions.
        if rows.flags.writeable:
            rows = rows.view()
            rows.flags.writeable = False
        return project(rows,tiles,self.ranges,f if heads is None else 1,self.axes,self.center,
                       self.bounds,self.w,self.h,self.support,getattr(self.data,'single_acquisition',False),self.speeds)

    def samples(self,f,heads=None):
        if not 1<=f<=len(self.data.tiles):return np.empty((0,8),'f4'),0
        if heads is not None:return self.project_frame(f,heads)
        if f not in self.projected:
            value=self.project_frame(f)
            self.projected[f]=value
            if len(self.projected)>2*EXPOSURE['beads'][0]+8:self.projected.popitem(last=False)
        else:
            self.projected.move_to_end(f)
        return self.projected[f]

    def prepare_view(self,cam,w,h):
        key=(w,h,cam.height,cam.slab,cam.axes.tobytes(),cam.center.tobytes(),bool(self.speeds.size),cam.performance)
        if key==self.key:return False
        self.w,self.h=w,h
        self.axes=np.ascontiguousarray(cam.axes.copy())
        self.center=np.ascontiguousarray(cam.center.copy())
        self.bounds,self.ranges=self.data.frustum(cam,w,h)
        self.key=key
        self.projected.clear()
        self.frame=None
        return True

    def draw(self,cam,f,w,h,heads=None):
        if self.prepare_view(cam,w,h):
            self.history=np.zeros((h,w,4),'f4')
        length,decay=EXPOSURE['beads']
        length=cam.exposure_frames(length)
        if self.frame is None or not 0<=f-self.frame<=4:
            self.history.fill(0)
            for k in range(max(1,f-length+1),min(len(self.data.tiles)+1,f)):
                deposit(self.history,self.samples(k)[0],decay**(f-1-k))
        else:
            for k in range(self.frame+1,f+1):
                self.history*=np.float32(decay)
                if 1<=k-1<=len(self.data.tiles):deposit(self.history,self.samples(k-1)[0],1.)
                if 1<=k-length<=len(self.data.tiles):deposit(self.history,self.samples(k-length)[0],-decay**(length-1))
        self.frame=f
        # The dim vessel context is formed only by recent measured positions.
        # Its blur applies before painting the opaque heads at native resolution.
        small=cv2.resize(self.history,(max(1,(w+3)//4),max(1,(h+3)//4)),interpolation=cv2.INTER_AREA)
        context=cv2.GaussianBlur(small,(0,0),.84,borderType=cv2.BORDER_CONSTANT)
        context=cv2.resize(context,(w,h),interpolation=cv2.INTER_LINEAR)
        img=backdrop(self.history,context,1.-smooth(2.0,5.7,cam.height))
        points,n=self.samples(f,heads)
        # Increasing camera Z is towards the observer. Nearby current heads must
        # occlude distant ones, independently of the input file or tile order.
        order=np.argsort(points[:,2],kind='stable')
        draw_heads(img,points,order)
        return img,n

