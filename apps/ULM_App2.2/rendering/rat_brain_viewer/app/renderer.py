"""Camera-independent time-indexed point rendering for the whole measured acquisition."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from numba import njit, prange, set_num_threads, config
from speed_colour import NO_SPEEDS, STOPS, TrackSpeeds, pooled_channel, ramp_channel

# Workers own disjoint spans of the output. Empty or rejected points leave
# gaps, which must be closed in input order for deterministic alpha blending.
BLOCK_ROWS = 2048


@njit(cache=True, nogil=True)
def compact_rows(out, starts, counts):
    dest = 0
    for job in range(len(counts)):
        start, count = starts[job], counts[job]
        if dest != start:
            # The destination starts before the source and may overlap it.
            for row in range(count):
                for column in range(out.shape[1]):
                    out[dest+row, column] = out[start+row, column]
        dest += count
    return out[:dest]


HERE = Path(__file__).resolve().parent
FRAMES, LAYERS = 400, 7
# A soft shutter can displace a splat by 6.25 pixels; bilinear deposition adds one more.
SOFT_ROW_MARGIN = 8
ZOOM_START_MM = 1.20
INSPECTION_HEIGHT_MM = .917
# Window length includes the current observation. Decay is applied per acquired frame.
EXPOSURE = {"beads": (28, math.exp(-1/12)), "clean": (36, math.exp(-1/14)), "clear": (20, math.exp(-1/8)), "soft": (48, math.exp(-1/17))}
EXPOSURE["studio"] = EXPOSURE["beads"]
EXPOSURE["macro"] = (28, math.exp(-1/30))
EXPOSURE["spectral"] = (28, math.exp(-1/18))
DEPTH = np.array([-1,-.43/.76,-.24/.76,-.105/.76,.105/.76,.24/.76,.43/.76,1.])
SHADOW = np.array([[130,31,4],[20,29,151],[104,44,133]],'f4')
LIGHT = np.array([[255,218,22],[3,205,255],[187,118,173]],'f4')
DISTANT = np.array([[244,69,142],[79,57,231],[163,66,159]],'f4')
BEAD_DARK = np.array([[146,46,4],[7,41,183],[82,61,129]],'f4')
BEAD_LIGHT = np.array([[255,238,71],[62,240,255],[183,160,193]],'f4')


@dataclass
class Camera:
    center: np.ndarray
    axes: np.ndarray
    height: float
    slab: float = 0.0            # zero uses the entire acquisition depth

    # Spectral flow keeps the eye fixed when a depth is selected.
    focus_offset: float | None = None
    # Macro uses the picked world position even when it is off the optical axis.
    focus_point: tuple[float, float, float] | None = None
    focus_strength: float = 1.
    # Scripted shots focus on their target. Live views can turn off depth
    # effects independently of the cutaway and the physical slice.
    macro_depth: float = 1.
    # A camera belongs to one draw. Exports create a fresh camera even when
    # they share the live viewer's renderer and source arrays.
    performance: bool = False
    # Flow normally uses perspective. The single-view ruler needs constant
    # pixels per mm for the whole volume, including the off-screen image path.
    flow_orthographic: bool = False

    def trail(self, previous):
        """Limit previous observations only. The current frame is always separate."""
        return min(8, previous) if self.performance else previous

    def exposure_frames(self, length):
        return 1 + self.trail(length - 1)

    def copy(self):
        return Camera(self.center.copy(), self.axes.copy(), self.height, self.slab,
                      self.focus_offset, self.focus_point, self.focus_strength, self.macro_depth, self.performance,
                      self.flow_orthographic)

    def orbit(self, yaw, pitch):
        r,u,f = self.axes
        r,f = math.cos(yaw)*r+math.sin(yaw)*f, -math.sin(yaw)*r+math.cos(yaw)*f
        u = math.cos(pitch)*u+math.sin(pitch)*f
        r /= np.linalg.norm(r)
        f = np.cross(r,u); f /= np.linalg.norm(f)
        self.axes = np.stack((r,np.cross(f,r),f))


class Dataset:
    def __init__(self, folder=None):
        self.folder=Path(folder or HERE)
        self.meta=json.loads((self.folder/'scene.json').read_text('utf-8'))
        self.rows=np.load(self.folder/self.meta['points']['file'],mmap_mode='r')
        with np.load(self.folder/self.meta['index']['file']) as index:
            self.frames=index['frames'];self.tiles=index['tiles']
        shape=self.meta['tile_shape'];self.tile=float(self.meta['tile_size'])
        import math
        if (len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape)
                or self.frames.ndim != 1 or len(self.frames) < 2 or self.frames.dtype.kind not in "iu"
                or not len(self.rows) or self.frames[0] != 0 or self.frames[-1] != len(self.rows)
                or self.meta['heads'] != len(self.rows) or self.tiles.dtype.kind not in "iu"
                or self.tiles.shape != (len(self.frames) - 1, math.prod(shape) + 1)
                or not np.array_equal(self.tiles[:, 0], self.frames[:-1])
                or not np.array_equal(self.tiles[:, -1], self.frames[1:])
                or np.any(self.tiles[:, 1:] < self.tiles[:, :-1])):
            raise ValueError("Invalid playback frame or tile index. Restore the cache or start a new Render only run.")
        self.centers=(np.indices(shape).reshape(3,-1).T+.5)*self.tile+self.meta['origin']
        lo,hi=np.array(self.meta['world_bounds'])
        self.single_acquisition=self.meta["blocks"]==1
        self.min_field=max(1.e-7, min(self.meta.get("grid",{}).get("spacing_xyz_mm",[.025]))*2)
        self.corners=np.where(np.indices((2,2,2)).reshape(3,-1).T,hi,lo)

    def home(self, mode, aspect=16/9):
        if mode=='detail':
            v=self.meta['reference']
            return Camera(np.array(v['mid']),np.array(v['axes']),max(v['width']*9/16,v['width']/aspect),v['half_depth'])
        if mode=='front':
            right,up=np.array([.04,1,.10]),np.array([-1.,.04,.06])
        else:
            right,up=np.array([0.,0.,-1.]),np.array([-1.,.13,0.])
        right/=np.linalg.norm(right);up-=right*(up@right);up/=np.linalg.norm(up)
        axes=np.stack([right,up,np.cross(right,up)])
        q=self.corners@axes.T
        low,high=q.min(0),q.max(0)
        return Camera((low+high)/2@axes,axes,max(high[1]-low[1],(high[0]-low[0])/aspect,self.min_field)*1.065)

    def frustum(self, cam, w, h):
        half=cam.slab or float(np.max(np.abs((self.corners-cam.center)@cam.axes[2])))+.001
        bounds=np.array([cam.height*w/h/2,cam.height/2,half])
        # A tile is culled only when its entire box is outside the camera.
        radius=.5*self.tile*np.sum(np.abs(cam.axes),axis=1)
        inside=np.all(np.abs((self.centers-cam.center)@cam.axes.T)<=bounds+radius+1.e-8,axis=1)
        changes=np.flatnonzero(np.diff(np.r_[False,inside,False])).reshape(-1,2)
        return bounds,np.asarray(changes,dtype='i4')

    def pick(self,cam,w,h,frame,x,y,support=None):
        rows=self.rows[self.frames[frame-1]:self.frames[frame]]
        q=(rows['p']-cam.center)@cam.axes.T
        xy=q[:,:2]*[h/cam.height,-h/cam.height]+[w/2,h/2]
        dist=np.linalg.norm(xy-[x,y],axis=1)
        valid=(dist<max(11,h*.021)) & ((abs(q[:,2])<=cam.slab) if cam.slab else True)
        if not valid.any():return None
        candidates=np.flatnonzero(valid)
        score=dist[candidates]+np.minimum(5,abs(q[candidates,2])/cam.height*14)+(rows['hue'][candidates]==2)*2.5
        if support is not None:
            bounds,_=self.frustum(cam,w,h)
            visibility=np.array([track_visibility(rows[i],support)*(.075+.925*focal_weight(q[i,2],bounds))
                                 for i in candidates])
            eligible=visibility>.025
            if not eligible.any():return None
            candidates=candidates[eligible]
            score=score[eligible]+6*(1.-visibility[eligible])
        p=rows[candidates[score.argmin()]]
        return p['p'].astype(float),int(p['uid'])

    def focus_depth(self,cam,w,h,frame,x,y,support):
        """Depth of a repeated track group at the pointer, in camera coordinates."""
        if support is None or not 1<=frame<len(self.frames):return None
        ray=cam.center+((x-w/2)*cam.axes[0]-(y-h/2)*cam.axes[1])*cam.height/h
        radius=float(np.clip(.058*cam.height,.030,.105))
        region=Camera(ray,cam.axes,2*radius,cam.slab)
        bounds,ranges=self.frustum(region,1,1)
        chunks=[self.rows[a:b] for t in range(max(0,frame-9),frame)
                for a,b in self.tiles[t,ranges] if b>a]
        if not chunks:return None
        rows=np.concatenate(chunks)
        q=(rows['p']-ray)@cam.axes.T
        dist2=q[:,0]**2+q[:,1]**2
        selected=(dist2<radius**2)&(abs(q[:,2])<=bounds[2])&(rows['span']>=3)
        ii=np.flatnonzero(selected)
        if len(ii)<3:return None
        # One vote per source track, independent of how many of its samples
        # are in the nine-frame window.
        order=ii[np.lexsort((dist2[ii],rows['uid'][ii]))]
        ids=rows['uid'][order]
        chosen=order[np.r_[True,ids[1:]!=ids[:-1]]]
        weight=focus_votes(rows[chosen],support)*np.exp(-1.8*dist2[chosen]/radius**2)
        depths=q[chosen,2]
        good=weight>.065
        if good.sum()<3:return None
        weight,depths=weight[good],depths[good]
        step=.035
        origin=np.floor(depths.min()/step)*step
        cells=np.rint((depths-origin)/step).astype(int)
        votes=np.bincount(cells,weight)
        axis=origin+np.arange(len(votes))*step
        kernel=np.exp(-.5*(np.arange(-4,5)*step/.060)**2)
        scores=np.convolve(votes,kernel,'full')[4:4+len(votes)]*(.82+.18/(1+(axis/.35)**2))
        best=int(np.argmax(scores))
        rivals=abs(axis-axis[best])>.23
        if rivals.any() and scores[rivals].max()>.90*scores[best]:return None
        near=abs(depths-axis[best])<=.115
        if near.sum()<3:return None
        order=np.argsort(depths[near])
        cdf=np.cumsum(weight[near][order])
        return float(depths[near][order[np.searchsorted(cdf,.5*cdf[-1])]])


@njit(inline='always')
def transform(p,axes,center):
    x=p[0]-center[0];y=p[1]-center[1];z=p[2]-center[2]
    return (x*axes[0,0]+y*axes[0,1]+z*axes[0,2],
            x*axes[1,0]+y*axes[1,1]+z*axes[1,2],
            x*axes[2,0]+y*axes[2,1]+z*axes[2,2])


@njit(inline='always')
def layer(z):
    if z<DEPTH[1]:return 0
    if z<DEPTH[2]:return 1
    if z<DEPTH[3]:return 2
    if z<DEPTH[4]:return 3
    if z<DEPTH[5]:return 4
    if z<DEPTH[6]:return 5
    return 6


@njit(inline='always')
def splat(a,k,x,y,c,amount):
    ix=int(math.floor(x));iy=int(math.floor(y))
    fx=x-ix;fy=y-iy
    for dy in range(2):
        yy=iy+dy
        if yy<0 or yy>=a.shape[1]:continue
        wy=fy if dy else 1-fy
        for dx in range(2):
            xx=ix+dx
            if 0<=xx<a.shape[2]:
                a[k,yy,xx,c]+=amount*wy*(fx if dx else 1-fx)


@njit(inline='always')
def smooth(a,b,value):
    t=min(1.,max(0.,(value-a)/(b-a)))
    return t*t*(3.-2.*t)


@njit(inline='always')
def track_visibility(p,table):
    aligned,seen,straight=table[p['uid']]
    repeat=smooth(5.,58.,aligned)
    agreement=smooth(.26,.81,(aligned+.3)/(seen+2.))
    continuity=smooth(2.,13.,p['span'])*smooth(.42,.83,straight/255.)
    supported=repeat*(.16+.84*agreement)
    alpha=.009+continuity*(.23+.23*agreement)+supported*(.62+.36*continuity)
    if p['hue']==2:
        alpha*=.24 if p['span']>2 else .10
    return min(1.,alpha)


@njit(inline='always')
def focal_weight(z,bounds):
    width=min(.68*bounds[2],max(.33,.46*bounds[1]))
    offset=z/max(.001,width)
    return 1./(1.+offset**4)


@njit(nogil=True,cache=True)
def focus_votes(rows,table):
    votes=np.empty(len(rows),'f4')
    for i,p in enumerate(rows):
        votes[i]=track_visibility(p,table)*(.60 if p['hue']==2 else 1.)
    return votes


@njit(inline='always')
def deposit_colour(target,k,x,y,hue,amount,speed,fraction):
    if not speed:splat(target,k,x,y,hue,amount)
    elif np.isfinite(fraction):
        splat(target,k,x,y,0,amount*(1-fraction))
        splat(target,k,x,y,1,amount*fraction)
    else:splat(target,k,x,y,2,amount)


@njit(inline='always')
def shutter_samples(dx,dy,clear):
    dist=math.hypot(dx,dy)
    shutter=min(.20,2.0/max(.01,dist)) if clear else min(.58,6.25/max(.01,dist))
    return shutter,1+int(shutter*dist)


@njit(nogil=True,cache=True)
def deposit_frame(target,rows,tiled,ranges,f,axes,center,bounds,detail,weight,clear,clean,table,speeds=NO_SPEEDS,
                  measured_rows=None, image_height=0, row_offset=0):
    if f<1 or f>len(tiled):return 0
    local_height,w=target.shape[1:3]
    h=image_height or local_height
    sx=w/(2*bounds[0]); sy=h/(2*bounds[1])
    count=0
    for a,b in ranges:
        for i in range(tiled[f-1,a],tiled[f-1,b]):
            p=rows[i]
            x,y,z=transform(p['p'],axes,center)
            if abs(x)>bounds[0] or abs(y)>bounds[1] or abs(z)>bounds[2]:continue
            count+=1
            gx=w*.5+x*sx-.5;gy=h*.5-y*sy-.5
            if image_height and (gy < row_offset-SOFT_ROW_MARGIN or gy > row_offset+local_height+SOFT_ROW_MARGIN):
                continue
            k=layer(z/bounds[2]); hue=p['hue'];support=p['support']/255.
            span=min(1.,max(0.,(int(p['span'])-3)/27.))
            amount=(.54+1.1*support)*(.63+.37*span)*weight
            amount*=detail+(1-detail)*(.16+.84*support)*(.52+.48*span)
            if hue==2:amount*=.25 if p['span']==1 else .48
            if clean:
                visibility=track_visibility(p,table)
                focus=focal_weight(z,bounds)
                amount*=visibility*(.15+.85*focus)
                if visibility<.014:continue
            speed=speeds.size!=0
            fraction=0.
            if speed:
                v=speeds[p['uid']]
                fraction=min(1.,v/STOPS[-1]) if np.isfinite(v) else np.nan
                # Preserve the original optical mass and change its pigment only.
                amount*=1.45 if hue==1 else (.43 if hue==2 else 1.)
            if detail>.08 and p['prev']>=0:
                previous=rows[p['prev']]['p'] if measured_rows is None else measured_rows[p['prev']]['p']
                px,py,pz=transform(previous,axes,center)
                if abs(px)<=bounds[0] and abs(py)<=bounds[1] and abs(pz)<=bounds[2]:
                    dx=(x-px)*sx;dy=(py-y)*sy
                    shutter,steps=shutter_samples(dx,dy,clear)
                    if steps>1:
                        for s in range(steps):
                            t=s*shutter/(steps-1)
                            deposit_colour(target,k,gx-dx*t,gy-dy*t-row_offset,hue,amount/steps,speed,fraction)
                        continue
            deposit_colour(target,k,gx,gy-row_offset,hue,amount,speed,fraction)
    return count


@njit(nogil=True,parallel=True,cache=True)
def rebuild(lanes,rows,tiles,ranges,frame,axes,center,bounds,detail,history,decay,clear,clean,table,speeds=NO_SPEEDS):
    for j in prange(len(lanes)):
        first=max(1,frame-history+1)
        for f in range(first+j,frame+1,len(lanes)):
            deposit_frame(lanes[j],rows,tiles,ranges,f,axes,center,bounds,detail,decay**(frame-f),clear,clean,table,speeds)


@njit(cache=True)
def tiles_in_band(ranges, tile_y, reach, top, bottom):
    """Keep contiguous tile runs that can deposit light in these image rows."""
    kept = np.empty((len(tile_y), 2), np.int32)
    count = 0
    for left, right in ranges:
        start = -1
        for tile in range(left, right):
            if top-reach <= tile_y[tile] <= bottom+reach:
                if start < 0:
                    start = tile
            elif start >= 0:
                kept[count, 0], kept[count, 1] = start, tile
                count += 1
                start = -1
        if start >= 0:
            kept[count, 0], kept[count, 1] = start, right
            count += 1
    return kept[:count]


@njit(nogil=True, parallel=True, cache=True)
def rebuild_soft(optical, rows, tiles, ranges, frame, axes, center, bounds, detail, history, decay,
                 table, speeds, tile_y, reach, lanes):
    """Rebuild disjoint screen bands while preserving each pixel's original order of addition."""
    _, h, w, _ = optical.shape
    band_height = 16
    first = max(1, frame-history+1)
    for band in prange((h+band_height-1)//band_height):
        top = int(band)*band_height
        bottom = min(h, top+band_height)
        output = optical[:, top:bottom]
        output.fill(0)
        band_ranges = tiles_in_band(ranges, tile_y, reach, top, bottom)
        if not len(band_ranges):
            continue
        # Accumulate the same temporal lanes as rebuild(), with one band of scratch per worker.
        partial = np.empty((LAYERS, bottom-top, w, 3), np.float32)
        for lane in range(min(lanes, frame-first+1)):
            target = output if lane == 0 else partial
            if lane:
                partial.fill(0)
            for f in range(first+lane, frame+1, lanes):
                deposit_frame(target, rows, tiles, band_ranges, f, axes, center, bounds, detail,
                              decay**(frame-f), False, False, table, speeds, None, h, top)
            if lane:
                for plane in range(LAYERS):
                    output[plane] += partial[plane]


@njit(nogil=True,parallel=True,cache=True)
def material(fine,broad,fog,detail,clear,clean,speed=False):
    layers,h,w,_=fine.shape
    rgb=np.empty((h,w,3),np.float32)
    reach=np.empty((layers,h,w),np.float32)
    for y in prange(h):
        above=max(0,y-1);below=min(h-1,y+1)
        for x in range(w):
            left=max(0,x-1);right=min(w-1,x+1)
            xn=2*(x+.5)/w-1;yn=2*(y+.5)/h-1
            vignette=1-.12*(xn*xn+yn*yn)
            g=1-math.exp(-35*fog[y,x,0]); b=1-math.exp(-45*fog[y,x,1]); u=1-math.exp(-35*fog[y,x,2])
            ambience=(.055+.075*detail) if clear else (.48+.52*detail)
            r=(12+21*detail+ambience*(102*g+40*b+63*u))*vignette
            gr=(9+8*detail+ambience*(34*g+46*b+27*u))*vignette
            bl=(27+37*detail+ambience*(84*g+125*b+73*u))*vignette
            if clean:
                r=(9+10*detail+5*g+3*u)*vignette
                gr=(10+4*detail+3*b)*vignette
                bl=(21+13*detail+6*b+5*u)*vignette
            if speed:
                a,bm,u=fog[y,x]
                haze_mass=(1-math.exp(-35*(a+bm+u)))*(.03 if clean else .42*ambience)
                r=((9+10*detail if clean else 12+21*detail)+haze_mass*pooled_channel(a,bm,u,0))*vignette
                gr=((10+4*detail if clean else 9+8*detail)+haze_mass*pooled_channel(a,bm,u,1))*vignette
                bl=((21+13*detail if clean else 27+37*detail)+haze_mass*pooled_channel(a,bm,u,2))*vignette
            blue_weight=1. if speed else 1.45
            unknown_weight=1. if speed else .43
            for k in range(layers):
                focus=1-abs((DEPTH[k]+DEPTH[k+1])*.5)*.884
                m0=broad[k,y,x,0];m1=blue_weight*broad[k,y,x,1];m2=unknown_weight*broad[k,y,x,2]
                mass=m0+m1+m2
                fm=fine[k,y,x,0]+blue_weight*fine[k,y,x,1]+unknown_weight*fine[k,y,x,2]
                broad_weight=.44 if clear else .66
                alpha=(1-math.exp(-29*(broad_weight*mass+(1.-broad_weight)*fm)))*(.72+.27*focus)
                if clean:
                    density=26*(.49*mass+.51*fm)
                    alpha=(1-math.exp(-density))*(.14+.86*density/(density+.22))*(.71+.29*focus)
                reach[k,y,x]=1-alpha
                if alpha<.0001:continue
                dx=0.;dy=0.;bx=0.;by=0.
                for c in range(3):
                    wt=blue_weight if c==1 else (unknown_weight if c==2 else 1.)
                    dx+=wt*(broad[k,y,right,c]-broad[k,y,left,c])
                    dy+=wt*(broad[k,below,x,c]-broad[k,above,x,c])
                    bx+=wt*(fine[k,y,right,c]-fine[k,y,left,c])
                    by+=wt*(fine[k,below,x,c]-fine[k,above,x,c])
                ridge=math.tanh(85*(.6*dx+.8*dy)/(1+31*mass))
                bumps=math.tanh(29*(.6*bx+.8*by)/(1+24*fm))
                texture=max(-.8,min(1.6,(fm-mass)/(mass+.014)))
                light=max(.05,min(1.,.45+.30*ridge+.20*(1-math.exp(-18*mass))+focus*(.15*texture+.27*bumps)))
                if clean:
                    light=max(.10,min(1.,.58+.23*ridge+.13*(1-math.exp(-18*mass))+focus*(.12*texture+.21*bumps)))
                if clear:
                    m0=.40*m0+.60*fine[k,y,x,0]
                    m1=.40*m1+.60*blue_weight*fine[k,y,x,1]
                    m2=.40*m2+.60*unknown_weight*fine[k,y,x,2]
                haze=(1-focus)**1.4*(.11 if clear else .51)
                if speed:
                    for c in range(3):
                        dye=pooled_channel(m0,m1,m2,c)
                        value=(1.-haze)*dye*(.42+.71*light)+haze*(.84*dye+(13 if c==2 else 8))
                        if c==0:r+=(value-r)*alpha
                        elif c==1:gr+=(value-gr)*alpha
                        else:bl+=(value-bl)*alpha
                    continue
                m0*=math.sqrt(m0);m1*=math.sqrt(m1);m2*=math.sqrt(m2)
                if detail<.95:
                    largest=max(m0,m1,m2,1.e-15)
                    m0*=detail+(1-detail)*m0/largest
                    m1*=detail+(1-detail)*m1/largest
                    m2*=detail+(1-detail)*m2/largest
                total=max(1.e-15,m0+m1+m2)
                for c in range(3):
                    l0=SHADOW[0,c]+light*(LIGHT[0,c]-SHADOW[0,c])
                    l1=SHADOW[1,c]+light*(LIGHT[1,c]-SHADOW[1,c])
                    l2=SHADOW[2,c]+light*(LIGHT[2,c]-SHADOW[2,c])
                    value=((1-haze)*(m0*l0+m1*l1+m2*l2)+haze*(m0*DISTANT[0,c]+m1*DISTANT[1,c]+m2*DISTANT[2,c]))/total
                    if c==0:r=r+(value-r)*alpha
                    elif c==1:gr=gr+(value-gr)*alpha
                    else:bl=bl+(value-bl)*alpha
            rgb[y,x,0]=r;rgb[y,x,1]=gr;rgb[y,x,2]=bl
            remaining=1.
            for k in range(layers-1,-1,-1):
                transmission=reach[k,y,x]
                reach[k,y,x]=remaining
                remaining*=transmission
    return rgb,reach


@njit(inline='always')
def grain_life(age,detail,clear):
    if not age:return 1.
    decay=(1.5+1.5*detail) if clear else (2.5+3.5*detail)
    return (.25+.45*detail)*math.exp(-(age-1)/decay)


@njit(inline='always')
def grain_appearance(p,zn,design,detail,age,life,clear,clean,visibility,focus,single_acquisition,w,h):
    blur=min(1.,max(0.,(abs(zn)-.0987)/.8158))**1.27
    if clear:blur*=.16
    support=p['support']/255.;span=min(1.,max(0.,(int(p['span'])-3)/27.))
    uid=np.uint64(p['uid']);seed=(uid*1664525+1013904223)//8192%4096/4095.
    hue=p['hue']
    radius=(3.25+1.45*support+1.70*span+1.60*seed)*design
    if clear:radius*=.84
    radius=max(1.05-.28*detail,radius*(1 if age==0 else .70+.11*math.exp(-age/5.))+min(20.,12*design)*blur)
    if clear:radius=min(radius,max(5.,11*max(w,h)/1280))
    if clean:radius*=.70+.30*focus
    if hue==2:radius=max(.60,radius*.73)
    opacity=(.88+.12*support)*life/(1+3*blur)
    opacity*=detail+(1-detail)*(.26+.74*support)*(.60+.40*span)
    if hue==2:opacity*=.38 if p['span']==1 else .52
    if clean:opacity*=visibility*(.075+.925*focus)
    floor=0.
    if single_acquisition and age==0:
        radius=max(radius,(2.1 if hue==2 else 2.6)*max(.80,h/720.))
        floor=(.72 if hue==2 else .90)*(.85+.15*focus)
    return radius,blur,opacity,floor


@njit(nogil=True,cache=True)
def grains(img,reach,rows,tiled,ranges,f,axes,center,bounds,detail,clear,clean,table,single_acquisition=False,speeds=NO_SPEEDS,head_rows=None,head_offsets=None):
    h,w=img.shape[:2];ny,nx=reach.shape[1:]
    ppm=h/(2*bounds[1]); design=ppm/(1280/2.18)
    past=round(1+5*detail) if clear else round(2+16*detail)
    shown=0
    for age in range(past,-1,-1):
        frame=f-age
        if frame<1 or frame>len(tiled):continue
        life=grain_life(age,detail,clear)
        points=head_rows if age==0 and head_rows is not None else rows
        offsets=head_offsets if age==0 and head_offsets is not None else tiled[frame-1]
        for start,end in ranges:
            for i in range(offsets[start],offsets[end]):
                p=points[i];single=p['span']==1
                if age and single:continue
                x,y,z=transform(p['p'],axes,center)
                if abs(x)>bounds[0] or abs(y)>bounds[1] or abs(z)>bounds[2]:continue
                if age==0:shown+=1
                visibility=1.;focus=1.
                if clean:
                    visibility=track_visibility(p,table)
                    if visibility<.021 and not (single_acquisition and age==0):continue
                    focus=focal_weight(z,bounds)
                x=x*ppm+w/2;y=h/2-y*ppm
                zn=z/bounds[2]
                hue=p['hue']
                rad,blur,opacity,floor=grain_appearance(p,zn,design,detail,age,life,clear,clean,visibility,
                                                       focus,single_acquisition,w,h)
                j=min(nx-1,max(0,int(x*nx/w)));k=min(ny-1,max(0,int(y*ny/h)))
                a0=max(floor,opacity*reach[layer(zn),k,j])
                if a0<.014:continue
                tint=(0.,0.,0.)
                if speeds.size:
                    v=speeds[p['uid']]/STOPS[-1]
                    tint=(ramp_channel(v,0),ramp_channel(v,1),ramp_channel(v,2))
                for yy in range(max(0,int(y-rad)),min(h,int(y+rad)+1)):
                    v=(yy+.5-y)/rad
                    for xx in range(max(0,int(x-rad)),min(w,int(x+rad)+1)):
                        u=(xx+.5-x)/rad;q=u*u+v*v
                        if q>=1:continue
                        nz=math.sqrt(1-q)
                        l=.10+.89*max(0.,-.47*u-.58*v+.61*nz)
                        edge=min(1.,(1-math.sqrt(q))*rad/(.65+rad*blur*.46))
                        alpha=a0*edge*(1-blur*q*.63)
                        if age:alpha*=.67+.33*nz
                        for c in range(3):
                            value=BEAD_DARK[hue,c]+l*(BEAD_LIGHT[hue,c]-BEAD_DARK[hue,c])
                            value+=.32*blur*(DISTANT[hue,c]-value)
                            if speeds.size:
                                value=tint[c]*(.47+.69*l)
                                value+=.32*blur*(.84*tint[c]+(13 if c==2 else 8)-value)
                            img[yy,xx,c]+=alpha*(value-img[yy,xx,c])
    return shown


def blur_widths(focal_pixels,look):
    widths=[]
    for k in range(LAYERS):
        depth=abs((DEPTH[k]+DEPTH[k+1])/2)
        if look=='clean':
            sf=min(2.1,max(.37,(.55+.16*depth**2)*focal_pixels))
            sb=min(5.,max(.65,(1.85+1.18*depth**2)*focal_pixels))
        elif look=='clear':
            sf=min(2.4,max(.30,(.44+.30*depth**2)*focal_pixels))
            sb=min(6.,max(.56,(2.0+1.35*depth**2)*focal_pixels))
        else:
            sf=max(.45,(.78+1.8*depth**2)*focal_pixels)
            sb=max(.78,(3.4+4.1*depth**2)*focal_pixels)
        widths.append((min(9.,sf),min(16.,sb)))
    return widths,min(28.,max(3.1,13.8*focal_pixels))


class Renderer:
    def __init__(self, data, lighting_backend="auto", adaptive_zoom=True, soft_backend="auto", bead_backend="auto", layer_backend="auto"):
        self.data=data
        self.full_dataset=getattr(data,'full_dataset',data)
        self.key=None;self.frame=-1000;self.optical=None
        self.no_support=np.empty((0,3),'u1')
        self.support=None
        self.track_speeds=TrackSpeeds()
        self.macro=None
        # The illumination field belongs to the full recording, not the GPU viewport.
        self.macro_field=None
        self.spectral=None
        self.beads=None
        if bead_backend not in ('auto','gpu','warp','cpu'):raise ValueError('Unknown close-up backend')
        self.bead_backend=bead_backend
        self.gpu_beads=None
        self.bead_error=None
        if layer_backend not in ('auto','gpu','warp','cpu'):raise ValueError('Unknown layer backend')
        self.layer_backend=layer_backend
        self.layer_device=None
        self.layer_error=None
        self.soft_history_error=None
        self.resident_lighting=None;self.resident_error=None
        self.lighting=None;self.lighting_backend=lighting_backend;self.lighting_error=None
        if soft_backend not in ('auto','cpu','gpu'):raise ValueError('Unknown soft-light backend')
        self.soft_backend=soft_backend;self.soft_device=None;self.soft_error=None
        self.adaptive_zoom=adaptive_zoom
        self.device_label="CPU";self.device_kind="cpu"
        self.threads=min(6,config.NUMBA_NUM_THREADS,os.cpu_count() or 1)

    def release_inactive(self, look):
        """Drop unused display resources after detaching the live display texture."""
        layered = look in ("clear", "clean", "soft")
        for attr, keep in (
            ("resident_lighting", look == "studio"), ("lighting", look == "studio"),
            ("gpu_beads", look == "beads"), ("beads", look in ("beads", "studio")),
            ("macro", look == "macro"), ("spectral", look == "spectral"),
            ("layer_device", layered), ("soft_device", look == "soft"),
        ):
            engine = getattr(self, attr)
            if engine is not None and not keep:
                device = getattr(engine, "device", engine)
                if device is not None and hasattr(device, "close"):
                    device.close()
                setattr(self, attr, None)
        if not layered:
            self.optical = self.key = None

    def use_source(self,data):
        if data is self.data:return
        self.data=data
        self.key=None;self.optical=None
        for engine in (self.beads,self.gpu_beads,self.lighting,self.resident_lighting):
            if engine is not None:
                engine.data=data
                engine.key=None;engine.frame=None;engine.projected.clear()

    def draw(self, cam, frame, w, h, look="studio", light_side="left", navigating=False,colour='direction',heads=None,*,direct=False,branch_labels=None):
        set_num_threads(self.threads); cv2.setNumThreads(2)
        if colour not in ('direction','speed'):raise ValueError('Unknown microbubble colour mode')
        speed=colour=='speed'
        speeds=self.track_speeds.for_source(self.data) if speed else NO_SPEEDS
        history,decay=EXPOSURE[look]
        history=cam.exposure_frames(history)
        clean=look=="clean"
        clear=look!="soft"
        if look in ("studio","beads","clean","spectral","macro") and self.support is None:
            from visibility import evidence
            self.support=evidence(self.full_dataset)
        self.device_label="CPU";self.device_kind="cpu"
        if look=="macro":
            from cinematic import MacroRenderer, NO_LABELS
            if self.macro is None:
                self.macro=MacroRenderer(self.full_dataset,self.bead_backend,field=self.macro_field)
                self.macro_field=self.macro.field
            labels=NO_LABELS if branch_labels is None else branch_labels
            result=self.macro.draw(self.data,self.support,speeds,labels,cam,frame,heads,w,h,direct)
            self.device_label=self.macro.device.label
            self.device_kind=self.macro.device.backend
            return result
        if look=="spectral":
            if self.spectral is None:
                from spectral_flow import SpectralRenderer
                self.spectral=SpectralRenderer(self.bead_backend)
            result=self.spectral.draw(self.data,self.support,speeds,cam,frame,heads,w,h,direct)
            if self.spectral.device:
                self.device_label=self.spectral.device.label
                self.device_kind=self.spectral.device.backend
            return result
        if look=="beads" and self.bead_backend!='cpu' and self.bead_error is None:
            try:
                if self.gpu_beads is None:
                    from bead_gpu import GpuBeadRenderer
                    self.gpu_beads=GpuBeadRenderer(self.data,self.support,self.bead_backend)
                self.gpu_beads.speeds=speeds
                result=self.gpu_beads.draw(cam,frame,w,h,heads,direct=direct)
                self.device_label=self.gpu_beads.device.label
                self.device_kind=self.gpu_beads.device.backend
                return result
            except (OSError,RuntimeError) as error:
                if self.bead_backend!='auto':raise
                if self.gpu_beads is not None:self.gpu_beads.device.close()
                self.gpu_beads=None
                self.bead_error=str(error)
        if look=="studio" and self.resident_error is None and (HERE/"studio_d3d11.dll").is_file():
            try:
                if self.resident_lighting is None:
                    from studio_gpu import ResidentLighting
                    self.resident_lighting=ResidentLighting(self.data,self.support,self.lighting_backend,self.adaptive_zoom)
                engine=self.resident_lighting
                engine.speeds=speeds
                result=engine.draw(cam,frame,w,h,light_side,heads=heads,direct=direct)
                self.device_label=engine.device.label
                self.device_kind=engine.device.backend
                return result
            except (OSError,RuntimeError,ImportError,AttributeError) as error:
                # The portable reference renderer retains the entire exposure on older drivers.
                self.resident_error=str(error)
                if self.resident_lighting is not None:self.resident_lighting.device.close()
                self.resident_lighting=None
        if look=="studio" and self.lighting_error is None:
            try:
                if self.lighting is None:
                    from lighting import LightingRenderer
                    self.lighting=LightingRenderer(self.data,self.support,self.lighting_backend,self.adaptive_zoom)
                self.lighting.speeds=speeds
                result=self.lighting.draw(cam,frame,w,h,light_side,navigating,heads)
                self.device_label=self.lighting.device.label
                self.device_kind=self.lighting.device.backend
                return result
            except (OSError,RuntimeError) as error:
                if self.lighting_backend!="auto":raise
                self.lighting_error=str(error)
        if look=="studio":
            self.device_label="CPU · Microbubble close-up (side lighting unavailable)"
            look="beads"
        if look=="beads":
            if self.beads is None:
                from beads import BeadRenderer
                self.beads=BeadRenderer(self.data,self.support)
            self.beads.speeds=speeds
            return self.beads.draw(cam,frame,w,h,heads)
        style=(clear,clean,self.support if clean else self.no_support)
        bounds,ranges=self.data.frustum(cam,w,h)
        axes=np.ascontiguousarray(cam.axes);center=np.ascontiguousarray(cam.center)
        detail=float(np.clip((5.7-cam.height)/4.47,0.,1.))
        # At a brain-wide field of view the smallest branches occupy only a few pixels.
        down=2 if clear or cam.height>=4.3 else (3 if cam.height>=2.4 else 4)
        # Reduce the soft-light convolution grid, keeping head projection at output size.
        if cam.performance and look == "soft":
            down = min(5, down + 1)
        elif cam.performance and clear and (self.layer_backend in ("warp", "cpu") or self.layer_error is not None):
            # Software convolution dominates frame time. Only the distant
            # light field is coarser. The resolved grains keep their pixel grid.
            down = 4
        sh,sw=(h+down-1)//down,(w+down-1)//down
        gain=(sw/(bounds[0]*2)/(320/2.18))**2*(.55+.45*detail)
        if clear:gain*=1.4
        if clean:gain*=1.30+.08*detail
        focal_pixels=sw/(bounds[0]*2)/(320/2.18)
        soft_gpu = look == 'soft' and self.soft_backend != 'cpu' and self.layer_backend in ('auto','gpu')
        sharp_gpu = look in ('clean','clear') and self.layer_backend != 'cpu'
        if (soft_gpu and self.soft_history_error is None) or (sharp_gpu and self.layer_error is None):
            try:
                if self.layer_device is None:
                    from layer_gpu import LayerRenderer
                    self.layer_device=LayerRenderer(self.layer_backend)
                table=self.no_support if soft_gpu or self.support is None else self.support
                result=self.layer_device.draw(self.data,cam,frame,w,h,look,bounds,ranges,detail,gain,
                                              focal_pixels,(sh,sw),table,speeds,heads,direct=direct)
                self.device_label=self.layer_device.label
                self.device_kind=self.layer_device.backend
                return result
            except (OSError,RuntimeError) as error:
                if sharp_gpu and self.layer_backend!='auto':raise
                if self.layer_device is not None:self.layer_device.close()
                self.layer_device=None
                if soft_gpu:
                    self.soft_history_error=str(error)
                else:
                    self.layer_error=str(error)
        key=(look,colour,w,h,cam.height,cam.slab,axes.tobytes(),center.tobytes(),history,sw,sh)
        args=(self.data.rows,self.data.tiles,ranges)
        if key!=self.key or not 0<=frame-self.frame<=4:
            if look == 'soft' and hasattr(self.data, 'centers') and hasattr(self.data, 'tile'):
                optical = np.empty((LAYERS, sh, sw, 3), np.float32)
                pixels_per_mm = sh/(2*bounds[1])
                tile_y = sh*.5 - ((self.data.centers-center) @ axes[1])*pixels_per_mm - .5
                # Project the full tile onto screen Y. The extra margin admits shutter trails
                # from neighbouring tiles that can still deposit light inside this band.
                tile_radius = .5*self.data.tile*np.abs(axes[1]).sum()
                reach = (tile_radius+1.e-8)*pixels_per_mm + SOFT_ROW_MARGIN
                rebuild_soft(optical, *args, frame, axes, center, bounds, detail, history, decay,
                             self.no_support, speeds, tile_y, reach, self.threads)
                self.optical = optical
            else:
                lanes=np.zeros((self.threads,LAYERS,sh,sw,3),'f4')
                rebuild(lanes,*args,frame,axes,center,bounds,detail,history,decay,*style,speeds)
                self.optical=lanes.sum(0)
        else:
            for f in range(self.frame+1,frame+1):
                self.optical*=decay
                deposit_frame(self.optical,*args,f,axes,center,bounds,detail,1.,*style,speeds)
                deposit_frame(self.optical,*args,f-history,axes,center,bounds,detail,-decay**history,*style,speeds)
        self.key=key;self.frame=frame
        optical=self.optical
        if heads is None:
            head_rows,head_offsets=self.data.rows,self.data.tiles[frame-1]
        else:
            head_rows,head_offsets=heads.rows,heads.tiles[0]
            # Replace the current contribution in the displayed exposure only.
            # The rolling history always contains measured positions.
            optical=self.optical.copy()
            deposit_frame(optical,*args,frame,axes,center,bounds,detail,-1.,*style,speeds)
            deposit_frame(optical,head_rows,heads.tiles,ranges,1,axes,center,bounds,detail,1.,
                          *style,speeds,self.data.rows)
        single_file=getattr(self.data,'single_acquisition',False)
        if look=='soft' and self.soft_backend!='cpu' and self.soft_error is None:
            try:
                if self.soft_device is None:
                    from soft_lighting import SoftDevice
                    self.soft_device=SoftDevice()
                result=self.soft_device.draw(optical,gain,focal_pixels,*args,frame,axes,center,
                                             bounds,w,h,detail,single_file,speeds,head_rows,head_offsets)
                self.device_label=self.soft_device.label;self.device_kind='gpu'
                return result
            except (OSError,RuntimeError) as error:
                if self.soft_backend=='gpu':raise
                if self.soft_device is not None:self.soft_device.close()
                self.soft_device=None;self.soft_error=str(error)
        raw=np.maximum(optical,0.)*np.float32(gain)
        fine=np.empty_like(raw);broad=np.empty_like(raw)
        widths,fog_width=blur_widths(focal_pixels,look)
        for k,(sf,sb) in enumerate(widths):
            cv2.GaussianBlur(raw[k],(0,0),sf,dst=fine[k],borderType=cv2.BORDER_CONSTANT)
            cv2.GaussianBlur(raw[k],(0,0),sb,dst=broad[k],borderType=cv2.BORDER_CONSTANT)
        fog=cv2.GaussianBlur(raw.sum(0),(0,0),fog_width,borderType=cv2.BORDER_CONSTANT)
        base,reach=material(fine,broad,fog,detail,clear,clean,speed)
        img=cv2.resize(base,(w,h),interpolation=cv2.INTER_LINEAR)
        n=grains(img,reach,*args,frame,axes,center,bounds,detail,*style,single_file,speeds,head_rows,head_offsets)
        return np.uint8(np.clip(img,0,255)),n
