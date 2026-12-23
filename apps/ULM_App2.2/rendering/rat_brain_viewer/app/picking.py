"""Find the measured location contributing to the pixel the user actually saw."""
import math

import numpy as np

from beads import project
from lighting import closeup_strength, separate_zoomed_heads, studio_trail
from renderer import Camera, EXPOSURE, focus_votes


def ink_under_pointer(rgb,x,y,tolerance,background=(17,15,31)):
    h,w=rgb.shape[:2]
    radius=math.ceil(tolerance)
    left=max(0,int(x)-radius);top=max(0,int(y)-radius)
    crop=rgb[top:min(h,int(y)+radius+1),left:min(w,int(x)+radius+1)].astype('i2')
    if not crop.size:return None
    # All looks use a dark background. Snap a few logical pixels to the
    # nearest visible mark, including small antialiased points in the overview.
    strength=(crop-background).max(axis=2)
    yy,xx=np.nonzero(strength>=9)
    dist=(xx+left+.5-x)**2+(yy+top+.5-y)**2
    keep=np.flatnonzero(dist<=tolerance*tolerance)
    if not len(keep):return None
    i=keep[np.argmin(dist[keep]+.25*(1-np.minimum(1.,strength[yy[keep],xx[keep]]/100.)))]
    r,g,b=crop[yy[i],xx[i]]
    hue=0 if r>b+12 else (1 if b>r+12 and g>r+3 else -1)
    return left+xx[i]+.5,top+yy[i]+.5,hue


def pick_displayed(data,cam,frame,rgb,x,y,tolerance,look,table,preview=False,colour='direction',heads=None,
                   *,current_track=False,exact_position=False,viewport=None):
    """Find a focus point and its frame, or the exact track ID of a visible current head."""
    if viewport is not None:
        # VTK stretches the background to the physical viewport. Invert that
        # mapping only for bubbles, never for surface or projected measurements.
        sx, sy = rgb.shape[1]/viewport[0], rgb.shape[0]/viewport[1]
        x, y, tolerance = x*sx, y*sy, tolerance*max(sx, sy)
    if look=="spectral":
        from spectral_flow import BACKGROUND, pick
        hit=ink_under_pointer(rgb,x,y,tolerance,BACKGROUND)
        if hit is None:return None
        return pick(data,cam,frame,heads,table,rgb.shape[1],rgb.shape[0],
                    x,y,tolerance,hit,current_track)
    if look=="macro":
        from cinematic import pick
        return pick(data,cam,frame,heads,table,rgb,x,y,tolerance,current_track,
                    speed=colour=="speed")
    hit=ink_under_pointer(rgb,x,y,tolerance)
    if hit is None:return None
    x,y,tone=hit
    # Only the direction view encodes the measured axial sign in the pixel colour.
    if colour=='speed':tone=-1
    h,w=rgb.shape[:2];ppm=h/cam.height
    bounds,_=data.frustum(cam,w,h)
    ray=cam.center+((x-w/2)*cam.axes[0]-(y-h/2)*cam.axes[1])/ppm
    single_acquisition=getattr(data,'single_acquisition',False)
    glyph_radius=min(7.7*ppm/(1280/2.18),26*max(w,h)/1280)
    if single_acquisition:glyph_radius=max(glyph_radius,2.6*max(.80,h/720.))
    extent=glyph_radius+tolerance+2.
    region=Camera(ray,cam.axes,2*extent/ppm,cam.slab)
    _,ranges=data.frustum(region,1,1)
    if not len(ranges):return None
    glyphs=look in ('studio','beads') and table is not None
    zoom=closeup_strength(cam.height) if look=='studio' else 0.
    trail,decay=studio_trail(zoom) if look=='studio' else (EXPOSURE[look][0]-1,EXPOSURE[look][1])
    trail=cam.trail(trail)
    best=0.;selected=None;transmission=1.
    if current_track:
        ages=()
    else:
        ages=((age,decay**(age-1)*min(1.,trail-age+1)) for age in range(1,min(math.ceil(trail),frame-1)+1))
    for age,weight in [(0,1.),*ages]:
        source=frame-age
        if age==0 and heads is not None:
            rows_at_frame,tiles,slot=heads.rows,heads.tiles,1
        else:
            rows_at_frame,tiles,slot=data.rows,data.tiles,source
        if glyphs:
            row_indices=None
            if current_track or exact_position:
                spans=tiles[slot-1,ranges]
                row_indices=np.empty(int((spans[:,1]-spans[:,0]).sum()),dtype=np.intp)
            pts,_=project(rows_at_frame,tiles,ranges,slot,cam.axes,cam.center,bounds,w,h,table,single_acquisition,
                          row_indices=row_indices)
            if not len(pts):continue
            if zoom>0:separate_zoomed_heads(pts,cam.height,cam.slab,zoom)
            radius=pts[:,3] if age==0 else np.maximum(.63,.94*(1.-.16*zoom)*pts[:,3])
            distance=np.hypot(pts[:,0]-x,pts[:,1]-y)
            ix=np.flatnonzero(distance<radius+.5)
            if not len(ix):continue
            if age==0:ix=ix[np.argsort(-pts[ix,2],kind='stable')]
            pts=pts[ix];distance=distance[ix];radius=radius[ix]
            coverage=np.clip(radius+.5-distance,0.,1.)
            if age==0:
                alpha=coverage*pts[:,5]
                through=np.cumprod(np.r_[1.,1.-alpha])
                contribution=alpha*through[:-1]
                transmission=through[-1]
            else:
                mass=weight*coverage*pts[:,4]*np.where(pts[:,6]==1,2.3,1.65)
                contribution=transmission*(-np.expm1(-2.2*mass))
            score=contribution*(1.-.18*np.minimum(1.,distance/radius))
            score*=np.where((tone<0)|(pts[:,6]==tone),1.,.30)
            j=int(score.argmax())
            if score[j]>best:
                if current_track:
                    return int(rows_at_frame[row_indices[ix[j]]]['uid'])
                best=score[j]
                if exact_position:
                    # Read the original sample to avoid converting rounded display
                    # coordinates back into physical units for a measurement.
                    selected=rows_at_frame[row_indices[ix[j]]]['p'].astype(float),source
                else:
                    px,py,z=pts[j,:3]
                    selected=cam.center+(px-w/2)*cam.axes[0]/ppm-(py-h/2)*cam.axes[1]/ppm+z*cam.axes[2],source
            if transmission<.001:break
        else:
            # Volume styles blend real localizations over several frames.
            chunks=[rows_at_frame[a:b] for a,b in tiles[slot-1,ranges] if a<b]
            if not chunks:continue
            rows=np.concatenate(chunks);q=(rows['p']-ray)@cam.axes.T
            dist=np.hypot(q[:,0],q[:,1])*ppm
            ix=np.flatnonzero((dist<=extent)&(abs(q[:,2])<=bounds[2]))
            if not len(ix):continue
            rows=rows[ix]
            score=weight*np.exp(-2*(dist[ix]/max(tolerance,2.))**2)*np.where((tone<0)|(rows['hue']==tone),1.,.3)
            if look=='clean' and table is not None:score*=focus_votes(rows,table)
            j=int(score.argmax())
            if score[j]>best:
                if current_track:
                    return int(rows['uid'][j])
                best=score[j];selected=rows['p'][j].astype(float),source
    return selected
