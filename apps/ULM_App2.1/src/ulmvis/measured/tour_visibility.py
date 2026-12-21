"""Measure separation in the rendered close-up, including the displayed trails."""
import math
import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter1d


def visible_fork(rgb, target, perspective=False):
    """Count radii where all neighbouring arms have a visibly darker gap."""
    h,w=rgb.shape[:2]
    axes=np.asarray(target.axes)
    q=(np.asarray(target.paths)-target.center)@axes.T
    if perspective:
        magnification=1.-q[:,:,2:]*(2.*math.tan(math.radians(25.))/target.height)
        if np.min(magnification)<=0:return 0
        q=q/magnification
    xy=q[:,:,:2]*h/target.height
    lengths=np.linalg.norm(xy,axis=2)
    reach=float(lengths[:,-1].min())
    if reach<16:return 0
    # Sample rings about the actual junction, which lies on the optical axis.
    energy=rgb.max(axis=2).astype(float)
    floor=np.percentile(energy,10)
    ceiling=np.percentile(energy,98)
    if ceiling<=floor:return 0
    energy=np.clip((energy-floor)/(.45*(ceiling-floor)),0.,1.)
    theta=np.deg2rad(np.arange(360))
    passes=0
    for fraction in (.44,.54,.64,.74,.84):
        r=reach*fraction
        radii=np.linspace(r-.05*reach,r+.05*reach,17)[:,None]
        xs=w/2+radii*np.cos(theta)
        ys=h/2-radii*np.sin(theta)
        ring=map_coordinates(energy,[ys,xs],order=1,mode="constant").mean(axis=0)
        profile=uniform_filter1d(ring,15,mode="wrap")
        angles=[]
        for path,distance in zip(xy,lengths):
            i=int(np.argmin(abs(distance-r)))
            angle=round(math.degrees(math.atan2(path[i,1],path[i,0])))%360
            choices=np.arange(angle-12,angle+13)%360
            angles.append(int(choices[np.argmax(profile[choices])]))
        angles.sort()
        separated=True
        for a,b in zip(angles,angles[1:]+[angles[0]+360]):
            if b-a<30:
                separated=False
                break
            gap=np.arange(a+round(.27*(b-a)),a+round(.73*(b-a))+1)%360
            arm=min(profile[a],profile[b%360])
            if arm<.07 or profile[gap].min()>.5*arm:
                separated=False
                break
        passes+=int(separated)
    return passes
