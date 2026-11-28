"""Physical centerline resampling and cross-sectional lumen radii."""
import numpy as np
from scipy import ndimage as nd
from .votes import STEP


def unit(vec):
    vec = np.asarray(vec)
    return vec / np.maximum(np.linalg.norm(vec,axis=-1,keepdims=True),1.e-12)

def interp_path(points,count):
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    return np.stack([np.interp(np.linspace(0,s[-1],count),s,v) for v in points.T],axis=1)


def section_radii(mask,points,tangent,center):
    axes=np.eye(3)[np.argmin(abs(tangent),axis=1)]
    e=unit(np.cross(tangent,axes));f=np.cross(tangent,e)
    phi=np.linspace(0,2*np.pi,16,endpoint=False);dr=.005;rr=np.arange(0,.455,dr)
    radii=[]
    for k in range(0,len(points),192):
        s=slice(k,k+192)
        direction=e[s,None,:]*np.cos(phi)[None,:,None]+f[s,None,:]*np.sin(phi)[None,:,None]
        q=points[s,None,None,:]+direction[:,:,None,:]*rr[None,None,:,None]
        val=nd.map_coordinates(mask,((q-center)/STEP).reshape(-1,3).T,order=1,mode="constant",output=np.float32,prefilter=False).reshape(q.shape[:-1])
        outside=val<.5; ix=outside.argmax(axis=-1);prev=np.maximum(0,ix-1)
        before=np.take_along_axis(val,prev[:,:,None],axis=-1)[:,:,0]
        after=np.take_along_axis(val,ix[:,:,None],axis=-1)[:,:,0]
        radius=(prev+np.clip((before-.5)/np.maximum(before-after,1e-8),0,1))*dr
        radius[(ix==0)|~outside.any(axis=-1)]=np.nan
        radii.append(radius)
    return np.concatenate(radii)
