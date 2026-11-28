"""Line-segment rasterization with one vote per trajectory per voxel."""
import numpy as np

STEP = 0.020


def raster(xyz,frame,cell,spacing=STEP):
    pos=np.isfinite(xyz).all(axis=1)&np.isfinite(frame)
    displacement=np.diff(xyz,axis=0)
    distance=np.linalg.norm(displacement,axis=1)
    dt=np.diff(frame)
    valid=pos[:-1]&pos[1:]&(cell[1:]==cell[:-1])&(dt>0)&(dt<=4)&(distance<=.15)
    edge=np.flatnonzero(valid&(distance>spacing/2))
    count=np.ceil(distance[edge]/(spacing/2)).astype(int)
    n=count-1
    selected=np.repeat(edge,n)
    alpha=(np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)+1)/np.repeat(count,n)
    return xyz[pos],cell[pos],xyz[selected]+alpha[:,None]*displacement[selected],cell[selected],selected,valid


def votes(xyz,frame,cell,origin,shape):
    p,a,q,b,_,_=raster(xyz,frame,cell)
    ij=np.floor((np.concatenate([p,q])-origin)/STEP).astype(np.int64)
    ok=((ij>=0)&(ij<shape)).all(axis=1)
    ids=np.ravel_multi_index(ij[ok].T,shape)
    pair=np.unique(np.concatenate([a,b])[ok].astype(np.int64)*np.prod(shape,dtype=np.int64)+ids)
    return np.unique(pair%np.prod(shape,dtype=np.int64),return_counts=True)
