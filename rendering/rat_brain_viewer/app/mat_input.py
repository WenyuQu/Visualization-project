"""Read linked MATLAB centroids and physical [z_mm, x_mm, y_mm, time_ms] tracks."""
from dataclasses import dataclass
from pathlib import Path
import h5py
import numpy as np
from scipy.io import loadmat, whosmat
from numba import njit

CENTROID = ('centroid_x', 'centroid_y', 'centroid_z', 'frame')
META = ('spacing_um', 'voxel_size_um', 'unit_um', 'frame_ms', 'frame_interval_ms',
        'frame_rate_hz', 'source_hz', 'fps', 'n_frames', 'numberOfFramesProcessed',
        'frame_base', 'coordinate_base', 'origin_mm')
GROUPS = ('calibration', 'metadata', 'ULM')


def _fields(container):
    if isinstance(container, dict):
        return container
    if isinstance(container, h5py.Group):
        keys = (*META, *GROUPS, 'scale')
        values = {k: container.attrs[k] for k in keys if k in container.attrs}
        values.update({k: container[k] for k in keys if k in container})
        return values
    return {k: getattr(container, k) for k in getattr(container, '_fieldnames', ())}


def _calibration(container):
    values = {}
    def collect(obj):
        for k, v in _fields(obj).items():
            if k in GROUPS:
                collect(v)
            elif k in META or k == 'scale':
                if isinstance(v, h5py.Dataset):
                    if v.size > 4 or v.dtype.kind not in 'uif': continue
                    v = v[()]
                a = np.asarray(v)
                if a.dtype.kind in 'uif' and 0 < a.size <= 4:
                    values[k] = a.astype(float).ravel().tolist()
    collect(container)
    return values


def _one(values, *names, default=None):
    return next((values[k][0] for k in names if k in values and len(values[k]) == 1), default)


def triple(value, label):
    a = np.atleast_1d(value).astype(float).ravel()
    if len(a) == 1: a = np.repeat(a, 3)
    if len(a) != 3 or not np.all(np.isfinite(a)):
        raise ValueError(f'{label} must contain one value or three XYZ values.')
    return a


@dataclass
class Format:
    kind: str
    spacing: object
    dt: object
    frames: object
    frame_base: int
    coord_base: int
    origin: object


def describe(path, known=None):
    if known:
        return Format('SL_linked', [9.]*3, 2.5, 400, 1, 1, [0.]*3)
    if h5py.is_hdf5(path):
        with h5py.File(path) as h:
            names = set(h.keys())
            v = _calibration(h)
    else:
        names = {k for k, _, _ in whosmat(path)}
        v = _calibration(loadmat(path, variable_names=[*META,*GROUPS],
                                 squeeze_me=True, struct_as_record=False))
    kind = next((k for k in ('SL_linked','tracks') if k in names), None)
    if not kind:
        raise ValueError('Expected SL_linked centroid tracks or a tracks array [z_mm, x_mm, y_mm, time_ms].')
    spacing = next((v[k] for k in ('spacing_um','voxel_size_um','unit_um') if k in v), None)
    dt = _one(v,'frame_ms','frame_interval_ms')
    hz = _one(v,'frame_rate_hz','source_hz','fps')
    if dt is None and hz is not None and hz > 0: dt = 1000./hz
    if dt is None and kind == 'tracks' and len(v.get('scale', [])) == 4:
        dt = 1000.*v['scale'][3]  # ULM.scale[3] is in seconds.
    frames = _one(v, 'n_frames','numberOfFramesProcessed')
    frame_base = _one(v, 'frame_base', default=1)
    coord_base = _one(v, 'coordinate_base', default=1)
    if frame_base not in (0,1) or coord_base not in (0,1):
        raise ValueError('frame_base and coordinate_base must be zero or one.')
    if frames is not None and (not np.isfinite(frames) or frames < 1 or int(frames) != frames):
        raise ValueError('Invalid declared number of frames.')
    return Format(kind,spacing,dt,int(frames) if frames else None,int(frame_base),int(coord_base),
                  v.get('origin_mm',[0.]*3))


def _matrix(a):
    a = np.asarray(a)
    if a.size == 0: return np.empty((0,4))
    if a.ndim == 1 and a.shape == (4,): a = a.reshape(1,4)
    if a.ndim != 2 or a.shape[1] != 4 or a.dtype.kind not in 'iuf':
        raise ValueError(f'Expected a real N-by-4 trajectory; found {a.shape}.')
    return a


def _hfield(h, ds):
    if h5py.check_dtype(ref=ds.dtype):
        return np.asarray([np.asarray(h[ref]).item() for ref in ds[()].ravel()]).reshape(-1)
    return np.asarray(ds).ravel()


def cells(path, kind):
    if h5py.is_hdf5(path):
        with h5py.File(path) as h:
            root = h[kind]
            if isinstance(root, h5py.Group) and kind == 'SL_linked':
                # MATLAB struct array: one reference per trajectory in each field.
                arrays = [root[key] for key in CENTROID]
                if all(h5py.check_dtype(ref=d.dtype) for d in arrays):
                    for refs in zip(*(d[()].T.ravel(order='F') for d in arrays), strict=True):
                        yield np.column_stack([_hfield(h,h[r]) for r in refs])
                else: yield np.column_stack([_hfield(h,d) for d in arrays])
            elif h5py.check_dtype(ref=root.dtype):
                for ref in root[()].T.ravel(order='F'):
                    if not ref: continue
                    item = h[ref]
                    if np.asarray(item.attrs.get('MATLAB_empty',0)).any(): continue
                    if kind == 'tracks': yield _matrix(np.asarray(item).T)
                    else: yield np.column_stack([_hfield(h,item[key]) for key in CENTROID])
            else:
                if kind != 'tracks': raise ValueError('Unsupported layout for SL_linked.')
                yield _matrix(np.asarray(root).T)
    else:
        a = loadmat(path,variable_names=[kind],struct_as_record=False,squeeze_me=False)[kind]
        if kind == 'tracks' and a.dtype != object:
            yield _matrix(a)
        else:
            for item in a.ravel(order='F'):
                if kind == 'tracks': yield _matrix(item)
                else:
                    while isinstance(item,np.ndarray) and item.size==1 and item.dtype==object:
                        item=item.item()
                    if isinstance(item,np.ndarray) and not item.size: continue
                    yield np.column_stack([np.asarray(getattr(item,k)).ravel() for k in CENTROID])


@njit
def sample_runs(xyz, times, starts, ticks, first, count, t0, dt):
    pos=np.empty((ticks[-1],3),np.float32)
    frames=np.empty(ticks[-1],np.int32)
    for k in range(len(count)):
        j=starts[k];end=starts[k+1]-1
        for i in range(count[k]):
            frame=first[k]+i
            t=t0+frame*dt
            while j+1<end and times[j+1]<t: j+=1
            frac=0. if j==end else min(1.,max(0.,(t-times[j])/(times[j+1]-times[j])))
            dest=ticks[k]+i
            for axis in range(3):
                pos[dest,axis]=xyz[j,axis]+frac*(xyz[min(j+1,end),axis]-xyz[j,axis])
            frames[dest]=frame+1
    return pos,frames


@njit
def raw_speeds(xyz,times,starts):
    result=np.full(len(starts)-1,np.nan,np.float32)
    for k in range(len(result)):
        a,b=starts[k:k+2]
        if b-a<2: continue
        speeds=np.empty(b-a-1,np.float64)
        for i in range(a,b-1):
            v=xyz[i+1]-xyz[i]
            speeds[i-a]=np.sqrt(np.dot(v,v))*1000./(times[i+1]-times[i])
        result[k]=np.median(speeds)
    return result


def extract(path, fmt, known, user_space, user_dt):
    from prepare_local import read_raw
    dt = user_dt if user_dt is not None else fmt.dt
    spacing = user_space if user_space is not None else fmt.spacing
    if dt is not None and (not np.isfinite(dt) or dt <= 0): raise ValueError('Frame interval must be positive (ms).')
    if fmt.kind=='SL_linked':
        if spacing is None or dt is None:
            raise ValueError('Missing calibration. Enter the spatial unit in µm (one or three XYZ values) and the frame interval in ms when the MAT does not specify them.')
        spacing=triple(spacing,'Spatial unit')
        if np.min(spacing)<=0: raise ValueError('Spatial units must be positive.')
    if known:
        xyz,off,f=read_raw(path,known)
        if not np.all(spacing==9): xyz=(xyz*(spacing/9.)).astype('f4')
        return xyz,off,f,raw_speeds(xyz,f.astype(float)*dt,off),fmt.frames,dt,0.,len(f),'centroid',spacing,xyz
    tracks=[c for c in cells(path,fmt.kind) if len(c)]
    if not tracks: raise ValueError('The file contains no track positions.')
    off=np.r_[0,np.cumsum([len(c) for c in tracks])]
    a=np.concatenate(tracks).astype(float,copy=False)
    del tracks
    if not np.isfinite(a).all(): raise ValueError('A coordinate or time is not finite.')
    times=a[:,3].copy()
    boundaries=np.zeros(len(a),bool);boundaries[off[:-1]]=True
    delta=np.diff(times);within=~boundaries[1:]
    if np.any(delta[within]<=0): raise ValueError('Timestamps within each trajectory must strictly increase.')
    if fmt.kind=='SL_linked':
        if np.any(times!=np.floor(times)) or times.min()<fmt.frame_base:
            raise ValueError('Invalid centroid frame indices; check frame_base.')
        frames=(times-fmt.frame_base+1).astype('i8')
        length=fmt.frames or int(frames.max())
        if frames.max()>length or length>np.iinfo(np.int32).max:
            raise ValueError('Frame index is outside the declared or supported timeline.')
        xyz=((a[:,:3]-fmt.coord_base)*spacing/1000.+triple(fmt.origin,'Origin')).astype('f4')
        boundaries[1:] |= delta!=1
        off=np.r_[np.flatnonzero(boundaries),len(a)]
        return xyz,off,frames.astype('i4'),raw_speeds(xyz,times*dt,off),length,dt,0.,len(a),'centroid',spacing,xyz
    xyz=a[:,[1,2,0]].astype('f4')
    if dt is None:
        if not np.any(within): raise ValueError('Set a display interval in ms for single-point timestamp tracks.')
        dt=float(np.median(delta[within]))
    t0=float(times.min())
    if (times.max()-t0)/dt>=np.iinfo(np.int32).max: raise ValueError('The timestamp range exceeds the display frame index.')
    frame=(times-t0)/dt
    aligned=np.all(np.abs(frame-np.rint(frame))<1.e-5)
    # A long unobserved interval is left empty; do not draw a jump between runs.
    boundaries[1:] |= delta > dt*(1.5 if aligned else 2.0)+1.e-7
    off=np.r_[np.flatnonzero(boundaries),len(a)]
    speeds=raw_speeds(xyz,times,off)
    length=int(np.ceil(frame.max()-1.e-7))+1
    if aligned:
        return xyz,off,np.rint(frame).astype('i4')+1,speeds,length,dt,t0,len(a),'timestamp',None,xyz
    first=np.ceil(frame[off[:-1]]-1.e-7).astype('i8')
    last=np.floor(frame[off[1:]-1]+1.e-7).astype('i8')
    count=np.maximum(0,last-first+1)
    ticks=np.r_[0,np.cumsum(count)]
    if ticks[-1]==0: raise ValueError('No track intersects this display clock. Choose a smaller display interval.')
    pos,f=sample_runs(xyz,times,off,ticks,first,count,t0,float(dt))
    return pos,np.r_[ticks[:-1][count>0],ticks[-1]],f,speeds[count>0],length,dt,t0,len(a),'resampled',None,xyz
