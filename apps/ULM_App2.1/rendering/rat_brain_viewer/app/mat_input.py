"""Read linked MATLAB centroids and physical [z_mm, x_mm, y_mm, time_ms] tracks."""
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.io import loadmat
from numba import njit

# Use the same metadata reader and physical transform as reconstruct.py.
sys.path.append(str(Path(__file__).resolve().parents[3] / 'reconstruction' / 'jerman_vesselvio'))
from ulm_mat_calibration import describe, invalid_observation, location

CENTROID = ('centroid_x', 'centroid_y', 'centroid_z', 'frame')


def _matrix(a):
    a = np.asarray(a)
    if a.size == 0: return np.empty((0,4))
    if a.ndim == 1 and a.shape == (4,): a = a.reshape(1,4)
    if a.ndim != 2 or a.shape[1] != 4 or a.dtype.kind not in 'iuf':
        raise ValueError(f'Expected a real N-by-4 trajectory [z_mm, x_mm, y_mm, time_ms]. Found {a.shape}.')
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
                    if not ref:
                        yield np.empty((0, 4))
                        continue
                    item = h[ref]
                    if np.asarray(item.attrs.get('MATLAB_empty',0)).any():
                        yield np.empty((0, 4))
                        continue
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
                    if isinstance(item,np.ndarray) and not item.size:
                        yield np.empty((0, 4))
                        continue
                    yield np.column_stack([np.asarray(getattr(item,k)).ravel() for k in CENTROID])


@njit(cache=True)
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


@njit(cache=True)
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


def extract(path, fmt, known=None, user_space=None, user_dt=None, *, verified_sha256=None):
    from prepare_local import read_raw
    if not fmt.space_source:
        fmt = fmt.resolve(user_space, user_dt, timestamp_interval=user_dt)
    dt, spacing = fmt.dt, fmt.spacing
    if known:
        native,off,raw_frames=read_raw(path,known,native_units=True,verified_sha256=verified_sha256)
        xyz=fmt.xyz_mm(native).astype('f4')
        f=raw_frames-fmt.frame_base+1
        if f.min()<1 or f.max()>fmt.frames:
            raise ValueError('Frame index is outside the declared timeline.')
        return xyz,off,f,raw_speeds(xyz,fmt.time_ms(raw_frames),off),fmt.frames,dt,0.,len(f),'centroid',spacing,xyz
    bulk = None
    if fmt.kind == 'SL_linked' and h5py.is_hdf5(path):
        from core.native_tracks import centroid_arrays
        bulk = centroid_arrays(path)
    if bulk is not None:
        a, off = bulk
    else:
        tracks = list(cells(path, fmt.kind))
        off = np.r_[0, np.cumsum([len(c) for c in tracks], dtype=np.int64)]
        if not off[-1]:
            raise ValueError("No valid microbubble tracks. Select a nonempty MAT acquisition.")
        if any(t.dtype.kind not in "iuf" for t in tracks):
            raise ValueError("Coordinates and times must be real numbers.")
        a = np.concatenate(tracks).astype(float, copy=False)
        del tracks
    if not len(a):
        raise ValueError("No valid microbubble tracks. Select a nonempty MAT acquisition.")
    fields = CENTROID if fmt.kind == "SL_linked" else ("z_mm", "x_mm", "y_mm", "time_ms")
    if not np.isfinite(a).all():
        raise invalid_observation(a, off, fields)
    # Keep empty source cells for diagnostics only. Playback uses dense track IDs.
    original_offsets = off
    off = off[np.r_[True, np.diff(off) > 0]]
    times=a[:,3].copy()
    boundaries=np.zeros(len(a),bool);boundaries[off[:-1]]=True
    delta=np.diff(times);within=~boundaries[1:]
    bad = within & (delta <= 0)
    if bad.any():
        where = location(original_offsets, int(bad.argmax()) + 1)
        raise ValueError(f"{where}: {fields[-1]} must strictly increase within a track. Check for duplicate times.")
    if fmt.kind=='SL_linked':
        bad = ((times != np.floor(times)) | (times < fmt.frame_base)
               | (times - fmt.frame_base + 1 > (fmt.frames or np.iinfo(np.int32).max)))
        if bad.any():
            where = location(original_offsets, int(bad.argmax()))
            raise ValueError(f"{where}: invalid frame index. Check frame_base and the declared frame count.")
        frames=(times-fmt.frame_base+1).astype('i8')
        length=fmt.frames or int(frames.max())
        if frames.max()>length or length>np.iinfo(np.int32).max:
            raise ValueError('Frame index is outside the declared or supported timeline.')
        xyz=fmt.xyz_mm(a[:,:3]).astype('f4')
        boundaries[1:] |= delta!=1
        off=np.r_[np.flatnonzero(boundaries),len(a)]
        return xyz,off,frames.astype('i4'),raw_speeds(xyz,fmt.time_ms(times),off),length,dt,0.,len(a),'centroid',spacing,xyz
    xyz=a[:,[1,2,0]].astype('f4')
    if dt is None:
        if not np.any(within): raise ValueError('Set a display interval in ms for single-point timestamp tracks.')
        dt=float(np.median(delta[within]))
    t0=float(times.min())
    if not np.isfinite(dt) or (times.max()-t0)/dt > np.iinfo(np.int32).max - 1:
        raise ValueError("Timestamp range exceeds the display index. Check time units or split the recording.")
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
