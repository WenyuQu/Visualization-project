"""Build a bounded physical density grid and a data-driven reference for a MAT selection."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from mat_input import describe, extract
from packing import POINT, store_block, tile_points
from prepare_local import build_lock, digest, write_json

SCHEMA = 2


def files_in(folder):
    path=Path(folder)
    if path.is_file(): return [path.resolve()]
    for parent in (path,path/'SL_link_vmax150',path/'rat_brain_250225'/'SL_link_vmax150'):
        if parent.is_dir():
            files=sorted((p.resolve() for p in parent.iterdir() if p.is_file() and p.suffix.lower()=='.mat'),
                         key=lambda p:p.name.casefold())
            if files: return files
    raise ValueError(f'No MAT files found in {path}.')


def source_paths(files):
    paths=[Path(p).resolve() for p in files]
    if not paths: raise ValueError('Select at least one MAT file.')
    if len(set(paths))!=len(paths): raise ValueError('The same file appears twice in this selection.')
    for p in paths:
        if p.suffix.lower()!='.mat' or not p.is_file(): raise ValueError(f'MAT file not found: {p}')
    return paths


def describe_grid(lo, hi, calibrated):
    extent=hi-lo
    scale=np.median(calibrated,axis=0)/1000. if calibrated else np.full(3,max(extent.max()/512.,.000001))
    step=np.maximum(4.*scale,extent.max()/160.)
    # Place every face inside the grid, including flat axes and the upper extrema.
    edge=lo-step
    shape=np.ceil(extent/step).astype(int)+3
    return step,edge,shape


def reference(field,edge,step,bounds,motion):
    coarse=gaussian_filter(field,2.,mode='constant')
    peak=np.asarray(np.unravel_index(coarse.argmax(),coarse.shape))
    mid=np.clip(edge+(peak+.5)*step,*bounds)
    # Use unsigned motion so equal flows in opposite directions cannot cancel.
    vals,vec=np.linalg.eigh(motion)
    direction=vec[:,-1] if vals[-1]>0 and vals[-1]-vals[-2]>1.e-8*vals[-1] else np.eye(3)[(bounds[1]-bounds[0]).argmax()]
    if direction[np.abs(direction).argmax()]<0: direction=-direction
    seed=np.eye(3)[np.abs(direction).argmin()]
    up=seed-direction*(seed@direction);up/=np.linalg.norm(up)
    axes=np.stack([direction,up,np.cross(direction,up)])
    span=(bounds[1]-bounds[0]).max()
    width=max(span*.27,step.max()*8.)
    return dict(mid=mid.tolist(),axes=axes.tolist(),direction=direction.tolist(),width=float(width),
                half_depth=float(max(step.max()*2,width*.30)))


def scene_ready(cache, key):
    try:
        meta=json.loads((cache/'scene.json').read_text('utf-8'))
        return meta['selection_key']==key and all(
            (cache/meta[k]['file']).stat().st_size==meta[k]['bytes'] and
            digest(cache/meta[k]['file'])==meta[k]['sha256'] for k in ('points','index','speeds'))
    except (OSError,KeyError,ValueError,TypeError): return False


def artifact(path):
    return dict(file=path.name,bytes=path.stat().st_size,sha256=digest(path))


def pack(paths, sources, space, interval, override, stage, known, report):
    total=len(paths);info=[];blocks=[]
    lo=np.full(3,np.inf);hi=-lo.copy();motion=np.zeros((3,3));calibrated=[]
    longest=0
    for i,(path,entry) in enumerate(zip(paths,sources)):
        report(f'Reading {i+1}/{total}: {path.name}')
        try:
            original=known.get(entry['sha256'])
            fmt=describe(path,original)
            xyz,off,frames,speeds,nframes,dt,t0,nraw,clock,spacing,observed=extract(path,fmt,original,
                space if override or fmt.spacing is None else None,
                interval if override or fmt.dt is None else None)
            if not np.isfinite(xyz).all() or not np.isfinite(observed).all(): raise ValueError('Coordinates exceed the playback precision.')
            if path.stat().st_mtime_ns!=entry['mtime_ns'] or path.stat().st_size!=entry['bytes']:
                raise ValueError('The file changed during import. Select it again.')
        except Exception as exc:
            # Keep the offending input visible in the selector for decoder errors from either MAT library.
            raise ValueError(f'{path.name}: {exc}') from exc
        lo=np.minimum(lo,observed.min(0));hi=np.maximum(hi,observed.max(0))
        if spacing is not None: calibrated.append(spacing)
        lengths=np.diff(off);longest=max(longest,int(lengths.max()))
        displacement=xyz[off[1:]-1].astype(float)-xyz[off[:-1]]
        length=np.linalg.norm(displacement,axis=1)
        unit=displacement/np.maximum(length,1.e-30)[:,None]
        motion+=(unit.T*length)@unit
        tmp=stage/f'block_{i}.npz'
        np.savez(tmp,xyz=xyz,off=off,frame=frames,speeds=speeds)
        np.save(stage/f'observed_{i}.npy',observed)
        blocks.append(tmp)
        info.append(dict(**entry,kind=fmt.kind,clock=clock,source_samples=nraw,render_samples=len(frames),
                         tracks=len(off)-1,frames=nframes,frame_ms=dt,start_ms=t0,
                         unit_um=spacing.tolist() if spacing is not None else None,
                         space_source=('physical mm' if spacing is None else 'user' if space is not None and (override or fmt.spacing is None) else
                                       'matched rat calibration (conditional)' if original else 'MAT metadata'),
                         time_source=('user' if interval is not None and (override or fmt.dt is None) else 'matched rat calibration' if original else
                                      'MAT metadata' if fmt.dt is not None else 'estimated display interval from timestamps')))
    report('Calculating density and the reference view from the selection…')
    bounds=np.stack([lo,hi]);step,edge,shape=describe_grid(lo,hi,calibrated)
    counts=np.zeros(max(d['frames'] for d in info),np.int64)
    density=np.zeros(shape,np.float32)
    for i,path in enumerate(blocks):
        pos=np.load(stage/f'observed_{i}.npy',mmap_mode='r')
        for a in range(0,len(pos),500000):
            ijk=np.floor((pos[a:a+500000]-edge)/step).astype('i8')
            np.add.at(density,tuple(ijk.T),1.)
        del pos
        with np.load(path) as z: counts+=np.bincount(z['frame']-1,minlength=len(counts))
    if counts.sum()>np.iinfo('i4').max: raise ValueError('This selection exceeds the 32-bit point index. Select fewer files.')
    field=gaussian_filter(density,.86,mode='constant')
    limit=max(float(np.quantile(field[density>0],.98)),1.e-6)
    del density
    ref=reference(field,edge,step,bounds,motion)
    axis=np.array(ref['direction'])
    frames=np.r_[0,np.cumsum(counts)];cursor=frames[:-1].copy()
    dtype=POINT if longest<65536 else np.dtype([(n,('u4' if n=='span' else POINT.fields[n][0])) for n in POINT.names])
    out=np.empty(int(frames[-1]),dtype=dtype)
    ends=[];uid_start=0;tables=[np.array([np.nan],np.float32)]
    for i,path in enumerate(blocks):
        with np.load(path) as z:
            xyz,off,f=z['xyz'],z['off'],z['frame']
            tables.append(z['speeds'])
        delta=xyz[off[1:]-1].astype(float)-xyz[off[:-1]]
        dist=np.linalg.norm(np.diff(xyz,axis=0,prepend=xyz[:1]),axis=1)
        dist[off[:-1]]=0
        arc=np.add.reduceat(dist,off[:-1])
        axial=delta@axis
        resolved=(np.abs(axial)>=max(.25*step.min(),1.e-8)) & (np.abs(axial)>=.25*arc)
        hues=np.where(resolved,np.where(axial>0,0,1),2).astype('u1')
        support=map_coordinates(field,((xyz-edge)/step-.5).T,order=1,mode='nearest')
        support=np.rint(255*np.minimum(1.,np.log1p(support)/np.log1p(limit))).astype('u1')
        store_block(out,cursor,xyz,off,f,hues,support,i+1,uid_start)
        uid_start+=len(off)-1;ends.append(uid_start)
    if not np.array_equal(cursor,frames[1:]): raise ValueError('Frame index does not cover every selected position.')
    # Keep the frame-by-tile index bounded, even for very long recordings.
    per_axis=max(1,min(14,int((2_000_000/max(1,len(counts)))**(1/3))-1))
    tile=float(max(step.max()*2,(hi-lo).max()/per_axis))
    dest,tiles,_,origin,dims,links=tile_points(out,frames,stage/'points.npy',tile)
    dest.flush();del dest,out
    np.savez_compressed(stage/'index.npz',frames=frames,tiles=tiles)
    np.save(stage/'track_speeds.npy',np.concatenate(tables))
    rates=[1000./i['frame_ms'] for i in info]
    return dict(format=SCHEMA,blocks=total,heads=int(frames[-1]),tracks=uid_start,edges=links,
                points=artifact(stage/'points.npy'),index=artifact(stage/'index.npz'),speeds=artifact(stage/'track_speeds.npy'),
                counts_per_block=[d['render_samples'] for d in info],track_ends=ends,
                acquisition_files=[p.name for p in paths],inputs=info,source_frames=len(counts),source_hz=rates[0],
                frames_per_file=[d['frames'] for d in info],rates=rates,reference=ref,
                grid=dict(spacing_xyz_mm=step.tolist(),voxel_edge_origin_mm=edge.tolist(),shape_xyz=shape.tolist(),
                          density_p98=limit),world_bounds=bounds.tolist(),origin=origin.tolist(),
                tile_shape=dims.tolist(),tile_size=tile)


def prepare_selection(files, cache_root, spec, space=None, interval=None, override=False, report=print):
    paths=source_paths(files)
    sources=[]
    for i,p in enumerate(paths,1):
        report(f'Checking {i}/{len(paths)}: {p.name}')
        st=p.stat();sources.append(dict(name=p.name,sha256=digest(p),bytes=st.st_size,mtime_ns=st.st_mtime_ns))
    payload=[SCHEMA,[(s['name'],s['sha256']) for s in sources],space,interval,override]
    key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    cache=Path(cache_root)/key
    known={d['sha256']:d for d in spec['files']}
    with build_lock(cache):
        if not scene_ready(cache,key):
            with TemporaryDirectory(dir=cache,prefix='building_') as work:
                stage=Path(work)
                meta=pack(paths,sources,space,interval,override,stage,known,report)
                meta['selection_key']=key
                for name in ('points','index','speeds'):
                    (stage/meta[name]['file']).replace(cache/meta[name]['file'])
                write_json(cache/'scene.json',meta)
    return cache
