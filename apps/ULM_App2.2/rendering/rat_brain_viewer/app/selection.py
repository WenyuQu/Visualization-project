"""Build a bounded physical density grid and a data-driven reference for a MAT selection."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import shutil
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from playback_blocks import prepare_block, snapshot, unpack_block
from ulm_parallel import available_bytes, checked_source, file_stamp, linked_cells, reader_limit, watch_parent
from packing import POINT, store_block, tile_points
from prepare_local import build_lock, digest, write_json

SCHEMA = 3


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
        raw = (cache / 'scene.json').read_bytes()
        receipt = cache / 'scene.sha256'
        if receipt.is_file() and hashlib.sha256(raw).hexdigest() != receipt.read_text('ascii').strip():
            return False
        meta = json.loads(raw)
        return meta['format']==SCHEMA and meta['selection_key']==key and all(
            (cache/meta[k]['file']).stat().st_size==meta[k]['bytes'] and
            digest(cache/meta[k]['file'])==meta[k]['sha256'] for k in ('points','index','speeds'))
    except (OSError,KeyError,ValueError,TypeError): return False


def artifact(path):
    return dict(file=path.name,bytes=path.stat().st_size,sha256=digest(path))


def _checked_block(path, prior, known, space, interval, timestamp_interval, cache, previous):
    # Render only hashes and decodes the same file back to back, keeping it hot.
    captured = snapshot(path, prior, known, space, interval, timestamp_interval, cache)
    if captured is not None:
        return captured
    entry, token = checked_source(path, prior)
    block, method = prepare_block(path, entry, token, known.get(entry['sha256']), space, interval,
                                  timestamp_interval, cache, previous)
    return entry, token, False, block, method


def _read_all(jobs, workers, report):
    results = [None] * len(jobs)
    report(f'Measured input readers: {workers}')
    if workers == 1:
        for i, job in enumerate(jobs):
            results[i] = _checked_block(*job)
            report(f'Reading {i+1}/{len(jobs)}: {job[0].name}')
        return results
    with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn'), initializer=watch_parent) as pool:
        try:
            pending = {pool.submit(_checked_block, *job): i for i, job in enumerate(jobs)}
            for count, future in enumerate(as_completed(pending), 1):
                i = pending[future]
                results[i] = future.result()
                report(f'Reading {count}/{len(jobs)}: {jobs[i][0].name}')
        except BaseException:
            if hasattr(pool, 'terminate_workers'):
                pool.terminate_workers()
            raise
    return results


def pack(paths, sources, archives, stage, report):
    total = len(paths)
    info, blocks, calibrated = [], [], []
    lo = np.full(3, np.inf)
    hi = -lo.copy()
    motion = np.zeros((3, 3))
    longest = 0
    # Preserve file numbering and floating-point reduction order regardless of I/O completion.
    for i, archive in enumerate(archives):
        record, lower, upper, spacing, length, direction = unpack_block(archive, sources[i], stage, i)
        info.append(record)
        blocks.append(stage/f'block_{i}.npz')
        lo = np.minimum(lo, lower)
        hi = np.maximum(hi, upper)
        if spacing is not None:
            calibrated.append(spacing)
        longest = max(longest, length)
        motion += direction
    report('Calculating density and the reference view from the selection…')
    bounds=np.stack([lo,hi]);step,edge,shape=describe_grid(lo,hi,calibrated)
    # Even empty frames consume several dense int64 arrays. Reject implausibly sparse
    # clocks before allocating counts, bincounts, cumulative offsets and cursors.
    longest_file = max(info, key=lambda d: d["frames"])
    nframes = longest_file["frames"]
    if nframes <= 0 or nframes > np.iinfo("i4").max or 4 * 8 * nframes > available_bytes() // 2:
        raise ValueError(f"{longest_file['name']}: the {nframes:,}-frame timeline is too large. "
                         "Check frame count, time units and interval, or split the recording.")
    counts=np.zeros(nframes,np.int64)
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


def _reuse_scene(previous, key, sources, stage):
    # Each run owns its files. A later deletion or edit cannot change another scene.
    for root in previous:
        prior = root/key
        try:
            raw = (prior/'scene.json').read_bytes()
            if hashlib.sha256(raw).hexdigest() != (prior/'scene.sha256').read_text('ascii').strip():
                continue
            meta = json.loads(raw)
            if meta['format'] != SCHEMA or meta['selection_key'] != key:
                continue
            if [(s['name'], s['sha256']) for s in meta['inputs']] != [(s['name'], s['sha256']) for s in sources]:
                continue
            for kind, name in [('points', 'points.npy'), ('index', 'index.npz'), ('speeds', 'track_speeds.npy')]:
                if meta[kind]['file'] != name:
                    raise ValueError('Unexpected scene filename')
                shutil.copyfile(prior/name, stage/name)
                if artifact(stage/name) != meta[kind]:
                    raise ValueError('Incomplete playback cache')
            for row, source in zip(meta['inputs'], sources):
                row.update(source)
            return meta
        except (OSError, KeyError, ValueError, TypeError):
            continue
    return None


def prepare_selection(files, cache_root, spec, space=None, interval=None, override=False, report=print, *,
                      timestamp_interval=None, parallel=False, verified=None, previous=(),
                      block_cache=None, previous_blocks=()):
    if override:
        report('Manual entries fill missing fields. Calibration declared in the MAT takes precedence.')
    paths = source_paths(files)
    prior = verified or {}
    known = {d['sha256']: d for d in spec['files']}
    root = Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    sizes = [p.stat().st_size for p in paths]
    workers = reader_limit(sizes, streaming=all(linked_cells(p) for p in paths)) if parallel else 1
    # The standalone selector also benefits when a later selection overlaps.
    blocks = Path(block_cache) if block_cache is not None else root/"playback_blocks"
    jobs = [(p, prior.get(p.name), known, space, interval, timestamp_interval,
             blocks, previous_blocks) for p in paths]
    results = _read_all(jobs, workers, report)
    sources = [r[0] for r in results]
    archives = [r[3] for r in results]
    report(f'Verified playback snapshots: {sum(r[2] for r in results)}/{len(paths)}')
    report(f'Playback blocks reused: {sum(r[4] != "decoded" for r in results)}/{len(paths)}')
    payload = [SCHEMA, [(s['name'], s['sha256']) for s in sources], space, interval, timestamp_interval]
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    cache = root/key
    with build_lock(cache):
        if not scene_ready(cache, key):
            # Use a sibling staging folder on the same drive, outside the 64-character key.
            with TemporaryDirectory(dir=root, prefix="building_") as stage_name:
                stage = Path(stage_name)
                meta = _reuse_scene(previous, key, sources, stage)
                if meta is None:
                    meta = pack(paths, sources, archives, stage, report)
                else:
                    report('Reused verified playback data')
                if any(file_stamp(p) != r[1] for p, r in zip(paths, results)):
                    raise ValueError('A source changed during import. Please retry.')
                meta['selection_key'] = key
                for name in ('points', 'index', 'speeds'):
                    (stage/meta[name]['file']).replace(cache/meta[name]['file'])
                write_json(cache/'scene.json', meta)
                (cache/'scene.sha256').write_text(digest(cache/'scene.json') + '\n', encoding='ascii')
    return cache
