"""Build the same time-indexed viewer cache from the recipient's original SL_linked MATs."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import time
from zipfile import BadZipFile

APP=Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write_json(path, value):
    stage=path.with_suffix('.pending')
    stage.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    stage.replace(path)


def data_folder(path, spec):
    path=Path(path)
    candidates=(path, path/'SL_link_vmax150', path/'rat_brain_250225'/'SL_link_vmax150')
    folder=next((p for p in candidates if any(p.glob('SL_link_*.mat'))),None)
    if folder is None:
        raise ValueError(f'No SL_link_*.mat files found in {path}. Select the SL_link_vmax150 folder that contains the MAT files.')
    missing=[]
    for entry in spec['files']:
        mat=folder/entry['name']
        if not mat.is_file() or mat.stat().st_size!=entry['bytes']:
            missing.append(entry['name'])
    if missing:
        raise ValueError(f'{len(missing)} expected file(s) in {folder} are missing or have the wrong size. Check: '+', '.join(missing[:4]))
    return folder.resolve()


def read_raw(mat, info, *, native_units=False):
    import h5py
    import numpy as np
    if digest(mat)!=info['sha256']:
        raise ValueError(f'This source MAT file failed its checksum. Check that {mat.name} is complete.')
    ptr=C.c_void_p
    hdf=C.CDLL(str(Path(h5py.__file__).parent/'hdf5.dll'))
    dll=C.CDLL(str(APP/'raw_reader.dll'))
    fn=dll.read_tracks
    fn.argtypes=[ptr,C.c_int64,ptr,C.c_size_t,C.c_size_t,C.c_int,C.c_int,ptr,ptr,ptr,C.c_size_t]
    fn.restype=C.c_int
    offset=np.empty(info['cells']+1,'<i8')
    values=np.empty((info['rows'],4),'<f8')
    error=C.create_string_buffer(256)
    raw=np.memmap(mat,mode='r',dtype='u1')
    with h5py.File(mat,'r') as h:
        if int(h['numMB'][()].item())!=info['cells'] or h['SL_linked'].shape!=(info['cells'],1):
            raise ValueError(f'The SL_linked track count does not match the expected count in {mat.name}.')
        code=fn(hdf._handle,h.id.id,raw.ctypes.data,raw.nbytes,h.userblock_size,info['cells'],info['rows'],
                offset.ctypes.data,values.ctypes.data,error,len(error))
        if code:raise ValueError(f'{mat.name}: {error.value.decode("ascii",errors="replace")}')
    if not np.isfinite(values).all():raise ValueError(f'A position or frame number in {mat.name} is not finite.')
    t=values[:,3]
    if t.min()<1 or t.max()>400 or np.any(t!=np.floor(t)):raise ValueError(f'Invalid source frame number in {mat.name}.')
    frames=t.astype('i4')
    interior=np.ones(info['rows'],bool)
    interior[offset[:-1]]=False
    if np.any(np.diff(frames)[interior[1:]]!=1):raise ValueError(f'A track contains non-consecutive frames in {mat.name}.')
    if native_units:
        return values[:,:3],offset,frames
    return ((values[:,:3]-1)*.009).astype('f4'),offset,frames


def decode_file(info, folder, target):
    import numpy as np
    mat=folder/info['name']
    stamp=mat.stat().st_mtime_ns
    if target.exists():
        try:
            with np.load(target,allow_pickle=False) as old:
                if str(old['source'])==info['sha256'] and int(old['mtime'])==stamp:
                    # ZIP CRCs protect the resumable per-file output.
                    if (old['xyz'].shape==(info['rows'],3) and old['offset'].shape==(info['cells']+1,)
                            and old['frame'].shape==(info['rows'],)):return
        except (OSError,ValueError,KeyError,EOFError,BadZipFile):
            pass
    xyz,offset,frame=read_raw(mat,info)
    temp=target.with_suffix('.pending')
    with temp.open('wb') as stream:
        np.savez(stream,xyz=xyz,offset=offset,frame=frame,source=info['sha256'],mtime=stamp)
    temp.replace(target)


def assemble(spec, blocks, cache):
    import numpy as np
    from scipy.ndimage import gaussian_filter, map_coordinates
    from packing import POINT,TILE,store_block,tile_points,track_hues
    grid=spec['grid'];shape=tuple(grid['shape_xyz']);edge=np.array(grid['voxel_edge_origin_mm'])
    spacing=grid['spacing_mm'];density=np.zeros(shape,np.uint32)
    nframes=spec['frames'];counts=np.zeros(nframes,np.int64)
    print('Calculating localisation density and indexing frames…',flush=True)
    for path in blocks:
        with np.load(path) as z:
            offsets=z['offset'];lengths=np.diff(offsets);f=z['frame']
            counted=np.repeat(lengths>=spec['density_min_frames'],lengths)
            pos=z['xyz'][counted].astype('f8')
            ijk=np.floor((pos-edge)/spacing).astype(np.int64)
            indices=np.ravel_multi_index(ijk.T,shape)
            np.add.at(density.reshape(-1),indices,1)
            counts+=np.bincount(f-1,minlength=nframes)
    field=gaussian_filter(density.astype(np.float32),.86,mode='constant')
    del density
    frames=np.r_[0,np.cumsum(counts)]
    out=np.empty(int(frames[-1]),dtype=POINT)
    cursors=frames[:-1].copy()
    log_limit = np.float32(np.log1p(40.0))
    for number,path in enumerate(blocks,1):
        with np.load(path) as z:
            xyz,off,f=z['xyz'],z['offset'],z['frame']
        hue,_,_=track_hues(xyz,off,np.diff(off),spec['reference'])
        support=map_coordinates(field,((xyz-edge)/spacing-.5).T,order=1,mode='nearest')
        # The reference NumPy 1.x calculation scaled this float32 map in float32.
        # An implicit float64 divisor in NumPy 2.x changes rounding at half steps.
        level = np.minimum(np.float32(1), np.log1p(support) / log_limit)
        support = np.rint(np.float32(255) * level).astype('u1')
        store_block(out,cursors,xyz,off,f,hue,support,number)
    np.testing.assert_array_equal(cursors,frames[1:])
    del field
    print('Writing the 3D viewer cache and checking all measured positions…',flush=True)
    pending=cache/'points.building.npy'
    dest,tiles,bounds,origin,dims,links=tile_points(out,frames,pending)
    dest.flush();del dest,out
    if digest(pending)!=spec['points']['sha256'] or links!=spec['edges']:
        raise ValueError('Cached positions or frame links do not match the reference data.')
    for array,key in ((frames,'frames'),(tiles,'tiles')):
        if hashlib.sha256(array.tobytes()).hexdigest()!=spec['index_arrays'][key]:
            raise ValueError('The frame or spatial index does not match the reference data.')
    pending.replace(cache/spec['points']['file'])
    pending=cache/'index.building.npz'
    np.savez_compressed(pending,frames=frames,tiles=tiles)
    idx=dict(file='index.npz',sha256=digest(pending),bytes=pending.stat().st_size)
    pending.replace(cache/idx['file'])
    files=spec['files']
    meta=dict(format=1,points=spec['points'],index=idx,blocks=len(files),heads=int(frames[-1]),
              tracks=sum(i['cells'] for i in files),edges=links,counts_per_block=[i['rows'] for i in files],
              acquisition_files=[i['name'] for i in files],source_frames=nframes,source_hz=spec['hz'],
              world_bounds=bounds.tolist(),origin=origin.tolist(),tile_shape=dims.tolist(),tile_size=TILE,
              scale=spec['scale'],time=spec['time'],reference=spec['reference'])
    write_json(cache/'scene.json',meta)


def ready(cache, spec):
    try:
        scene=json.loads((cache/'scene.json').read_text('utf-8'))
        if (scene['points']!=spec['points'] or scene['index']['file']!='index.npz'
                or scene['acquisition_files']!=[f['name'] for f in spec['files']]):return False
        for entry in (scene['points'],scene['index']):
            path=cache/entry['file']
            if path.stat().st_size!=entry['bytes'] or digest(path)!=entry['sha256']:return False
        return True
    except (OSError,KeyError,TypeError,ValueError):
        return False


@contextmanager
def build_lock(cache):
    import msvcrt
    import errno
    cache.mkdir(parents=True,exist_ok=True)
    with (cache/'prepare.lock').open('a+b') as stream:
        stream.seek(0)
        if not stream.read(1):stream.write(b'0');stream.flush()
        stream.seek(0)
        waiting=False
        while True:
            try:
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError as ex:
                if ex.errno not in (errno.EACCES,errno.EAGAIN,errno.EDEADLK):raise
                if not waiting:print('Another viewer is preparing the data. This window will continue when it finishes.',flush=True);waiting=True
                time.sleep(1)
        try:yield
        finally:
            stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def import_existing_cache(source, cache, spec):
    import shutil
    if not ready(source,spec):
        return False
    scene=json.loads((source/'scene.json').read_text('utf-8'))
    with build_lock(cache):
        if ready(cache,spec):return True
        print(f'Copying the verified cache to {cache}…',flush=True)
        for info in (scene['points'],scene['index']):
            target=cache/info['file']
            pending=target.with_suffix('.importing')
            try:
                shutil.copyfile(source/info['file'],pending)
                if digest(pending)!=info['sha256']:raise ValueError(f'Checksum failed for the copied cache file {target.name}.')
                pending.replace(target)
            finally:
                pending.unlink(missing_ok=True)
        write_json(cache/'scene.json',scene)
    return True


def prepare(folder, spec, cache):
    with build_lock(cache):
        if ready(cache,spec):return
        work=cache/'blocks_v1';work.mkdir(exist_ok=True)
        files=spec['files'];blocks=[work/(f['sha256']+'.npz') for f in files]
        print(f'Preparing the first run. Reading {len(files)} files from {folder}.',flush=True)
        workers=min(4,os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending=[pool.submit(decode_file,f,folder,path) for f,path in zip(files,blocks)]
            for n,job in enumerate(as_completed(pending),1):
                job.result()
                if n==1 or n%4==0 or n==len(files):print(f'Read and verified {n} of {len(files)} files.',flush=True)
        assemble(spec,blocks,cache)
        for path in blocks:path.unlink(missing_ok=True)
        if not any(work.iterdir()):work.rmdir()
        print('The local cache is ready for playback and future launches.',flush=True)
