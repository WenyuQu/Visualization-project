"""Rebuild the portable viewer's existing representation over all MAT coordinates."""
from pathlib import Path
import sys
import argparse
import json
import hashlib
import gc
import time
import ctypes
import os
import shutil
import math

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--config', type=Path)
parser.add_argument('--output', type=Path)
parser.add_argument('--input', type=Path, help='原始 MAT 所在目录，默认 root/tracks')
args = parser.parse_args()
root = args.root.resolve()
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
if os.name == 'nt':
    kernel=ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype=ctypes.c_void_p
    kernel.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
    kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)
sys.path[:0] = [str(Path(__file__).resolve().parent),str(Path(__file__).resolve().parent/'src'), str(root/'dependencies'), str(root/'src')]
sys.dont_write_bytecode = True
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes
from skimage.morphology import skeletonize
from ulmvis.data.discovery import DataSource
from ulmvis.data.mat_reader import load_tracks
from full_space_core import Grid, track_geometry, track_voxels, file_support

cache = root/'outputs'/'full_space_20um'
out = args.output.resolve() if args.output else cache
if not out.is_relative_to(root/'outputs'): raise ValueError('输出目录必须位于本软件 outputs 中')
out.mkdir(parents=True, exist_ok=True)
baseline_path = cache/'original_backup/vessel/reconstruction_report.json'
if not baseline_path.exists(): baseline_path = root/'assets/vessel/reconstruction_report.json'
if not baseline_path.exists(): baseline_path = Path(__file__).resolve().parent/'configs/ulmvis/reconstruction_defaults.json'
baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
config = baseline['effective_config']
if args.config:
    if (out/'inventory.json').exists(): raise ValueError('请为本次重建使用新的输出目录')
    requested = json.loads(args.config.read_text(encoding='utf-8'))
    config['spacing_mm'] = requested['spacing_mm']
    config['segmentation'].update(requested['segmentation'])
    config['preparation'].update(requested['preparation'])
spacing = float(config['spacing_mm'])
seg = config['segmentation']
gap = float(config['preparation']['max_time_gap_s'])*1000
edge = float(config['preparation']['max_edge_mm'])
values = [spacing,gap,edge,seg['gaussian_sigma_mm'],seg['low'],seg['high'],seg['seed_tracks'],seg['seed_files'],seg['min_component_voxels']]
if not all(math.isfinite(float(v)) and float(v)>0 for v in values): raise ValueError('参数必须是有限正数')
if seg['low']>seg['high']: raise ValueError('弱阈值不能大于强阈值')
for key in ('seed_tracks','seed_files','min_component_voxels'):
    if int(seg[key])!=seg[key]: raise ValueError('轨迹数、文件数和体素数必须为整数')

def log(event, **kw):
    print(json.dumps(dict(event=event, **kw), ensure_ascii=False), flush=True)

def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2), b''):
            h.update(b)
    return h.hexdigest()

def load(path):
    source = DataSource(path, path.name, path.name, path.stat().st_size, path.stat().st_size)
    return load_tracks(path, source, variable='tracks', max_tracks=2**63-1,
                       max_points=2**63-1, strategy='first', seed=0)

class Memory(ctypes.Structure):
    _fields_ = [('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['total','available','tp','ap','tv','av','ex']]
m = Memory(); m.length=ctypes.sizeof(m)
ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
log('memory', total_gib=m.total/2**30, available_gib=m.available/2**30)

input_directory = args.input.resolve() if args.input else root/'tracks'
paths = sorted(input_directory.glob('*.mat'))
assert 1 <= len(paths) <= 16
if seg['seed_files']>len(paths): raise ValueError('种子文件数超过当前 MAT 文件数')
count_dir = out
# Reuse immutable old votes only after checking every source hash and geometry setting.
if args.output and out != cache and (cache/'counts_complete.json').exists():
    cached = json.loads((cache/'inventory.json').read_text(encoding='utf-8'))
    if spacing == cached['grid']['spacing_mm'] and gap == 10. and edge == .15:
        if [p.name for p in paths] == [r['name'] for r in cached['files']]:
            same = True
            for p,r in zip(paths,cached['files']):
                log('check_source',file=p.name)
                same = (sha(p)==r['sha256']) and same
            if same:
                save_json(out/'inventory.json',cached)
                count_dir = cache
                log('reuse_counts')
inventory_path = out/'inventory.json'
if not inventory_path.exists():
    bounds = np.array([[np.inf,-np.inf]]*3)
    records = []
    for path in paths:
        loaded = load(path)
        local = np.array([[np.inf,-np.inf]]*3)
        finite_points = 0
        for raw in loaded.tracks:
            xyz, finite, edges, _ = track_geometry(raw.values,gap,edge)
            if finite.any():
                local[:,0] = np.minimum(local[:,0],xyz[finite].min(axis=0))
                local[:,1] = np.maximum(local[:,1],xyz[finite].max(axis=0))
                finite_points += int(finite.sum())
        assert np.isfinite(local).all()
        bounds[:,0] = np.minimum(bounds[:,0],local[:,0])
        bounds[:,1] = np.maximum(bounds[:,1],local[:,1])
        records.append(dict(name=path.name, sha256=sha(path), tracks=len(loaded.tracks),
                            points=loaded.points_retained, finite_points=finite_points,
                            rejected_cells=list(loaded.rejected_cells), bounds_xyz_mm=local.tolist()))
        log('scan', file=path.name, tracks=len(loaded.tracks), bounds=local.tolist())
        del loaded; gc.collect()
    # Match old grid phase and four-voxel padding, extending only its spatial extent.
    grid = Grid.from_bounds(bounds, spacing, padding=4)
    inventory = dict(files=records, bounds_xyz_mm=bounds.tolist(), grid=grid.metadata(),
                     track_count=sum(r['tracks'] for r in records), point_count=sum(r['points'] for r in records))
    save_json(inventory_path, inventory)
else:
    inventory = json.loads(inventory_path.read_text(encoding='utf-8'))
    assert [p.name for p in paths] == [r['name'] for r in inventory['files']]
    for path, rec in zip(paths,inventory['files']):
        assert sha(path) == rec['sha256'], 'Source data changed'
    grid = Grid.from_metadata(inventory['grid'])
log('grid', **grid.metadata(), voxels=int(np.prod(grid.shape)))
if np.prod(grid.shape)>300_000_000: raise ValueError('当前网格超过 3 亿体素；请增大体素边长以控制内存占用')
if shutil.disk_usage(out).free < int(np.prod(grid.shape))*32: raise ValueError('磁盘空间不足，请清理空间或增大体素边长')

if not (count_dir/'counts_complete.json').exists():
    counts = np.lib.format.open_memmap(out/'track_count.npy', mode='w+', dtype=np.uint32, shape=grid.shape)
    bits = np.lib.format.open_memmap(out/'source_file_bits.npy', mode='w+', dtype=np.uint16, shape=grid.shape)
    counts[:] = 0; bits[:] = 0
    overlays = []; sampled_ids = []
    for fi,(path,rec) in enumerate(zip(paths,inventory['files'])):
        assert sha(path) == rec['sha256']
        loaded = load(path)
        assert len(loaded.tracks) == rec['tracks'] and loaded.points_retained == rec['points']
        # Sampling applies exclusively to the optional display overlay.
        sample_ids = set(np.linspace(0,len(loaded.tracks)-1,min(20,len(loaded.tracks)),dtype=int).tolist())
        for ti,raw in enumerate(loaded.tracks):
            ids = track_voxels(raw.values,grid,max_gap_ms=gap,max_edge_mm=edge)
            counts.ravel()[ids] += 1
            bits.ravel()[ids] |= np.uint16(1 << fi)
            if ti in sample_ids:
                xyz,finite,edges,_ = track_geometry(raw.values,gap,edge)
                selected = np.flatnonzero(edges)
                if len(selected):
                    overlays.append(np.stack([xyz[selected],xyz[selected+1]],axis=1).astype(np.float32))
                    sampled_ids.append(raw.track_id)
        counts.flush(); bits.flush()
        log('accumulate', completed=fi+1, total=len(paths), file=path.name)
        del loaded; gc.collect()
    np.save(out/'track_overlay.npy',np.concatenate(overlays) if overlays else np.empty((0,2,3),dtype=np.float32))
    save_json(out/'counts_complete.json',dict(display_track_ids=sampled_ids))
    del counts,bits; gc.collect()
counts = np.load(count_dir/'track_count.npy',mmap_mode='r')
bits = np.load(count_dir/'source_file_bits.npy',mmap_mode='r')

if not (out/'mask.npy').exists():
    log('smoothing', sigma_mm=seg['gaussian_sigma_mm'])
    smooth = np.lib.format.open_memmap(out/'smoothed.npy',mode='w+',dtype=np.float32,shape=grid.shape)
    # SciPy's default reflect boundary and truncate=4 match gaussian_filter defaults.
    ndimage.gaussian_filter(counts, sigma=seg['gaussian_sigma_mm']/spacing, output=smooth)
    smooth.flush()
    log('segment')
    weak = np.asarray(smooth >= seg['low'])
    strong = (smooth >= seg['high']) & (counts >= seg['seed_tracks']) & (file_support(bits) >= seg['seed_files'])
    labels = np.lib.format.open_memmap(out/'labels.npy',mode='w+',dtype=np.int32,shape=grid.shape)
    number = ndimage.label(weak,structure=np.ones((3,3,3),dtype=bool),output=labels)
    del weak,smooth; gc.collect()
    sizes = np.bincount(labels.ravel(),minlength=number+1)
    seeded = np.zeros(number+1,dtype=bool)
    seeded[np.unique(labels[strong])] = True
    keep = seeded & (sizes >= seg['min_component_voxels']); keep[0] = False
    mask = np.lib.format.open_memmap(out/'mask.pending.npy',mode='w+',dtype=bool,shape=grid.shape)
    for x in range(grid.shape[0]): mask[x] = keep[labels[x]]
    mask.flush()
    save_json(out/'segmentation.json',dict(components=int(keep.sum()),mask_voxels=int(sizes[keep].sum()),strong_voxels=int(strong.sum())))
    del labels,strong,mask; gc.collect()
    (out/'mask.pending.npy').replace(out/'mask.npy')
mask = np.load(out/'mask.npy',mmap_mode='r')
metrics = json.loads((out/'segmentation.json').read_text())
if metrics['mask_voxels'] == 0: raise ValueError('这些参数没有保留下血管区域，请降低阈值或种子要求。旧模型未改变。')
assets = out/'assets'; assets.mkdir(exist_ok=True)
if not (assets/'vessel_surface.npz').exists():
    log('marching_cubes')
    vertices,faces,_,_ = marching_cubes(mask,level=.5,spacing=(spacing,)*3)
    vertices += np.asarray(grid.origin)+spacing/2
    np.savez_compressed(assets/'vessel_surface.npz',vertices_xyz_mm=vertices.astype(np.float32),triangles=faces.astype(np.int32))
    log('surface', vertices=len(vertices), triangles=len(faces))
    del vertices,faces; gc.collect()
if not (out/'skeleton.npy').exists():
    log('skeletonize')
    skeleton = skeletonize(np.array(mask),method='lee')
    np.save(out/'skeleton.npy',skeleton)
    del skeleton; gc.collect()
skeleton = np.load(out/'skeleton.npy',mmap_mode='r')
if not (assets/'overlay_segments.npz').exists():
    coords = np.argwhere(skeleton)
    segments = []
    for dx in range(-1,2):
        for dy in range(-1,2):
            for dz in range(-1,2):
                if (dx,dy,dz) <= (0,0,0): continue
                q = coords+np.array([dx,dy,dz])
                ok = ((q>=0)&(q<grid.shape)).all(axis=1)
                ids = np.flatnonzero(ok)
                ids = ids[skeleton[tuple(q[ids].T)]]
                if len(ids):
                    endpoints = np.stack([coords[ids],q[ids]],axis=1)
                    segments.append(((endpoints+.5)*spacing+np.asarray(grid.origin)).astype(np.float32))
    np.savez_compressed(assets/'overlay_segments.npz',skeleton=np.concatenate(segments) if segments else np.empty((0,2,3),dtype=np.float32),tracks=np.load(count_dir/'track_overlay.npy'))
    del segments,coords; gc.collect()

log('validate')
with np.load(assets/'vessel_surface.npz') as data:
    v,f = data['vertices_xyz_mm'],data['triangles']
    assert np.isfinite(v).all() and f.min()>=0 and f.max()<len(v)
    mesh_bounds = np.stack([v.min(axis=0),v.max(axis=0)],axis=1)
    metrics.update(mesh_vertices=len(v),mesh_triangles=len(f),mesh_bounds_xyz_mm=mesh_bounds.tolist())
    del v,f
assert not any(np.any(np.take(mask,index,axis=axis)) for axis in range(3) for index in (0,-1)), 'Mask touches grid boundary'
metrics.update(volume_mm3=metrics['mask_voxels']*spacing**3,skeleton_voxels=int(skeleton.sum()),
               track_voxel_votes=int(counts.sum(dtype=np.uint64)))
sampled = json.loads((count_dir/'counts_complete.json').read_text())['display_track_ids']
metrics['display_sample_tracks'] = len(sampled)
config = json.loads(json.dumps(config)); config['roi_xyz_mm']=None
config['output_dir']=str(out.relative_to(root)); config['voxel_cache']=str(count_dir.relative_to(root))
config['source_inventory']=str((out/'inventory.json').relative_to(root))
report = dict(method='All MAT tracks; per-track unique voxel votes; Gaussian; seeded 26-connected hysteresis; Lee skeleton; marching cubes',
              scope='Full spatial bounds of all finite source trajectories; no ROI cropping',source_files=len(paths),
              source_mat_sha256_all_match=True,grid=grid.metadata(),effective_config=config,metrics=metrics,
              track_count=inventory['track_count'],point_count=inventory['point_count'],
              input_bounds_xyz_mm=inventory['bounds_xyz_mm'],display_track_ids=sampled,
              validation=dict(all_source_files_processed=True,no_track_or_point_sampling_for_reconstruction=True,
                              all_track_voxels_in_grid=True,finite_mesh_and_valid_faces=True,mask_clear_of_grid_boundary=True,
                              full_input_bounds_used=True),
              not_performed=['anatomical validation','trained-model inference','new branch graph extraction or pruning'])
save_json(assets/'reconstruction_report.json',report)
log('complete',**metrics)
