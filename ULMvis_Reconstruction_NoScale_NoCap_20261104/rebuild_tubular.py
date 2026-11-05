# 中文说明：导出版本默认半径缩放 1.0、无上限；保留 0.022 mm 下限和现有几何重建算法。
"""Make a smooth, spatially connected tube representation from supported centerlines."""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize
from skimage.measure import marching_cubes

from tubular_core import centerline_paths,sampled_support_radius


def log(event,**fields): print(json.dumps(dict(event=event,**fields),ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--directory',default='outputs/no_scale_no_cap')
    parser.add_argument('--radius-scale',type=float,default=1.0,help='半径系数，默认 1.0，不缩小')
    parser.add_argument('--minimum-radius-mm',type=float,default=.022)
    parser.add_argument('--maximum-radius-mm',type=float,default=None,help='可选半径上限（mm）；默认不设置上限')
    parser.add_argument('--no-radius-cap', action='store_true', help='兼容旧命令：明确取消半径上限；本版本默认已经无上限')
    parser.add_argument('--reuse-field',action='store_true',help='Reuse a field only after exact centerline/radius verification')
    args=parser.parse_args(); begun=time.perf_counter()
    # 空值表示没有半径上限；旧命令中的 --no-radius-cap 仍可使用。
    if args.no_radius_cap: args.maximum_radius_mm=None
    args.no_radius_cap=args.maximum_radius_mm is None
    if not np.isfinite(args.radius_scale) or not 0<args.radius_scale<=1:
        parser.error('半径系数必须是 (0, 1] 内的有限数值')
    if not np.isfinite(args.minimum_radius_mm) or args.minimum_radius_mm<=0:
        parser.error('半径下限必须是有限正数')
    if args.maximum_radius_mm is not None and (not np.isfinite(args.maximum_radius_mm) or args.maximum_radius_mm<args.minimum_radius_mm):
        parser.error('显式设置的半径上限必须是有限数值，且不小于下限')
    root=args.root.resolve(); directory=(root/args.directory).resolve()
    if not directory.is_relative_to(root/'outputs'): parser.error('Output must stay in workspace')
    if (directory/'assets/tubular_report.json').exists(): parser.error('Tube model already complete')
    grid=json.loads((root/'outputs/full_space_20um/inventory.json').read_text())['grid']
    spacing=grid['spacing_mm']; origin=np.asarray(grid['origin_mm'])+spacing/2
    mask=np.load(directory/'main_mask.npy',mmap_mode='r')
    path=directory/'skeleton.npy'
    if path.exists(): skeleton=np.load(path,mmap_mode='r')
    elif (directory/'skeleton-working.npy').exists(): skeleton=np.load(directory/'skeleton-working.npy',mmap_mode='r')
    else: skeleton=skeletonize(mask,method='lee')
    coords=np.argwhere(skeleton); del skeleton
    log('estimate_support_radii',skeleton_points=len(coords))
    radius=sampled_support_radius(mask,coords,spacing)
    # 默认公式：r = max(EDT(mask) × spacing, 0.022 mm)，既不乘 0.75，也不截到 0.12 mm。
    # above_120um 统计只用于版本对照，不参与半径运算。
    scaled=radius*args.radius_scale
    radius=np.maximum(scaled,args.minimum_radius_mm) if args.no_radius_cap else np.clip(scaled,args.minimum_radius_mm,args.maximum_radius_mm)
    (directory/'assets').mkdir(exist_ok=True)
    stats=dict(samples=len(radius),above_120um=int(np.count_nonzero(scaled>.12)),scaled_max_mm=float(scaled.max()),scaled_quantiles_mm=np.quantile(scaled,[0,.5,.9,.95,.99,1]).tolist(),applied_max_mm=float(radius.max()),no_radius_cap=args.no_radius_cap)
    (directory/'assets/radius_statistics.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    log('radius_statistics',**stats)
    log('regularize_centerlines')
    chains,metrics=centerline_paths(coords,radius,spacing=spacing)
    del coords,radius,mask
    samples=np.concatenate([c[0] for c in chains]); radii=np.concatenate([c[1] for c in chains])
    offsets=np.r_[0,np.cumsum([len(c[0]) for c in chains])]
    centerline_path=directory/'assets/regularized_centerlines.npz'
    payload=dict(xyz_mm=(samples*spacing+origin).astype(np.float32),radius_mm=radii.astype(np.float32),offsets=offsets)
    if args.reuse_field:
        with np.load(centerline_path,allow_pickle=False) as previous:
            if any(not np.array_equal(previous[k],v) for k,v in payload.items()):
                parser.error('Prepared centerlines or radius parameters differ; regenerate the field')
    else:
        np.savez_compressed(centerline_path,**payload)
    del payload
    shape=tuple(grid['shape_xyz'])
    if args.reuse_field:
        field=np.load(directory/'tube_implicit.npy',mmap_mode='c')
        if field.shape!=shape: parser.error('Prepared field grid differs')
        del samples,radii,chains
        log('reuse_verified_field')
    else:
        radius_map=np.lib.format.open_memmap(directory/'tube_radius_field.npy',mode='w+',dtype=np.float32,shape=shape)
        radius_map[:]=0
        voxels=np.rint(samples).astype(int)
        ids=np.ravel_multi_index(voxels.T,shape)
        np.maximum.at(radius_map.ravel(),ids,radii)
        radius_map.flush(); actual_max_radius=float(radii.max())
        del samples,radii,voxels,ids,chains; gc.collect()
        field=np.lib.format.open_memmap(directory/'tube_implicit.npy',mode='w+',dtype=np.float32,shape=shape)
        # 无上限时按实际最大半径设置分块重叠，避免漏算粗管。
        halo=int(np.ceil((actual_max_radius if args.no_radius_cap else args.maximum_radius_mm)/spacing))+4
        for start in range(0,shape[0],40):
            stop=min(start+40,shape[0]); left=max(0,start-halo); right=min(shape[0],stop+halo)
            local=np.asarray(radius_map[left:right])
            distance,nearest=ndimage.distance_transform_edt(local==0,return_indices=True)
            # 使用最近中心线体素的半径构造隐式场，不是对所有变半径球逐一求并集。
            signed=local[tuple(nearest)]-distance*spacing
            field[start:stop]=np.maximum(signed[start-left:stop-left],-spacing*5)
            del distance,nearest,signed
            log('tube_field',completed=stop,total=shape[0])
        field.flush(); del radius_map; gc.collect()
        ndimage.gaussian_filter(field,sigma=.45,output=field)
        field.flush()
    log('tube_surface')
    # 等值面向外偏移 0.1 μm，避免 float32 恰好为零的鞍点接触；此参数保持不变。
    vertices,faces,_,_=marching_cubes(field,level=-.0001,spacing=(spacing,)*3,allow_degenerate=False)
    del field
    os.environ['MPLCONFIGDIR']=str(root/'cache/ulmvis/matplotlib')
    os.environ['PYVISTA_USERDATA_PATH']=str(root/'cache/ulmvis/pyvista')
    import pyvista as pv
    mesh=pv.PolyData(vertices+origin,np.column_stack((np.full(len(faces),3),faces)).ravel())
    del vertices,faces
    cells_before=mesh.n_cells
    mesh=mesh.connectivity('largest',label_regions=False)
    metrics['tube_cells_excluded_from_main_surface']=int(cells_before-mesh.n_cells)
    log('tube_topology',triangles=mesh.n_cells,open_edges=mesh.n_open_edges)
    mesh=mesh.smooth_taubin(n_iter=30,pass_band=.08,normalize_coordinates=True,boundary_smoothing=False)
    # 保留完整网格，避免激进简化在细分支处产生非流形接触。
    mesh=mesh.compute_normals(consistent_normals=True,auto_orient_normals=True)
    regions=len(np.unique(mesh.connectivity('all')['RegionId']))
    if regions!=1 or mesh.n_open_edges or not np.isfinite(mesh.points).all():
        raise ValueError(f'Invalid tubular model: regions={regions}, bad_edges={mesh.n_open_edges}')
    mesh.save(directory/'assets/tubular_vessels.vtp')
    mesh.save(directory/'assets/tubular_vessels.stl')
    metrics.update(mesh_components=regions,open_edges=int(mesh.n_open_edges),mesh_triangles=mesh.n_cells,
                   mesh_vertices=mesh.n_points,elapsed_s=time.perf_counter()-begun)
    report=dict(method='Regularized skeleton graph; support-derived radii with a lower bound; nearest-centerline radius field; smooth manifold surface',
                metrics=metrics,settings=dict(radius_scale=args.radius_scale,minimum_radius_mm=args.minimum_radius_mm,
                                             maximum_radius_mm=None if args.no_radius_cap else args.maximum_radius_mm,field_sigma_voxels=.45,
                                             contour_level_mm=-.0001),
                scope='Tubular display approximation of the principal supported network',
                limitations=['Circular cross-sections and a radius floor are modeling assumptions; the default has no upper radius cap',
                             'This is not a measured lumen surface or a validated anatomical reconstruction',
                             'Short terminal branches under 60 micrometers are pruned in this display only',
                             'Original observations and density surfaces are retained separately'])
    (directory/'assets/tubular_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    log('complete',**metrics)


if __name__=='__main__': main()
