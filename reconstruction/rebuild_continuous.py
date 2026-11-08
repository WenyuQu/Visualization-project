# 中文说明：连续网络入口：依据密度证据恢复主网络，记录推断补桥，并重新计算骨架。
"""Build a smooth connected display model from an audited full-data baseline."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage

from continuous_core import component_summary, recover_main_network, endpoint_bridges, apply_bridges


def log(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False), flush=True)


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline', default='outputs/full_space_20um')
    parser.add_argument('--output', default='outputs/no_scale_no_cap')
    parser.add_argument('--low', type=float, default=1.25)
    parser.add_argument('--max-gap-mm', type=float, default=.12)
    parser.add_argument('--resume-incomplete', action='store_true', help='Retry an incomplete output; never replace a completed result')
    args = parser.parse_args()
    started = perf_counter()
    root = args.root.resolve()
    base = (root/args.baseline).resolve()
    out = (root/args.output).resolve()
    if not base.is_relative_to(root) or not out.is_relative_to(root/'outputs'):
        parser.error('Input and output must stay in the workspace outputs')
    if (out/'assets/reconstruction_report.json').exists():
        parser.error('This output is complete; choose a new output directory')
    out.mkdir(parents=True, exist_ok=args.resume_incomplete)
    inventory = json.loads((base/'inventory.json').read_text())
    baseline_report = json.loads((base/'assets/reconstruction_report.json').read_text())
    spacing = inventory['grid']['spacing_mm']
    origin = np.asarray(inventory['grid']['origin_mm'])+spacing/2
    baseline = np.load(base/'mask.npy', mmap_mode='r')
    density = np.load(base/'smoothed.npy', mmap_mode='r')
    if args.low > baseline_report['effective_config']['segmentation']['low']:
        parser.error('Recovery threshold must not exceed the original weak threshold')
    log('recover_supported_network', threshold=args.low)
    recovered, detached, metrics = recover_main_network(baseline, density, args.low)
    # Search for inferred continuations on the original skeleton, before recovery
    # thickens its endpoints. Every proposal is recorded, including unused ones.
    log('check_short_gaps')
    labels, _, _ = component_summary(baseline)
    proposals = endpoint_bridges(np.load(base/'skeleton.npy', mmap_mode='r'), labels,
                                 density, spacing, max_gap_mm=args.max_gap_mm)
    del labels
    # Grow all supported islands for bridge connectivity, then select the main
    # resulting network. Recovery never crosses a below-threshold corridor unless
    # an explicit, direction- and evidence-tested bridge was proposed there.
    if proposals:
        candidate = ndimage.binary_propagation(baseline, structure=np.ones((3,3,3)), mask=(density >= args.low)|baseline)
        candidate_labels, _, _ = component_summary(candidate)
        applied = [item for item in proposals
                   if candidate_labels[tuple(item['a'])] != candidate_labels[tuple(item['b'])]]
        del candidate_labels
        candidate, inferred = apply_bridges(candidate, applied)
        labels, sizes, main_id = component_summary(candidate)
        recovered = labels == main_id
        inferred &= recovered
        detached = baseline & ~recovered
        np.save(out/'inferred_bridge_voxels.npy', inferred)
        metrics['inferred_bridge_voxels'] = int(inferred.sum())
        metrics['applied_bridges'] = len(applied)
        del candidate, labels, inferred
    else:
        metrics.update(inferred_bridge_voxels=0, applied_bridges=0)
    metrics.update(recovered_voxels=int(recovered.sum()),
                   recovered_original_voxels=int(np.count_nonzero(baseline & recovered)),
                   detached_original_voxels=int(detached.sum()),
                   added_supported_voxels=int(np.count_nonzero(recovered & ~baseline)))
    metrics['original_mask_retained_fraction'] = metrics['recovered_original_voxels']/metrics['baseline_voxels']
    save_json(out/'recovery_metrics.json', metrics)
    np.save(out/'main_mask.npy', recovered)
    np.save(out/'detached_observations.npy', detached)
    save_json(out/'bridge_proposals.json', proposals)
    log('recovery_complete', **metrics, proposed_bridges=len(proposals))
    del baseline, density
    gc.collect()

    os.environ['MPLCONFIGDIR'] = str(root/'cache/ulmvis/matplotlib')
    os.environ['PYVISTA_USERDATA_PATH'] = str(root/'cache/ulmvis/pyvista')
    import pyvista as pv
    from skimage.measure import marching_cubes
    from skimage.morphology import skeletonize

    assets = out/'assets'; assets.mkdir(exist_ok=args.resume_incomplete)
    log('surface')
    # A subvoxel scalar transition avoids non-manifold diagonal contacts in a
    # binary marching-cubes surface. A one-voxel-wide line survives this level.
    contour_field = ndimage.gaussian_filter(recovered.astype(np.float32), sigma=.55)
    vertices, faces, _, _ = marching_cubes(contour_field, level=.40, spacing=(spacing,)*3,
                                         allow_degenerate=False)
    del contour_field
    vertices += origin
    mesh = pv.PolyData(vertices, np.column_stack((np.full(len(faces), 3), faces)).ravel())
    del vertices, faces
    # Explicit mesh connectivity also excludes diagonal-only voxel contacts and
    # detached internal cavities. The untouched mask remains available for audit.
    cells_before = mesh.n_cells
    mesh = mesh.connectivity('largest', label_regions=False).extract_surface(algorithm='dataset_surface')
    metrics['surface_cells_before_connectivity'] = int(cells_before)
    metrics['surface_cells_removed_by_connectivity'] = int(cells_before-mesh.n_cells)
    log('smooth_surface', triangles=mesh.n_cells)
    # Sinc/Taubin surface smoothing reduces voxel stairs with less shrinkage
    # than repeated Laplacian smoothing. Connectivity is not fabricated here.
    original_volume = abs(mesh.volume)
    mesh = mesh.smooth_taubin(n_iter=80, pass_band=.035, boundary_smoothing=False,
                             non_manifold_smoothing=True, normalize_coordinates=True)
    metrics['surface_volume_change_fraction'] = abs(mesh.volume)/original_volume-1
    log('simplify_surface')
    # Some VTK simplification candidates create non-manifold edges in thin
    # branches. Accept an LOD only after checking it, otherwise keep the mesh.
    lod = mesh.decimate(.50, volume_preservation=True)
    if lod.n_open_edges == 0:
        mesh = lod
        metrics['simplification_accepted'] = True
    else:
        metrics['simplification_accepted'] = False
        log('keep_full_topology', rejected_lod_open_edges=lod.n_open_edges)
    del lod
    mesh = mesh.compute_normals(consistent_normals=True, auto_orient_normals=True)
    mesh.save(assets/'vessels.vtp')
    mesh.save(assets/'vessels.stl')
    faces = mesh.faces.reshape(-1,4)[:,1:]
    np.savez_compressed(assets/'vessel_surface.npz', vertices_xyz_mm=mesh.points.astype(np.float32),
                        triangles=faces.astype(np.int32))
    n_regions = len(np.unique(mesh.connectivity('all')['RegionId']))
    if n_regions != 1 or not np.isfinite(mesh.points).all() or mesh.n_open_edges:
        raise ValueError(f'Mesh validation failed: regions={n_regions}, open edges={mesh.n_open_edges}')
    metrics.update(mesh_vertices=int(mesh.n_points), mesh_triangles=int(mesh.n_cells),
                   mesh_components=int(n_regions), open_edges=int(mesh.n_open_edges),
                   mesh_volume_mm3=float(abs(mesh.volume)))
    del mesh, faces
    log('skeleton')
    skeleton = skeletonize(recovered, method='lee')
    np.save(out/'skeleton.npy', skeleton)
    coords = np.argwhere(skeleton)
    segments = []
    for offset in [(a,b,c) for a in range(-1,2) for b in range(-1,2) for c in range(-1,2) if (a,b,c)>(0,0,0)]:
        q = coords+offset
        ok = ((q>=0)&(q<np.asarray(skeleton.shape))).all(axis=1)
        ids = np.flatnonzero(ok)
        ids = ids[skeleton[tuple(q[ids].T)]]
        if len(ids):
            segments.append((np.stack((coords[ids],q[ids]),axis=1)*spacing+origin).astype(np.float32))
    np.savez_compressed(assets/'overlay_segments.npz', skeleton=np.concatenate(segments),
                        tracks=np.load(base/'track_overlay.npy'))
    if detached.any():
        log('preserve_detached_observations')
        v, f, _, _ = marching_cubes(detached, level=.5, spacing=(spacing,)*3)
        islands = pv.PolyData(v+origin,np.column_stack((np.full(len(f),3), f)).ravel())
        islands.smooth_taubin(n_iter=15,pass_band=.15,normalize_coordinates=True).save(assets/'detached_observations.vtp')
    metrics.update(components=1, mask_voxels=int(recovered.sum()),
                   volume_mm3=int(recovered.sum())*spacing**3, skeleton_voxels=int(skeleton.sum()),
                   display_sample_tracks=baseline_report['metrics']['display_sample_tracks'],
                   proposed_bridges=len(proposals), elapsed_s=perf_counter()-started)
    report = dict(method='Density-bounded main-network recovery; evidence/direction-tested endpoint proposals; largest connected surface; Taubin smoothing',
                  scope='Continuous display of the principal observed network; detached observations preserved as optional overlay',
                  source_dataset='https://zenodo.org/records/10204813', source_files=len(inventory['files']),
                  track_count=inventory['track_count'], point_count=inventory['point_count'],
                  grid=inventory['grid'], effective_config=baseline_report['effective_config'], metrics=metrics,
                  settings=dict(low=args.low, maximum_inferred_gap_mm=args.max_gap_mm,
                                contour_sigma_voxels=.55, contour_level=.40,
                                taubin_iterations=80, taubin_pass_band=.035, decimation=.50),
                  limitations=['Not a validated anatomical lumen or complete vascular topology',
                               'Detached measured structures are hidden by default, never discarded from source',
                               'No artificial microbubbles have been added to the evidence',
                               'Volume and radii depend on display segmentation parameters'])
    save_json(assets/'reconstruction_report.json', report)
    save_json(out/'source_inventory.json', inventory)
    log('complete', **metrics)


if __name__ == '__main__':
    main()
