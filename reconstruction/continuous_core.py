# 中文说明：连续性恢复算法：0.12 mm 是断点连接距离，和已取消的半径上限无关。
"""Evidence-bounded continuity recovery; inferred bridges remain explicitly recorded."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

NEIGHBOURS = ndimage.generate_binary_structure(3, 3)


def component_summary(mask):
    labels, number = ndimage.label(mask, structure=NEIGHBOURS)
    sizes = np.bincount(labels.ravel(), minlength=number + 1)
    sizes[0] = 0
    largest = int(sizes.argmax()) if number else 0
    return labels, sizes, largest


def recover_main_network(baseline, density, low):
    """Grow the largest measured-support seed only through a bounded density mask.

    This is spatial accumulation, never a claim of synchronized trajectories or
    actual vessel lumen. Unreachable measured islands are returned separately.
    """
    if not np.isfinite(low) or low <= 0:
        raise ValueError('low must be finite and positive')
    baseline = np.asarray(baseline, dtype=bool)
    density = np.asarray(density)
    if baseline.shape != density.shape or not baseline.any():
        raise ValueError('A nonempty seed mask and matching density are required')
    labels, sizes, largest = component_summary(baseline)
    seed = labels == largest
    candidate = np.asarray(density >= low) | seed
    recovered = ndimage.binary_propagation(seed, structure=NEIGHBOURS, mask=candidate)
    detached = baseline & ~recovered
    metrics = dict(baseline_components=int(len(sizes)-1), baseline_voxels=int(baseline.sum()),
                   baseline_main_voxels=int(sizes[largest]), recovered_voxels=int(recovered.sum()),
                   recovered_original_voxels=int(np.count_nonzero(baseline & recovered)),
                   detached_original_voxels=int(detached.sum()),
                   added_supported_voxels=int(np.count_nonzero(recovered & ~baseline)),
                   recovery_density_threshold=float(low))
    return recovered, detached, metrics


def endpoint_bridges(skeleton, labels, density, spacing, *, max_gap_mm=.12,
                     max_angle_deg=35., min_density=.25, mean_density=.7):
    """Suggest short, facing endpoint pairs from distinct components.

    Straight bridges require density along the entire corridor; no nearest-
    neighbour connection of every island. Tangents are estimated over 0.1 mm.
    Output coordinates are voxel indices. This is an inference, not observation.
    """
    if max_gap_mm <= 0 or spacing <= 0:
        raise ValueError('Positive spacing and gap required')
    coords = np.argwhere(skeleton)
    if not len(coords):
        return []
    tree = cKDTree(coords)
    neighbours = tree.query_ball_point(coords, np.sqrt(3)+.01, return_length=True)
    endpoints = coords[neighbours == 2]
    if len(endpoints) < 2:
        return []
    index = {tuple(p): i for i, p in enumerate(coords)}
    tangents = []
    window = max(3, round(.10/spacing))
    for endpoint in endpoints:
        previous = None
        current = endpoint
        trace = [endpoint]
        for _ in range(window):
            options = [coords[i] for i in tree.query_ball_point(current, np.sqrt(3)+.01)
                       if not np.array_equal(coords[i], current)
                       and (previous is None or not np.array_equal(coords[i], previous))]
            if len(options) != 1:
                break
            previous, current = current, options[0]
            trace.append(current)
        delta = endpoint-trace[-1]
        norm = np.linalg.norm(delta)
        tangents.append(delta/norm if norm and len(trace) >= 3 else np.zeros(3))
    tangent = np.asarray(tangents)
    pairs = cKDTree(endpoints).query_pairs(max_gap_mm/spacing)
    cosine = np.cos(np.deg2rad(max_angle_deg))
    accepted = []
    for i, j in pairs:
        a, b = endpoints[i], endpoints[j]
        la, lb = int(labels[tuple(a)]), int(labels[tuple(b)])
        if la == lb or la == 0 or lb == 0:
            continue
        delta = b-a
        length = np.linalg.norm(delta)
        direction = delta/length
        if np.dot(tangent[i], direction) < cosine or np.dot(tangent[j], -direction) < cosine:
            continue
        samples = np.linspace(a, b, max(4, int(np.ceil(length*3))))
        evidence = ndimage.map_coordinates(density, samples.T, order=1, prefilter=False)
        if evidence.min() < min_density or evidence.mean() < mean_density:
            continue
        accepted.append(dict(a=a.tolist(), b=b.tolist(), component_a=la, component_b=lb,
                             gap_mm=float(length*spacing), minimum_density=float(evidence.min()),
                             mean_density=float(evidence.mean()), endpoint_a=int(i), endpoint_b=int(j)))
    # An endpoint may support only one continuation. Avoid inferred loops.
    used = set()
    parent = {}
    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    result = []
    for item in sorted(accepted, key=lambda p: p['gap_mm']):
        i, j = item['endpoint_a'], item['endpoint_b']
        a, b = find(item['component_a']), find(item['component_b'])
        if i in used or j in used or a == b:
            continue
        used.update((i, j)); parent[a] = b
        result.append(item)
    return result


def apply_bridges(mask, bridges, radius_voxels=1):
    """Add explicitly inferred thin corridors; return a distinct inference mask."""
    additions = np.zeros(mask.shape, dtype=bool)
    offsets = np.argwhere(ndimage.generate_binary_structure(3, 1))-1
    for item in bridges:
        a, b = np.asarray(item['a']), np.asarray(item['b'])
        line = np.unique(np.rint(np.linspace(a, b, max(2, int(np.linalg.norm(b-a)*4)))).astype(int), axis=0)
        points = (line[:, None, :]+offsets[None, :, :]).reshape(-1, 3) if radius_voxels else line
        valid = ((points >= 0) & (points < np.asarray(mask.shape))).all(axis=1)
        additions[tuple(points[valid].T)] = True
    additions &= ~mask
    return mask | additions, additions
