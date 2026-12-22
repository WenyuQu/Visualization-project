"""Select a side-on view of a continuous segment from the measured positions in the film's final hold."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

from ulmvis.measured.film import Shot, SECONDS, ZOOM_END


def _hold_samples(playback, start, rate, ordered):
    # Slow playback can map several film times to one acquisition frame. Count that frame once.
    positions = sorted({int(playback.from_seconds(start+t*rate, ordered))
                        for t in np.linspace(ZOOM_END, SECONDS, 24, endpoint=False)})
    points, frames = [], []
    for i, position in enumerate(positions):
        source = playback.source(position, ordered)
        _, local = playback.locate(position, ordered)
        first, stop = source.frames[local-1:local+1]
        rows = source.rows[int(first):int(stop)]
        if len(rows):
            stride = max(1, int(np.ceil(len(rows)/12000)))
            xyz = rows['p'][i % min(stride, len(rows))::stride]
            xyz = xyz[np.isfinite(xyz).all(axis=1)]
            points.append(xyz)
            frames.append(np.full(len(xyz), i, dtype=np.int32))
    if not points:
        return np.empty((0, 3)), np.empty(0, dtype=np.int32), len(positions)
    return np.concatenate(points), np.concatenate(frames), len(positions)


def _seeds(points, low, cell):
    index = np.floor((points-low)/cell).astype(int)
    shape = index.max(axis=0)+1
    counts = np.bincount(np.ravel_multi_index(index.T, shape), minlength=int(np.prod(shape)))
    density = gaussian_filter(counts.reshape(shape).astype('f'), 1.1, mode='constant')
    peaks = np.argwhere((density == maximum_filter(density, size=7)) & (density > .12))
    weights = density[tuple(peaks.T)]
    return low+(peaks[np.argsort(-weights, kind='stable')[:128]]+.5)*cell


def _candidate(points, frame_ids, nframes, tree, seed, half_length, radius, aspect, overview):
    ids = tree.query_ball_point(seed, 1.8*half_length)
    local = points[ids]-seed
    inner = local[np.linalg.norm(local, axis=1) < .48*half_length]
    if len(inner) < 14:
        return
    vals, axes = np.linalg.eigh(np.cov(inner.T))
    if vals[-1] < 1.5*vals[-2]:
        return
    axis = axes[:, -1]
    center = np.zeros(3)
    # Refit to the centre of each populated section, so a single dense clump cannot set the view.
    for _ in range(2):
        offset = local-center
        along = offset@axis
        across = offset-along[:, None]*axis
        tube = (np.abs(along) < half_length) & (np.linalg.norm(across, axis=1) < 1.5*radius)
        sections = np.minimum(8, ((along[tube]/half_length+1)*4.5).astype(int))
        tube_points = local[tube]
        centres = [np.median(tube_points[sections == j], axis=0)
                   for j in range(9) if np.count_nonzero(sections == j) >= 3]
        if len(centres) < 7:
            return
        axis = np.linalg.svd(centres-np.mean(centres, axis=0), full_matrices=False)[2][0]
        mid = np.median(centres, axis=0)
        center = mid-axis*(mid@axis)

    offset = local-center
    along = offset@axis
    radial = np.linalg.norm(offset-along[:, None]*axis, axis=1)
    in_tube = (abs(along) < half_length) & (radial < radius)
    sections = np.minimum(8, ((along[in_tube]/half_length+1)*4.5).astype(int))
    counts = np.bincount(sections, minlength=9)
    # Check coverage along the vessel and across the final hold. A dense single frame can pass only the first test.
    times = np.bincount(frame_ids[np.asarray(ids)[in_tube]], minlength=nframes)
    if np.count_nonzero(counts) < 8 or np.count_nonzero(times) < .75*nframes:
        return
    continuity = np.quantile(counts, .2)
    if continuity < 2:
        return
    # Compare the tube to its immediate surround at equal length (the annulus has 3x the area).
    surround = np.count_nonzero((abs(along) < half_length) & (radial >= radius) & (radial < 2*radius))
    contrast = (3*in_tube.sum()+9)/(surround+9)
    temporal = (1+np.quantile(times, .15))/(1+np.mean(times))
    strength = continuity**.65 * min(contrast, 15.)**.65 * temporal**.4

    normal = overview[2]-axis*np.dot(overview[2], axis)
    if np.linalg.norm(normal) < 1.e-4:
        normal = overview[1]-axis*np.dot(overview[1], axis)
    normal /= np.linalg.norm(normal)
    lateral = np.cross(axis, normal)
    height = max(2.55*half_length/aspect, 1.35*half_length)
    slab = 1.35*radius
    best = None
    for angle in np.deg2rad((0, 30, -30, 60, -60, 90)):
        towards = normal*np.cos(angle)+lateral*np.sin(angle)
        cross = np.cross(towards, axis)
        depth = offset@towards
        transverse = offset@cross
        in_view = (np.abs(along) <= 1.23*half_length) & (np.abs(transverse) <= .52*height) & (np.abs(depth) < slab)
        # Count competing tracks on either side of the projected shaft and favour a clean silhouette.
        clutter = np.count_nonzero(in_view & (np.abs(transverse) > radius*1.25))
        view_score = strength * ((in_tube.sum()+20)/(clutter+20))**.45 * (.92+.08*abs(np.cos(angle)))
        # A shallow diagonal leaves room to see bubble motion along the shaft. Minimise camera roll.
        options = []
        for tilt in np.deg2rad((-24,24)):
            right = axis*np.cos(tilt)-cross*np.sin(tilt)
            up = axis*np.sin(tilt)+cross*np.cos(tilt)
            sign = 1 if right@overview[0]+up@overview[1] >= 0 else -1
            basis = np.stack((sign*right, sign*up, towards))
            options.append((float(np.sum(basis*overview)), basis))
        basis = max(options, key=lambda item: item[0])[1]
        if best is None or view_score > best[0]:
            best = (float(view_score), Shot(seed+center, basis, height, slab))
    return best


def vessel_focus(playback, start, rate, ordered, aspect):
    """Return the ending shot, including the focal half-depth in mm, from the prepared run."""
    reference = playback.data.home('detail', aspect)
    fallback = Shot(reference.center, reference.axes, reference.height, reference.slab)
    points, frames, nframes = _hold_samples(playback, start, rate, ordered)
    if len(points) < 64:
        return fallback
    low = points.min(axis=0)
    span = float(np.ptp(points, axis=0).max())
    if span <= 0:
        return fallback
    overview = playback.data.home('side', aspect).axes
    tree = cKDTree(points)
    # Use proportions of the measured field so segment length and slice depth scale with the dataset.
    candidates = (_candidate(points, frames, nframes, tree, seed, .083*span, .0125*span, aspect, overview)
                  for seed in _seeds(points, low, span/110.))
    best = max((choice for choice in candidates if choice is not None), key=lambda choice: choice[0], default=None)
    return best[1] if best is not None else fallback
