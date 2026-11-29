"""Repeatability of measured motion used only for display opacity."""
from itertools import product
from pathlib import Path
import tempfile

import numpy as np
from numba import njit


GRID_MM = .095
AXES = np.array([v for v in product((-1, 0, 1), repeat=3)
                 if any(v) and next(i for i in v if i) == 1], dtype='f4')
AXES /= np.linalg.norm(AXES, axis=1)[:, None]
# The axis is unsigned for support. The measured gold/blue sign is stored separately.
COMPATIBLE = np.abs(AXES @ AXES.T) >= .79
ANY = len(AXES)


@njit(cache=True)
def sample_motion(rows, origin, shape, spacing=GRID_MM):
    voxel = np.empty(len(rows), np.int32)
    direction = np.full(len(rows), ANY, np.uint8)
    straight = np.zeros(len(rows), np.uint8)
    first = 0
    while first < len(rows):
        end = first + int(rows[first]['span'])
        for i in range(first, end):
            p = rows[i]['p']
            x, y, z = (p - origin) / spacing
            voxel[i] = (int(x) * shape[1] + int(y)) * shape[2] + int(z)
            lo, hi = max(first, i - 2), min(end - 1, i + 2)
            travel = 0.
            for j in range(lo, hi):
                a, b = rows[j]['p'], rows[j+1]['p']
                travel += ((b[0]-a[0])**2 + (b[1]-a[1])**2 + (b[2]-a[2])**2)**.5
            if travel < 1.e-6:
                continue
            a, b = rows[lo]['p'], rows[hi]['p']
            dx, dy, dz = b[0]-a[0], b[1]-a[1], b[2]-a[2]
            chord = (dx*dx + dy*dy + dz*dz)**.5
            if chord < 1.e-6:
                continue
            best = -1.
            for k in range(ANY):
                u = AXES[k]
                dot = abs(dx*u[0] + dy*u[1] + dz*u[2])
                if dot > best:
                    best, direction[i] = dot, k
            straight[i] = round(255 * min(1., chord/travel))
        first = end
    return voxel, direction, straight


@njit(cache=True)
def mark(keys, near, block, last, counts, add):
    for key in keys:
        cell, direction = key//ANY, key%ANY
        for off in near:
            v = cell + off
            for k in range(ANY+1):
                if k < ANY and not COMPATIBLE[k, direction]:
                    continue
                if last[v, k] != block:
                    last[v, k] = block
                    if add:
                        counts[v, k] += 1


@njit(cache=True)
def track_means(rows, voxels, directions, straight, block, last, counts, result):
    first = 0
    while first < len(rows):
        aligned = any_axis = quality = 0
        n = int(rows[first]['span'])
        uid = rows[first]['uid']
        for i in range(first, first+n):
            v, k = voxels[i], directions[i]
            external = int(counts[v, ANY]) - int(last[v, ANY] == block)
            any_axis += external
            if k != ANY:
                aligned += int(counts[v, k]) - int(last[v, k] == block)
            quality += int(straight[i])
        result[uid, 0] = min(255, round(aligned/n))
        result[uid, 1] = min(255, round(any_axis/n))
        result[uid, 2] = round(quality/n)
        first += n


def build(data):
    lo, hi = np.asarray(data.meta['world_bounds'])
    spacing = GRID_MM
    if 'grid' in data.meta:
        spacing=max(min(data.meta['grid']['spacing_xyz_mm'])*2.375, np.max(hi-lo)/80.)
    origin = lo - 2*spacing
    shape = np.ceil((hi-lo)/spacing).astype('i4')+5
    # Within the same cell or one face-neighbour, never across a large gap.
    near = np.array([0, 1, -1, shape[2], -shape[2], shape[1]*shape[2],
                     -shape[1]*shape[2]], dtype='i4')
    counts = np.zeros((int(np.prod(shape)), ANY+1), ('u1' if data.meta['blocks']<=255 else 'i4'))
    last = np.zeros_like(counts)
    ordered = np.argsort(data.rows['uid'], kind='stable')
    result = np.zeros((int(data.rows[ordered[-1]]['uid'])+1, 3), 'u1')
    slices = np.r_[0, np.cumsum(data.meta['counts_per_block'])]
    for add in (True, False):
        last.fill(0)
        for idx, (lo, hi) in enumerate(zip(slices[:-1], slices[1:])):
            rows = data.rows[ordered[lo:hi]]
            block = idx+1
            if 'track_ends' in data.meta:
                before=data.meta['track_ends'][idx-1] if idx else 0
                assert before<rows[0]['uid']<=rows[-1]['uid']<=data.meta['track_ends'][idx]
            else:
                assert rows[0]['uid']//100000 == rows[-1]['uid']//100000 == block
            voxel, direction, straight = sample_motion(rows, origin, shape, spacing)
            voters = (rows['span']>=4) & (straight>=155) & (direction<ANY)
            keys = np.unique(voxel[voters]*ANY + direction[voters])
            mark(keys, near, block, last, counts, add)
            if not add:
                track_means(rows, voxel, direction, straight, block, last, counts, result)
        print('counted acquisition support' if add else 'scored individual tracks', flush=True)
    return result


def evidence(data):
    # A window opened with an earlier Dataset can still request this layer.
    # Its point memmap records the actual scene location, including after relocation.
    root = getattr(data, 'folder', None)
    if root is None:
        mapped = getattr(data.rows, 'filename', None)
        root = Path(mapped).resolve().parent if mapped is not None else Path(__file__).resolve().parent
    root = Path(root)
    cache = root/('motion_support_v1_'+data.meta['points']['sha256'][:12]+'.npz')
    if not cache.exists():
        table = build(data)
        with tempfile.NamedTemporaryFile(dir=root, suffix='.npz', delete=False) as temp:
            name = Path(temp.name)
        try:
            np.savez_compressed(name, evidence=table)
            name.replace(cache)
        finally:
            name.unlink(missing_ok=True)
        return table
    with np.load(cache) as archive:
        return archive['evidence']


if __name__ == '__main__':
    from renderer import Dataset
    d = Dataset()
    table = evidence(d)
    rows = d.rows[d.frames[221]:d.frames[222]]
    for mask in (rows['span']<=3, rows['span']>=12):
        print('aligned/any/straight quantiles', np.percentile(table[rows['uid'][mask]], [10,50,90], axis=0), flush=True)

