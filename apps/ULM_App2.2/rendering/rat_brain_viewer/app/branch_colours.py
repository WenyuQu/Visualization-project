"""Display-only branch palette. Never edit recorded hues or classify vessel types."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

KEEP = 2  # no override, retain the original track hue (including unknown)
BATCH = 49152


@dataclass(frozen=True)
class Palette:
    labels: np.ndarray
    method: str
    assigned: int

    def paint(self, rows):
        """An independent view for renderers that read the packed hue column."""
        result = rows.copy()
        for i in range(0, len(rows), 262144):
            part = result[i:i + 262144]
            labels = self.labels[part['uid']]
            np.copyto(part['hue'], labels, where=labels < KEEP)
        return result


@njit(cache=True, nogil=True)
def observations(rows, total):
    """One observed midpoint per track, using only its own predecessor chain."""
    bounds = np.full((3, total+1), -1, np.int32)
    for i in range(len(rows)):
        uid = rows[i]['uid']
        if uid > total:
            raise ValueError('Track ID outside the playback index')
        bounds[2, uid] = i
    for uid in range(total+1):
        j = bounds[2, uid]
        if j == -1:
            continue
        length = int(rows[j]['span'])
        for step in range(length):
            if step == length // 2:
                bounds[1, uid] = j
            if step == length-1:
                bounds[0, uid] = j
                break
            prev = rows[j]['prev']
            if prev < 0 or prev >= j or rows[prev]['uid'] != uid:
                bounds[1, uid] = -1
                break
            j = prev
    return bounds


def _graph(data):
    """Only use a native graph with matching input identities and calibration."""
    path = Path(data.folder)
    if path.parent.name != 'selections' or path.parent.parent.name != 'measured':
        return None
    directory = path.parents[2] / 'jerman'
    src = directory / 'native_graph.npz'
    if not src.is_file():
        return None
    from zipfile import BadZipFile
    try:
        items = json.loads((directory/'run.json').read_text('utf-8'))['input_files']
        inputs = data.meta['inputs']
        if not inputs or len(items) != len(inputs):
            return None
        for rec, original in zip(items, inputs):
            if not rec['sha256'] or rec['sha256'] != original['sha256']:
                return None
            cal = rec['calibration']
            if cal['kind'] != original['kind']:
                return None
            if original['kind'] == 'tracks':
                # Physical tracks can split when resampled onto the playback clock.
                # Match measured rows rather than the resulting number of pieces.
                if (cal['space_source'] != 'physical mm' or original['space_source'] != 'physical mm'
                        or rec['rows'] != original['source_samples'] or cal['frame_ms'] != original['frame_ms']):
                    return None
            else:
                if rec['tracks'] != original['tracks']:
                    return None
                for key in ('origin_mm', 'unit_um', 'frame_ms', 'coordinate_base', 'frame_base'):
                    if cal[key] != original[key]:
                        return None
        with np.load(src, allow_pickle=False) as g:
            xyz, tangents = g['xyz'], g['tangent']
            ids = g['branch'].astype(np.int64)
            n = len(g['uv'])
            if (not len(ids) or ids.shape != (len(xyz),) or xyz.shape != (len(ids), 3)
                    or tangents.shape != xyz.shape or ids.min() < 0 or ids.max() >= n):
                return None
            diam = g['diameter_um']
            r = np.where(np.isfinite(diam) & (diam > 0), diam, g['branch_diameter_um'][ids]) / 2000.
            r = np.where(np.isfinite(r) & (r > 0), r, g['source_radius_mm'][ids])
            if (r.shape != ids.shape or not np.isfinite(r).all() or not np.isfinite(tangents).all()
                    or not np.isfinite(xyz).all() or np.any(r <= 0)):
                return None
        return cKDTree(xyz), ids, tangents, r, n
    except (OSError, BadZipFile, EOFError, IndexError, KeyError, ValueError, TypeError):
        return None


def _batches(index):
    for start in range(0, len(index), BATCH):
        yield index[start:start+BATCH]


def _axis(rows, bounds, uid):
    delta = rows['p'][bounds[2, uid]].astype(float) - rows['p'][bounds[0, uid]]
    length = np.linalg.norm(delta, axis=1)
    return delta / np.maximum(length[:, None], 1.e-8), length


def _majorities(branch, file, hue, count):
    """Weight acquisitions equally. Require agreement in both interleaved halves."""
    labels = np.full(count, KEEP, np.uint8)
    if not len(branch):
        return labels
    # Store occupied pairs only. A large network can have many empty branch/file pairs.
    pair, inv = np.unique(file.astype('i8')*count+branch, return_inverse=True)
    size = np.bincount(inv)
    fraction = np.bincount(inv, weights=hue == 0) / size
    edge = pair % count
    half = edge*2 + (pair // count) % 2
    seen = np.bincount(half, minlength=count*2).reshape(-1, 2)
    gold = np.bincount(half, weights=fraction, minlength=count*2).reshape(-1, 2)
    stable = (seen.min(axis=1) >= 3) & (np.bincount(branch, minlength=count) >= 12)
    labels[stable & (gold > .5*seen+1.e-10).all(axis=1)] = 0
    labels[stable & (gold < .5*seen-1.e-10).all(axis=1)] = 1
    return labels


def _vote(rows, bounds, voters, graph, ends):
    tree, ids, tangent, radius, count = graph
    votes = []
    for uid in _batches(voters):
        mid = rows[bounds[1, uid]]
        dist, ix = tree.query(mid['p'], workers=4)
        axis, length = _axis(rows, bounds, uid)
        aligned = np.abs(np.einsum('ij,ij->i', axis, tangent[ix]))
        good = (dist < radius[ix]*1.15) & (aligned >= .66) & (length >= .035)
        votes.append(np.column_stack((ids[ix[good]], np.searchsorted(ends, uid[good]), mid['hue'][good])))
    return _majorities(*np.concatenate(votes).T, count)


@njit(cache=True, nogil=True)
def _attach(uid, distances, index, ids, tangent, radius, category, axis, use_axis, out):
    """Prefer the nearby, aligned branch. Keep the track hue at competing crossings."""
    for i in range(len(uid)):
        best, gold, blue = 1.e20, 1.e20, 1.e20
        chosen = KEEP
        offset = 1.e20
        for j in range(index.shape[1]):
            k = index[i, j]
            r = distances[i, j] / max(.035, radius[k])
            score = r
            if use_axis[i]:
                dot = sum3(tangent[k], axis[i])
                score += .48 * (1.-abs(dot))
            hue = category[ids[k]]
            if hue == 0:
                gold = min(gold, score)
            elif hue == 1:
                blue = min(blue, score)
            if score < best:
                best, chosen, offset = score, hue, r
        runner = blue if chosen == 0 else gold
        if offset <= 1.55 and chosen < KEEP and runner >= best+.19:
            out[uid[i]] = chosen


@njit(inline='always')
def sum3(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def _segments(rows, bounds, valid, graph, category, labels):
    tree, ids, tangent, radius, _ = graph
    reach = 1.55*max(.035, float(radius.max()))
    k = min(20, len(ids))
    for uid in _batches(valid):
        mid = rows[bounds[1, uid]]
        d, _ = tree.query(mid['p'], distance_upper_bound=reach+1.e-9, workers=4)
        ok = np.isfinite(d)
        if not ok.any():
            continue
        uid, mid = uid[ok], mid[ok]
        axis, length = _axis(rows, bounds, uid)
        d, ix = tree.query(mid['p'], k=k, workers=4)
        _attach(uid, d.reshape(-1, k), ix.reshape(-1, k), ids, tangent, radius, category,
                axis, (length > .04) & (mid['span'] >= 4), labels)


def _local(rows, bounds, valid, voters, labels, world):
    """Without a graph use strong local agreement only, never a 2D screen majority."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    lo, hi = np.array(world, float)
    step = max(float(np.max(hi-lo))/144, 1.e-6)
    shape = np.ceil((hi-lo)/step).astype(int)+5
    cells = np.zeros((2, *shape), 'f4')
    for uid in _batches(voters):
        mid = rows[bounds[1, uid]]
        xyz = np.rint((mid['p']-lo)/step).astype(int)+2
        np.add.at(cells, (mid['hue'], *xyz.T), 1.)
    for box in cells:
        gaussian_filter(box, 1., output=box, mode='constant', truncate=3.)
    for uid in _batches(valid):
        xyz = (rows['p'][bounds[1, uid]]-lo)/step+2
        a, b = (map_coordinates(box, xyz.T, order=1) for box in cells)
        # At sigma one voxel a single vote peaks near 0.064. Demand multiple independent tracks.
        supported = (a+b >= .55) & (np.maximum(a, b) >= .84*(a+b))
        labels[uid[supported]] = (b[supported] > a[supported]).astype('u1')


def build(data):
    rows, meta = data.rows, data.meta
    total = int(meta['tracks'])
    if not meta.get('track_ends') and len(rows):
        # Legacy caches used block*100000 + track, with gaps between files.
        total = max(total, int(rows['uid'].max()))
    bounds = observations(rows, total)
    valid = np.flatnonzero(bounds[0] >= 0)
    middle = bounds[1, valid]
    voters = valid[(rows['span'][middle] >= 6) & (rows['hue'][middle] < KEEP)]
    labels = np.full(total+1, KEEP, np.uint8)
    method = 'Original track hues'
    if len(voters):
        graph = _graph(data)
        ends = np.asarray(meta.get('track_ends', []), np.int64)
        if (graph is not None and len(ends) >= 6 and len(ends) == len(meta['inputs'])
                and np.array_equal(ends, np.cumsum([item['tracks'] for item in meta['inputs']]))
                and ends[-1] == total and bounds[2, 0] < 0):
            categories = _vote(rows, bounds, voters, graph, ends)
            if np.any(categories < KEEP):
                _segments(rows, bounds, valid, graph, categories, labels)
                method = 'Branch consensus'
        if method == 'Original track hues':
            _local(rows, bounds, valid, voters, labels, meta['world_bounds'])
            method = 'Local 3D consensus'
    labels.flags.writeable = False
    assigned = int(np.count_nonzero(labels < KEEP))
    return Palette(labels, method if assigned else 'Original track hues', assigned)
