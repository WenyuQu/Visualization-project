"""Display positions between consecutive observations of the same measured track."""
from typing import NamedTuple

import numpy as np
from numba import njit


class HeadFrame(NamedTuple):
    rows: np.ndarray
    tiles: np.ndarray


@njit(cache=True, nogil=True)
def sample_heads(rows, start, end, next_end, origin, shape, tile_size, phase):
    # Keep the starting frame's identities, including unlinked final observations.
    heads = rows[start:end].copy()
    for j in range(end, next_end):
        previous = rows[j]['prev']
        if not start <= previous < end or rows[j]['uid'] != rows[previous]['uid']:
            continue
        head = heads[previous - start]
        for axis in range(3):
            a = rows[previous]['p'][axis]
            b = rows[j]['p'][axis]
            head['p'][axis] = a + phase * (b - a)
        # The shutter for this subframe starts at the last measured position.
        head['prev'] = previous

    # A moving head can cross a tile boundary. Reindex its displayed location
    # so zoomed cameras, depth slices and mouse picking see the same point.
    ntiles = shape[0] * shape[1] * shape[2]
    offsets = np.zeros(ntiles + 1, np.int32)
    keys = np.empty(len(heads), np.int32)
    for j in range(len(heads)):
        tile = 0
        for axis in range(3):
            cell = int(np.floor((heads[j]['p'][axis] - origin[axis]) / tile_size))
            cell = max(0, min(cell, shape[axis] - 1))
            tile = tile * shape[axis] + cell
        keys[j] = tile
        offsets[tile + 1] += 1
    for k in range(ntiles):
        offsets[k + 1] += offsets[k]
    cursor = offsets[:-1].copy()
    packed = np.empty_like(heads)
    for j in range(len(heads)):
        k = keys[j]
        packed[cursor[k]] = heads[j]
        cursor[k] += 1
    return packed, offsets.reshape((1, ntiles + 1))


def between_frames(data, frame, phase):
    if not 0.0 <= phase < 1.0:
        raise ValueError('A subframe must lie within one source interval.')
    if phase == 0.0 or frame == len(data.frames) - 1:
        return None
    start, end, next_end = data.frames[frame - 1:frame + 2]
    return HeadFrame(*sample_heads(data.rows, start, end, next_end,
                                   np.asarray(data.meta['origin']), np.asarray(data.meta['tile_shape']),
                                   data.tile, phase))
