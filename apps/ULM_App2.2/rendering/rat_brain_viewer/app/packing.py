"""Shared packing of measured centroids, track colours and frame/tile indices."""
import numpy as np
from numba import njit


POINT = np.dtype([('p','<f4',3), ('uid','<u4'), ('prev','<i4'),
                  ('span','<u2'), ('hue','u1'), ('support','u1')])
TILE = 1.0


@njit
def store_block(out, cursors, xyz, offset, frames, hue, support, block_number, uid_start=-1):
    for cell in range(len(offset)-1):
        previous = -1
        n = offset[cell+1]-offset[cell]
        for i in range(offset[cell],offset[cell+1]):
            f = frames[i]-1
            j = cursors[f]
            cursors[f] += 1
            for axis in range(3):
                out[j]['p'][axis] = xyz[i,axis]
            out[j]['uid'] = (block_number*100000 if uid_start<0 else uid_start)+cell+1
            out[j]['prev'] = previous
            out[j]['span'] = n
            out[j]['hue'] = hue[cell]
            out[j]['support'] = support[i]
            previous = j


def classify(displacement, arc):
    known=(np.abs(displacement)>=.025) & (np.abs(displacement)>=.25*arc)
    return np.where(known,np.where(displacement>0,0,1),2).astype('u1')


def track_hues(xyz, starts, lengths, view):
    unit = np.asarray(view['direction'])
    cell = np.repeat(np.arange(len(lengths)), lengths)
    step = np.zeros_like(xyz)
    step[1:] = np.diff(xyz,axis=0)
    step[starts[:-1]] = 0
    distance = np.linalg.norm(step.astype(float),axis=1)
    axial = step.astype(float) @ unit
    hue = classify(np.add.reduceat(axial,starts[:-1]),np.add.reduceat(distance,starts[:-1]))
    limits = [view['width']/2,view['width']*9/32,view['half_depth']]
    local = (xyz-view['mid']) @ np.asarray(view['axes']).T
    inside = np.all(np.abs(local)<=limits,axis=1)
    # Preserve the accepted close-up's one hue per track, including its unresolved IDs.
    # Every other track uses its full measured extent under the same axis and thresholds.
    seen = np.logical_or.reduceat(inside,starts[:-1])
    linked = np.zeros(len(xyz),bool)
    linked[1:] = inside[1:] & inside[:-1]
    linked[starts[:-1]] = False
    local_hue = classify(np.bincount(cell[linked],weights=axial[linked],minlength=len(lengths)),
                         np.bincount(cell[linked],weights=distance[linked],minlength=len(lengths)))
    hue[seen] = local_hue[seen]
    return hue, np.bincount(hue[cell[inside]],minlength=3), int(seen.sum())


def tile_points(out, offsets, staged, tile=TILE):
    bounds=np.array([out['p'].min(0),out['p'].max(0)])
    origin=np.floor(bounds[0]/tile)*tile
    dims=np.floor((bounds[1]-origin)/tile).astype(int)+1
    tiles=int(np.prod(dims))
    edges=np.empty((len(offsets)-1,tiles+1),dtype='<i4')
    inverse=np.empty(len(out),dtype='<i4')
    dest=np.lib.format.open_memmap(staged,mode='w+',dtype=out.dtype,shape=(len(out),))
    links=0
    for f in range(len(offsets)-1):
        lo,hi=offsets[f:f+2]
        source=out[lo:hi]
        ijk=np.floor((source['p']-origin)/tile).astype(int)
        key=np.ravel_multi_index(ijk.T,tuple(dims))
        order=np.argsort(key,kind='stable')
        edges[f]=lo+np.r_[0,np.cumsum(np.bincount(key,minlength=tiles))]
        inverse[lo+order]=np.arange(lo,hi,dtype='i4')
        sorted_rows=source[order]
        linked=sorted_rows['prev']>=0
        p=sorted_rows['prev'][linked]
        if len(p):
            assert f>0 and np.all((p>=offsets[f-1])&(p<lo))
            sorted_rows['prev'][linked]=inverse[p]
            np.testing.assert_array_equal(dest['uid'][inverse[p]],sorted_rows['uid'][linked])
            np.testing.assert_array_equal(dest['hue'][inverse[p]],sorted_rows['hue'][linked])
        links+=int(linked.sum())
        dest[lo:hi]=sorted_rows
    return dest, edges, bounds, origin, dims, links
