"""Check subframe coordinates against the measured endpoints in a packed scene."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from motion import between_frames
from packing import POINT
from renderer import Dataset


def check_boundaries():
    # Two tracks cross in space. One starts in frame 2, a fourth ends in frame 1.
    # Invalid cross-file and skipped-frame links must not create motion either.
    rows = np.zeros(10, POINT)
    rows['uid'] = [100001,100002,100003,100004, 100002,100001,200003,100005, 100004,100005]
    rows['prev'] = [-1,-1,-1,-1, 1,0,2,-1, 3,7]
    rows['p'][:,0] = [.1,1.9,.3,.8, .1,1.9,1.8,1.4, 1.8,1.6]
    data = SimpleNamespace(rows=rows, frames=np.array([0,4,8,10]), tile=1.,
                           meta={'origin':[0.,0.,0.], 'tile_shape':[2,1,1]})
    original = rows.copy()
    for phase in (.25,.5,.75):
        sample = between_frames(data,1,phase)
        ordered = np.sort(sample.rows,order='uid')
        np.testing.assert_allclose(ordered['p'][:,0],[.1+1.8*phase,1.9-1.8*phase,.3,.8],atol=2.e-7)
        assert int(ordered['prev'][2]) == -1
        split = sample.tiles[0,1]
        assert np.all(sample.rows[:split]['p'][:,0]<1) and np.all(sample.rows[split:]['p'][:,0]>=1)
    second = between_frames(data,2,.5).rows
    assert 100004 not in second['uid']
    continuing = second[second['uid']==100005]
    np.testing.assert_allclose(continuing['p'][0,0],1.5,atol=2.e-7)
    np.testing.assert_array_equal(rows,original)
    assert between_frames(data,1,0.) is None and between_frames(data,3,.5) is None


def verify_scene(folder):
    data = Dataset(folder)
    max_error = 0.
    links = 0
    for frame in range(1,len(data.frames)-1):
        a,b,c = data.frames[frame-1:frame+2]
        start,end = data.rows[a:b],data.rows[b:c]
        linked = end['prev']>=0
        indices = end['prev'][linked] - a
        assert np.all((indices>=0)&(indices<len(start))) and len(np.unique(indices))==len(indices)
        np.testing.assert_array_equal(start['uid'][indices],end['uid'][linked])
        expected = start['p'].astype('f8')
        expected[indices]=(expected[indices]+end['p'][linked].astype('f8'))*.5
        actual = between_frames(data,frame,.5)
        order_a,order_b = np.argsort(start['uid']),np.argsort(actual.rows['uid'])
        for attr in ('uid','hue','span','support'):
            np.testing.assert_array_equal(start[attr][order_a],actual.rows[attr][order_b])
        max_error=max(max_error,float(np.max(np.abs(actual.rows['p'][order_b]-expected[order_a]),initial=0.)))
        assert actual.tiles[0,0]==0 and actual.tiles[0,-1]==len(start)
        links+=int(linked.sum())
    precision=max(1.e-6, float(np.spacing(np.float32(np.max(np.abs(data.meta['world_bounds']))))))
    assert links==data.meta['edges'] and max_error<=precision
    return dict(acquisitions=data.meta['blocks'],observations=len(data.rows),links=links,
                singleton_tracks=int(np.count_nonzero(data.rows['span']==1)),max_midpoint_error_mm=max_error)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scene',type=Path)
    options=parser.parse_args()
    check_boundaries()
    print(json.dumps(verify_scene(options.scene),indent=2))
