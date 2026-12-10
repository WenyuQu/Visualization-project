"""Synthetic geometry checks independent of the demo and any recording."""
import numpy as np
from scipy.spatial.transform import Rotation
from ulmvis.measured.tour_targets import find_targets

def geometry(kind,seed=409):
    rng=np.random.default_rng(seed)
    samples=[]
    for k in range(9):
        if kind=="cloud":
            samples.append(rng.uniform(-1,1,(2400,3)))
            continue
        angles=[0,180] if kind=="line" else [0,115,232]
        if kind in ("cross","overpass"):angles=[0,90,180,270]
        arms=[]
        for i,a in enumerate(angles):
            axis=np.array([np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a)),0.])
            shift=[0.,0.,(.11 if i%2 else -.11) if kind=="overpass" else 0.]
            length=rng.uniform(0.,1.,(900,1))
            arms.append(length*axis+shift+rng.normal(0,.012,(900,3)))
        samples.append(np.vstack(arms))
    return samples

def test_shapes():
    out={}
    def run(name,points):
        results,meta=find_targets(points)
        out[name]=[v.kind for v in results]
        print(name,out[name],flush=True)
        return results
    y=geometry('Y')
    result=run('Y',y)
    assert result and result[0].kind=='branch' and np.linalg.norm(result[0].junction)<.07
    rot=Rotation.from_euler('xyz',[61.,-27.,103.],degrees=True).as_matrix()
    offset=np.array([41.,-87.,163.])
    for factor in (.013,27.):
        result=run(f'transformed_{factor}',[a@rot.T*factor+offset for a in y])
        assert result and result[0].kind=='branch'
        assert np.linalg.norm((result[0].junction-offset)/factor)<.07
    line=run('straight',geometry('line'))
    assert line and all(v.kind=='segment' for v in line)
    for kind in ('cross','overpass'):
        assert not any(v.kind=='branch' for v in run(kind,geometry(kind)))
    assert not run('cloud',geometry('cloud'))
    assert not run('empty',[np.empty((0,3))])
    assert not run('missing_end',y[:-1]+[np.empty((0,3))])
    assert not run('coincident',[np.zeros((128,3))])
    assert not run('invalid',[np.full((128,3),np.nan)])
