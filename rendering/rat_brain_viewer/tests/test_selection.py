"""Regression check for calibrated selection, uniform/irregular time and the acquisition boundary."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import h5py
import numpy as np
from scipy.io import savemat

from selection import prepare_selection
from acquisition import AcquisitionSequence
from renderer import Dataset
from motion import between_frames
from speed_colour import TrackSpeeds


def example_files(root):
    small=root/'linked.mat';long=root/'new_centroids.mat'
    cells=np.empty((1,1),object)
    cells[0,0]=dict(centroid_x=[1,2,3,5],centroid_y=[1,1,1,1],centroid_z=[2,2,2,2],frame=[1,2,3,5])
    savemat(small,dict(SL_linked=cells,metadata=dict(spacing_um=[10,20,30],frame_ms=2.,n_frames=6,origin_mm=[120.,-41.,7.])))
    with h5py.File(long,'w') as h:
        ref=h.create_dataset('SL_linked',(2,1),dtype=h5py.ref_dtype)
        for n in range(2):
            group=h.create_group(f'track{n}')
            f=np.arange(1,451)
            for key,values in dict(centroid_x=30.+f*.1,centroid_y=30.+n+f*.01,
                                   centroid_z=22.+f*.08,frame=f).items():group[key]=values[:,None]
            ref[n,0]=group.ref
        h['unit_um']=np.array([20.,25.,40.]);h['frame_rate_hz']=200.;h['n_frames']=455
        h['origin_mm']=np.array([120.,-41.,7.])
    return small,long


class SelectedTracks(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.base=Path(self.tmp.name);self.spec={'files':[]}

    def tearDown(self):
        self.tmp.cleanup()

    def make(self,files,**args):
        return Dataset(prepare_selection(files,self.base/'cache',self.spec,report=lambda _:None,**args))

    def test_calibration_selection_and_frames(self):
        a,b=example_files(self.base)
        d=self.make([a,b]); seq=AcquisitionSequence(d);one=seq.source(1);two=seq.source(2)
        self.assertEqual((seq.per_file,seq.total),(455,461))
        self.assertEqual(seq.locate(7,True),(2,1))
        self.assertAlmostEqual(seq.clock(8,0,True),.017)
        self.assertEqual(seq.from_seconds(.012,True),7.)
        self.assertEqual(len(two.frames),456)
        np.testing.assert_allclose(one.rows['p'],[[120.,-41.,7.03],[120.01,-41.,7.03],[120.02,-41.,7.03],[120.04,-41.,7.03]],atol=.00001)
        np.testing.assert_array_equal(one.rows['prev'],[-1,0,1,-1])
        self.assertIsNone(between_frames(one,6,.5))
        self.assertEqual(len(between_frames(two,405,.5).rows),2)
        self.assertAlmostEqual(float(TrackSpeeds().for_source(one)[one.rows[0]['uid']]),5.,places=2)
        single=self.make([b])
        self.assertNotEqual(d.meta['selection_key'],single.meta['selection_key'])
        self.assertEqual(single.meta['blocks'],1)
        self.assertFalse(np.array_equal(d.meta['world_bounds'],single.meta['world_bounds']))
        self.assertFalse(np.array_equal(d.meta['grid']['voxel_edge_origin_mm'],single.meta['grid']['voxel_edge_origin_mm']))
        p=np.array(single.meta['reference']['mid'])
        self.assertTrue(np.all((single.meta['world_bounds'][0]<=p)&(p<=single.meta['world_bounds'][1])))
        self.assertEqual(d.meta['heads'],904)

    def test_missing_calibration_and_overrides(self):
        p=self.base/'uncalibrated.mat';cells=np.empty((1,1),object)
        cells[0,0]=dict(centroid_x=[1,3],centroid_y=[1,1],centroid_z=[1,1],frame=[1,2])
        savemat(p,dict(SL_linked=cells))
        with self.assertRaisesRegex(ValueError,'Missing calibration'):self.make([p])
        d=self.make([p],space=[20],interval=5.)
        np.testing.assert_allclose(d.rows['p'][:,0],[0.,.04],atol=1e-6)
        a,b=example_files(self.base)
        mixed=self.make([a,p],space=[20],interval=5.)
        self.assertEqual(mixed.meta['rates'],[500.,200.])
        forced=self.make([a],space=[50],interval=10.,override=True)
        self.assertEqual(forced.meta['rates'],[100.])
        self.assertEqual(forced.meta['inputs'][0]['unit_um'],[50.]*3)

    def test_timestamped_trajectories(self):
        p=self.base/'irregular.mat'
        samples=np.array([[8.,3.,-2.,5.],[8.,3.001,-2.,5.5],[8.,3.004,-2.,7.],[8.,3.010,-2.,15.]])
        with h5py.File(p,'w') as h:
            root=h.create_dataset('tracks',(1,1),dtype=h5py.ref_dtype)
            root[0,0]=h.create_dataset('trajectory',data=samples.T).ref
            h['frame_ms']=1.
        d=self.make([p])
        self.assertEqual(d.meta['inputs'][0]['clock'],'resampled')
        np.testing.assert_array_equal(np.diff(d.frames),[1,1,1,0,0,0,0,0,0,0,1])
        np.testing.assert_allclose(d.rows['p'][:,0],[3.,3.002,3.004,3.01],atol=1e-6)
        self.assertEqual(d.rows[-1]['prev'],-1)
        xyz=np.array(d.meta['world_bounds'])
        np.testing.assert_allclose(xyz,[[3.,-2.,8.],[3.01,-2.,8.]],atol=1e-6)
        np.testing.assert_allclose(TrackSpeeds().for_source(d)[d.rows[0]['uid']],2.,atol=.001)

    def test_alternate_physical_tracks_and_file_order(self):
        a=self.base/'A.mat';b=self.base/'B.mat'
        for path,shift in [(a,0),(b,70.)]:
            savemat(path,dict(tracks=np.array([[2,shift,1,0],[3,shift+.5,2,2],[4,shift+1.,3,4]]),
                              frame_ms=2.))
        first=self.make([a]);second=self.make([b])
        np.testing.assert_allclose(np.array(second.meta['reference']['mid'])-first.meta['reference']['mid'],[70,0,0],atol=1.e-5)
        np.testing.assert_allclose(first.meta['reference']['axes'],second.meta['reference']['axes'],atol=1.e-6)
        ab=self.make([a,b]);ba=self.make([b,a])
        self.assertNotEqual(ab.meta['selection_key'],ba.meta['selection_key'])
        np.testing.assert_allclose(AcquisitionSequence(ba).source(1).rows['p'][0],[70,1,2])


if __name__=='__main__': unittest.main()
