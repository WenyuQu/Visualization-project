"""The layered shaders must match the CPU looks and keep only the measured exposure."""
import unittest
from unittest.mock import patch

import numpy as np

from motion import HeadFrame
from renderer import Camera, Renderer
from test_bead_gpu import TestScene, observations


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.cam=Camera(np.zeros(3),np.eye(3),.72,1.)
        self.evidence=np.array([[0,0,0],[36,39,229],[15,18,210],[0,1,0]],np.uint8)
        self.speed=np.array([np.nan,12.37,35.26,np.nan],np.float32)

    def renderers(self,data):
        cpu=Renderer(data,layer_backend='cpu')
        gpu=Renderer(data,layer_backend='warp')
        for engine in (cpu,gpu):
            engine.support=self.evidence
            engine.track_speeds.for_source=lambda source:self.speed
        self.addCleanup(lambda:gpu.layer_device.close() if gpu.layer_device else None)
        return cpu,gpu

    def compare(self,pair,frame,look,colour='direction',heads=None):
        reference,n=pair[0].draw(self.cam,frame,181,137,look,colour=colour,heads=heads)
        actual,m=pair[1].draw(self.cam,frame,181,137,look,colour=colour,heads=heads)
        self.assertEqual(m,n)
        self.assertEqual(pair[1].device_kind,'warp')
        error=np.abs(actual.astype(np.int16)-reference)
        self.assertLessEqual(int(error.max()),2)
        self.assertLess(float(error.mean()),.005)
        return actual

    def test_finite_history_and_switching(self):
        first=observations([(0,0,0),(.015,0,.005),(-.02,0,.09)])
        data=TestScene([first]+[first[:0]]*40)
        pair=self.renderers(data)
        for look,limit in [('clean',36),('clear',20),('clean',36)]:
            with self.subTest(style=look):
                last=self.compare(pair,limit,look)
                expired=self.compare(pair,limit+1,look)
                np.testing.assert_array_equal(expired,self.compare(pair,limit+2,look))
                self.assertGreater(np.max(np.abs(last.astype(int)-expired)),0)
                self.compare(pair,1,look)

    def test_fractional_heads_rewind_speed_slice_and_source_switch(self):
        offset=np.array([15873.,-6221.,7852.])
        self.cam.center=offset.copy()
        frames=[observations([(-.08+i*.006,0,.02),(0,.025,-.01),(.015,0,.085)]) for i in range(8)]
        for i,rows in enumerate(frames):
            rows['p']+=offset
            if i:rows['prev']=np.arange(3)+(i-1)*3
        data=TestScene(frames)
        pair=self.renderers(data)
        interpolated=frames[4].copy()
        interpolated['p'][:,1]+=.032
        interpolated['prev']=np.arange(3)+12
        heads=HeadFrame(interpolated,np.array([[0,3]],np.int32))
        for look in ('clear','clean'):
            for engine in pair:engine.use_source(data)
            with self.subTest(style=look):
                measured=self.compare(pair,5,look)
                subframe=self.compare(pair,5,look,heads=heads)
                self.assertFalse(np.array_equal(measured,subframe))
                np.testing.assert_array_equal(measured,self.compare(pair,5,look))
                self.cam.orbit(.18,-.12)
                self.cam.slab=.04
                self.compare(pair,6,look,'speed')
                self.compare(pair,1,look,'speed')
                # Same frame numbers, different coordinates and immutable world buffers.
                alternate=TestScene([frames[0][:1]]*8)
                for engine in pair:engine.use_source(alternate)
                self.compare(pair,5,look)

    def test_driver_failure_falls_back_to_both_original_looks(self):
        data=TestScene([observations([(0,0,0)])]*4)
        cpu,auto=Renderer(data,layer_backend='cpu'),Renderer(data)
        cpu.support=auto.support=self.evidence
        with patch('layer_gpu.LayerRenderer',side_effect=OSError('device unavailable')) as ctor:
            for look in ('clear','clean','clear'):
                expected,n=cpu.draw(self.cam,3,181,137,look)
                actual,m=auto.draw(self.cam,3,181,137,look)
                self.assertEqual(n,m)
                np.testing.assert_array_equal(actual,expected)
                self.assertEqual(auto.device_label,'CPU')
            ctor.assert_called_once()
            self.assertIn('device unavailable',auto.layer_error)
