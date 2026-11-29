"""Regression checks for the matte close-up compositor and its finite measurement history."""
import unittest
from unittest.mock import patch

import numpy as np

from bead_gpu import GpuBeadRenderer
from beads import BeadRenderer
from packing import POINT
from renderer import Camera, Renderer


class TestScene:
    def __init__(self,frames):
        self.frames=np.r_[0,np.cumsum([len(f) for f in frames])]
        self.rows=np.concatenate(frames)
        self.tiles=np.column_stack((self.frames[:-1],self.frames[1:])).astype('i4')
        self.single_acquisition=True
        self.meta={'blocks':1}

    def frustum(self,cam,w,h):
        return (np.array([cam.height*w/h/2,cam.height/2,cam.slab or 1.0]),
                np.array([[0,1]],np.int32))


def observations(coords):
    rows=np.zeros(len(coords),POINT)
    for i,(x,y,z) in enumerate(coords):
        rows[i]['p']=[x,y,z]
        rows[i]['uid']=i+1
        rows[i]['hue']=i%3
        rows[i]['span']=22
        rows[i]['support']=200
        rows[i]['prev']=-1
    return rows


class CloseupTests(unittest.TestCase):
    def setUp(self):
        self.cam=Camera(np.zeros(3),np.eye(3),.65,1.)
        self.support=np.array([[0,0,0],[19,23,230],[24,28,205],[15,19,200]],np.uint8)

    def matched(self,cpu,gpu,cam,f):
        a,n=cpu.draw(cam,f,239,171)
        b,m=gpu.draw(cam,f,239,171)
        self.assertEqual(n,m)
        err=np.abs(a.astype(np.int16)-b)
        self.assertLessEqual(int(err.max()),2)
        self.assertLess(float(err.mean()),.004)
        return b

    def test_all_27_trail_frames_then_expiry(self):
        first=observations([(0,0,0)])
        data=TestScene([first]+[first[:0]]*36)
        cpu=BeadRenderer(data,self.support)
        gpu=GpuBeadRenderer(data,self.support,'warp')
        try:
            images={f:self.matched(cpu,gpu,self.cam,f) for f in (1,2,28,29,30,10)}
            self.assertGreater(np.max(np.abs(images[28].astype(int)-images[29])),1)
            np.testing.assert_array_equal(images[29],images[30])
        finally:gpu.device.close()

    def test_overlapping_heads_colours_zoom_and_rewind(self):
        data=TestScene([observations([(-.013+i*.002,0,.015),(0,0,-.015),(.04,0,-.007)]) for i in range(35)])
        cpu=BeadRenderer(data,self.support)
        gpu=GpuBeadRenderer(data,self.support,'warp')
        try:
            for f in (1,29,31,13):
                self.matched(cpu,gpu,self.cam,f)
            velocity=np.array([np.nan,32.,8.,np.nan],'f4')
            cpu.speeds=gpu.speeds=velocity
            self.cam.orbit(.21,.14)
            self.cam.height=.14;self.cam.slab=.032
            self.matched(cpu,gpu,self.cam,13)
            self.matched(cpu,gpu,self.cam,33)
        finally:gpu.device.close()

    def test_missing_device_uses_the_same_cpu_look(self):
        data=TestScene([observations([(0,0,0)])]*3)
        engine=Renderer(data);engine.support=self.support
        cpu=BeadRenderer(data,self.support)
        expected,n=cpu.draw(self.cam,3,181,137)
        with patch('bead_gpu.GpuBeadRenderer',side_effect=OSError('Device unavailable')) as device:
            for _ in range(2):
                actual,m=engine.draw(self.cam,3,181,137,'beads')
                np.testing.assert_array_equal(actual,expected)
                self.assertEqual(m,n)
                self.assertEqual(engine.device_kind,'cpu')
            device.assert_called_once()
        self.assertIn('Device unavailable',engine.bead_error)


if __name__=='__main__':unittest.main()
