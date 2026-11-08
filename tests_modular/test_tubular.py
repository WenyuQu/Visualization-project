# 中文说明：验证管状中心线几何、共享分叉节点及分块 EDT 与完整 EDT 的一致性。
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy import ndimage

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'reconstruction'))
from tubular_core import centerline_paths,sampled_support_radius


class TubularTests(unittest.TestCase):
    def test_straight_vessel_preserves_geometry_and_constant_radius(self):
        coords=np.column_stack((np.arange(20),np.zeros(20),np.zeros(20)))
        paths,stats=centerline_paths(coords,np.full(20,.04),spacing=.02)
        self.assertEqual(len(paths),1)
        np.testing.assert_allclose(paths[0][0][:,1:],0,atol=1e-10)
        np.testing.assert_allclose(paths[0][1],.04)
        self.assertAlmostEqual(np.linalg.norm(paths[0][0][-1]-paths[0][0][0])*.02,.38)

    def test_y_junction_has_a_shared_continuous_node(self):
        coords=np.unique(np.array([[x,0,0] for x in range(9)]+
                                  [[x,x-8,0] for x in range(9,18)]+
                                  [[x,8-x,0] for x in range(9,18)]),axis=0)
        paths,_=centerline_paths(coords,np.full(len(coords),.04),spacing=.02)
        self.assertEqual(len(paths),3)
        endpoints=np.array([p[0][i] for p in paths for i in (0,-1)])
        _,counts=np.unique(endpoints,axis=0,return_counts=True)
        self.assertEqual(int(counts.max()),3)

    def test_slab_radius_matches_full_edt_inside_halo(self):
        mask=np.zeros((30,15,15),bool);mask[2:28,5:10,5:10]=True
        coords=np.array([[x,7,7] for x in range(4,26)])
        sampled=sampled_support_radius(mask,coords,.02,chunk=6,halo=5)
        expected=ndimage.distance_transform_edt(mask)[tuple(coords.T)]*.02
        np.testing.assert_allclose(sampled,expected)


if __name__=='__main__': unittest.main()
