# 中文说明：验证证据约束补桥、孤岛保留和拒绝不合理连接。
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'reconstruction'))
from continuous_core import recover_main_network, endpoint_bridges, apply_bridges


class ContinuityTests(unittest.TestCase):
    def test_recovery_follows_weak_evidence_and_preserves_unreachable_data(self):
        mask = np.zeros((25,15,15),bool)
        mask[2:10,5:8,5:8] = True
        mask[12:17,5:8,5:8] = True
        mask[20:23,11:13,11:13] = True
        density = mask.astype(float)*3
        density[10:12,5:8,5:8] = 1.4
        before = mask.copy()
        recovered, detached, metrics = recover_main_network(mask,density,1.25)
        self.assertTrue(recovered[15,6,6])
        self.assertFalse(recovered[21,12,12])
        self.assertTrue(detached[21,12,12])
        self.assertEqual(metrics['recovered_original_voxels']+metrics['detached_original_voxels'],int(mask.sum()))
        np.testing.assert_array_equal(mask,before)

    def fixture(self):
        skeleton = np.zeros((25,15,15),bool)
        skeleton[2:10,7,7] = True
        skeleton[13:22,7,7] = True
        labels,_ = ndimage.label(skeleton,structure=np.ones((3,3,3)))
        return skeleton,labels

    def test_bridge_requires_facing_ends_and_corridor_evidence(self):
        skeleton,labels = self.fixture()
        density = np.zeros(skeleton.shape,dtype=float)
        self.assertEqual(endpoint_bridges(skeleton,labels,density,.02),[])
        density[2:22,7,7] = 2
        bridges = endpoint_bridges(skeleton,labels,density,.02)
        self.assertEqual(len(bridges),1)
        self.assertAlmostEqual(bridges[0]['gap_mm'],.08)
        combined,inferred = apply_bridges(skeleton,bridges)
        self.assertEqual(ndimage.label(combined,structure=np.ones((3,3,3)))[1],1)
        self.assertFalse(np.any(inferred & skeleton))

    def test_parallel_vessels_are_not_bridged_sideways(self):
        skeleton = np.zeros((25,15,15),bool)
        skeleton[2:22,5,7] = True
        skeleton[2:22,9,7] = True
        labels,_ = ndimage.label(skeleton,structure=np.ones((3,3,3)))
        self.assertEqual(endpoint_bridges(skeleton,labels,np.ones(skeleton.shape)*2,.02),[])

    def test_long_unsupported_gap_is_not_filled(self):
        mask = np.zeros((30,10,10),bool)
        mask[2:12,4:7,4:7] = True
        mask[20:25,4:7,4:7] = True
        recovered,detached,_ = recover_main_network(mask,mask.astype(float)*3,1.)
        self.assertFalse(recovered[22,5,5])
        self.assertTrue(detached[22,5,5])


if __name__ == '__main__':
    unittest.main()
