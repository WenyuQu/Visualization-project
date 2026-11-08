# 中文说明：验证轨迹连续性、唯一体素投票、边界检查和种子分割。
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'reconstruction'))
import numpy as np
from full_space_core import Grid,track_voxels,clean_mask

class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.grid=Grid.from_bounds([[-.1,.2],[-.1,.1],[7.9,8.1]],.02)
        self.raw=np.array([[8,0,0,0],[8,.12,0,5.]])
    def test_gap_and_distance(self):
        full=track_voxels(self.raw,self.grid)
        self.assertGreater(len(full),len(track_voxels(self.raw,self.grid,max_gap_ms=1)))
        self.assertGreater(len(full),len(track_voxels(self.raw,self.grid,max_edge_mm=.05)))
    def test_unique_track_votes(self):
        raw=np.tile([8,0,0,0.],(10,1));raw[:,3]=np.arange(10)
        self.assertEqual(len(track_voxels(raw,self.grid)),1)
    def test_out_of_bounds_rejected(self):
        with self.assertRaises(ValueError):track_voxels(np.array([[100,0,0,0]]),self.grid)
    def test_seed_and_size_filter(self):
        density=np.zeros((9,9,9));density[1:3,1:3,1:3]=3;density[7,7,7]=3
        counts=np.zeros_like(density);counts[1,1,1]=22
        support=np.zeros_like(density);support[1,1,1]=4
        mask,metrics=clean_mask(density,counts,support,low=1,high=2,seed_tracks=22,seed_files=4,min_voxels=2)
        self.assertEqual(int(mask.sum()),8);self.assertEqual(metrics['components_after'],1)

if __name__=='__main__':unittest.main()
