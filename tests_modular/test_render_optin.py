"""Real off-screen VTK ownership/layer/camera probe, isolated from CPU imports."""
import os
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.render
@pytest.mark.skipif(os.environ.get("ULM_RENDER_TEST")!="1",reason="requires actual VTK/OpenGL; opt in explicitly")
def test_native_layers_depth_and_camera_keep_science_owned(tmp_path):
    code=r'''
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from ulmvis.app.config import preset
from ulmvis.flow.paths import pack_paths
from ulmvis.flow.simulation import FlowSchedule
from ulmvis.data.display import Snapshot
from ulmvis.rendering.plotter import create_plotter
from ulmvis.rendering.scene import DepthScene
from ulmvis.rendering.camera import capture_camera_state,apply_camera_state
from ulmvis.common.io import frame_hash
from ulmvis.export.media import export_media
from PIL import Image
cfg=preset()
xyz=np.array([[0,0,9],[.3,0,9.2],[0,.2,9.5],[.3,.2,9.7]],float)
static={'xyz_mm':xyz,'speed_mm_s':np.array([10.,20.,30.,40.]),'source_vertex_indices':np.arange(4),'path_speeds':np.array([20.])}
support={'level_global':np.array([2,1,2,1],np.uint8),'path_support_mean':np.array([1.])}
assets=SimpleNamespace(config=cfg['rendering'],r3_config=cfg['spatial'],cache=SimpleNamespace(static=static),support=support)
bank=pack_paths([(np.array([[0.,0.,9.],[.3,0,9.2]]),np.array([0.,.02]),np.arange(2),1)])
schedule=FlowSchedule(bank,np.array([0]),np.array([.005]))
frame=schedule.frame(0)
snapshot=Snapshot(frame,schedule.tails(frame,fraction=.15,samples=3))
before=frame_hash(frame)
assets.actual_config=cfg
assets.cache.records=[{}]
assets.cache.config={'fps':30}
assets.cache.get_frame=lambda index:snapshot
expected={}
coverage={}
pl=create_plotter(Path(sys.argv[1]),size=(400,300))
try:
 scene=DepthScene(pl,assets);scene.display(snapshot)
 pl.show(interactive=False,auto_close=False);scene.draw()
 ids=[b.ids for b in scene.batches]
 geometry=[b.mesh.points.copy() for b in scene.batches]
 for mode in 'ABCD':
  scene.set_depth_mode(mode);scene.draw()
  expected[mode]=pl.screenshot(return_img=True).copy()
  coverage[mode]=scene.metadata()['display_coverage']
  for batch,positions in zip(scene.batches,geometry):
   np.testing.assert_array_equal(batch.mesh.points,positions)
   assert not np.shares_memory(batch.mesh.points,xyz)
   assert not np.shares_memory(batch.mesh.points,frame.positions_mm)
  assert frame_hash(frame)==before
 assert [b.ids for b in scene.batches]==ids
 camera=capture_camera_state(pl,gaussian_scale_mm=.015,point_size=.8)
 pl.camera.azimuth+=20;apply_camera_state(pl,camera)
 assert capture_camera_state(pl,gaussian_scale_mm=.015,point_size=.8)==camera
 rgb=pl.screenshot(return_img=True)
 assert rgb.shape==(300,400,3) and np.any(rgb>0)
finally:pl.close()
for mode in 'BCD':
 directory=Path(sys.argv[1])/('export_'+mode)
 settings={**cfg['export'],'kind':'png','resolution':[400,300],'overlay':False,'start_frame':0}
 export_media(assets,directory,root=Path(sys.argv[1]),settings=settings,view='global',mode=mode)
 with Image.open(directory/'image.png') as image:
  np.testing.assert_array_equal(np.asarray(image),expected[mode])
 import json
 report=json.loads((directory/'run_manifest.json').read_text())
 assert report['camera_and_layers']['display_coverage']==coverage[mode]
 assert frame_hash(frame)==before
'''
    result=subprocess.run([sys.executable,"-B","-c",code,str(tmp_path)],capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
