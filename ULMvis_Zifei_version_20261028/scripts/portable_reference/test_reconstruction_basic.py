from pathlib import Path
import sys,os,json,subprocess,shutil,time,importlib.util
workspace=Path(__file__).resolve().parent
package=Path(r'C:\Users\17059\Documents\Codex\ULMvis_Portable_Windows_x64')
root=workspace/'basic_test_fixture_v2'
sys.path[:0]=[str(package/'dependencies'),str(package/'src'),str(workspace)]
os.environ['PYTHONIOENCODING']='utf-8'
import numpy as np
from scipy.io import savemat
from full_space_core import Grid,track_voxels

def command(output=None,config=None):
    cmd=[str(package/'runtime/python.exe'),'-B',str(root/'rebuild_full_space.py'),'--root',str(root)]
    if output:cmd+=['--output',str(output),'--config',str(config)]
    return subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',timeout=90)

for folder in ('tracks','assets/vessel','outputs'):(root/folder).mkdir(parents=True,exist_ok=True)
for name in ('rebuild_full_space.py','full_space_core.py'):shutil.copy2(workspace/name,root/name)
report=json.loads((package/'assets/vessel/reconstruction_report.json').read_text(encoding='utf-8'))
cfg=report['effective_config']; cfg['segmentation'].update(low=.1,high=.3,seed_tracks=2,seed_files=2,min_component_voxels=2)
(root/'assets/vessel/reconstruction_report.json').write_text(json.dumps(report),encoding='utf-8')
rng=np.random.default_rng(7)
for f in range(4):
    cells=np.empty((1,30),dtype=object)
    for i in range(30):
        x=np.linspace(-.2,.2,30); y=np.full(30,rng.normal(0,.025)); z=8+.015*np.sin(x*12)+rng.normal(0,.015)
        cells[0,i]=np.column_stack((z,x,y,np.arange(30,dtype=float)))
    savemat(root/'tracks'/f'tracks_{f+1:03}.mat',{'tracks':cells})
result=command(); assert result.returncode==0,result.stdout+result.stderr
cache=root/'outputs/full_space_20um'
for name in ('vessel_surface.npz','overlay_segments.npz','reconstruction_report.json'):shutil.copy2(cache/'assets'/name,root/'assets/vessel'/name)
initial_count=json.loads((cache/'assets/reconstruction_report.json').read_text(encoding='utf-8'))['metrics']['mask_voxels']
# Ensure geometry controls change which voxels a sparse source edge contributes.
grid=Grid.from_bounds([[-.1,.2],[-.1,.1],[7.9,8.1]],.02)
raw=np.array([[8,0,0,0],[8,.12,0,5.]])
connected=track_voxels(raw,grid,max_gap_ms=10,max_edge_mm=.15)
assert len(connected)>len(track_voxels(raw,grid,max_gap_ms=1,max_edge_mm=.15))
assert len(connected)>len(track_voxels(raw,grid,max_gap_ms=10,max_edge_mm=.05))

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QEventLoop,QTimer
spec=importlib.util.spec_from_file_location('basic_view',workspace/'reconstruction_view.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
app=QApplication([]); panel=mod.ReconstructionView(root/'assets/vessel');panel.resize(1250,950);panel.show()
def events(ms=30):
    loop=QEventLoop();QTimer.singleShot(ms,loop.quit);loop.exec()
def wait_job():
    end=time.monotonic()+90
    while panel.process is not None and time.monotonic()<end:events(30)
    assert panel.process is None,'Worker timeout'
events(300)
original=panel.directory
panel.fields['low'][0].setValue(10);panel.fields['high'][0].setValue(1)
panel.start_rebuild(); assert panel.process is None and '弱阈值' in panel.status.text()
panel.fill_from_report();panel.fields['low'][0].setValue(.4);panel.fields['high'][0].setValue(.6)
panel.start_rebuild(); assert panel.process is not None and not panel.settings.isEnabled()
wait_job();assert '重建成功' in panel.status.text(),panel.status.text()
assert panel.directory!=original
assert panel.report['effective_config']['segmentation']['low']==.4
assert 'reuse_counts' in (panel.job/'worker.log').read_text(encoding='utf-8')
assert panel.report['metrics']['mask_voxels']!=initial_count
# A geometry change must invalidate the old grid cache and use the new values.
panel.fields['spacing_mm'][0].setValue(40)
panel.fields['max_gap_ms'][0].setValue(5)
panel.fields['max_edge_mm'][0].setValue(.1)
panel.start_rebuild();wait_job();assert '重建成功' in panel.status.text(),panel.status.text()
assert 'reuse_counts' not in (panel.job/'worker.log').read_text(encoding='utf-8')
assert panel.report['grid']['spacing_mm']==.04
assert panel.report['effective_config']['preparation']['max_time_gap_s']==.005
active=panel.directory;pointer=panel.pointer.read_bytes()
# Reject no-signal parameters without replacing successful result.
panel.fields['low'][0].setValue(900);panel.fields['high'][0].setValue(1000)
panel.start_rebuild();wait_job();assert '重建失败' in panel.status.text()
assert panel.directory==active and panel.pointer.read_bytes()==pointer
# Cancellation targets only the newly spawned reconstruction process.
panel.fill_from_report();panel.start_rebuild();panel.cancel_rebuild();wait_job()
assert '已取消' in panel.status.text() and panel.pointer.read_bytes()==pointer
panel.shutdown();panel.close();events()
panel=mod.ReconstructionView(root/'assets/vessel');panel.resize(1250,950);panel.show();events(300)
assert panel.directory==active and panel.fields['low'][0].value()==.4
assert panel.fields['spacing_mm'][0].value()==40
panel.grab().save(str(workspace/'basic_parameters_test.png'))
panel.shutdown();panel.close();events()
summary=dict(passed=True,real_MAT_to_mesh=True,parameter_validation=True,changed_threshold_used=True,
             cached_votes_reused=True,time_and_distance_parameters_effective=True,
             failed_job_preserves_model=True,cancel_preserves_model=True,restart_loads_active_result=True)
(workspace/'basic_test_results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary),flush=True)
