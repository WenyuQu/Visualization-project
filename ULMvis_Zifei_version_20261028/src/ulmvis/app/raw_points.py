"""Exact finite MAT positions: no interpolation, deduplication, density or segmentation."""
from pathlib import Path
import sys,json,hashlib,uuid,os

def extract(root,source,out):
    sys.path[:0]=[str(root/'dependencies'),str(root/'src')]
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
    import numpy as np
    from ulmvis.data.discovery import DataSource
    from ulmvis.data.mat_reader import load_tracks
    files=sorted(source.glob('*.mat'))
    if not files: raise ValueError('所选目录没有 MAT 文件')
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    def digest(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(8*1024**2),b''): h.update(b)
        return h.hexdigest()
    for i,p in enumerate(files):
        before=digest(p)
        src=DataSource(p,p.name,p.name,p.stat().st_size,p.stat().st_size)
        loaded=load_tracks(p,src,variable='tracks',max_tracks=2**63-1,max_points=2**63-1,strategy='first',seed=0)
        count=sum(int(np.isfinite(t.values[:,:3]).all(axis=1).sum()) for t in loaded.tracks)
        rejected=list(loaded.rejected_cells);rows=loaded.points_retained
        name=f'points_{i:04}.npy'
        points=np.lib.format.open_memmap(out/name,mode='w+',dtype=np.float64,shape=(count,3))
        offset=0
        for track in loaded.tracks:
            xyz=track.values[:,[1,2,0]]
            xyz=xyz[np.isfinite(xyz).all(axis=1)]
            points[offset:offset+len(xyz)]=xyz; offset+=len(xyz)
        points.flush();del points,loaded
        if digest(p)!=before: raise ValueError('读取期间源文件发生变化：'+p.name)
        records.append(dict(source=p.name,sha256=before,file=name,points=count,nonfinite_xyz_rows=rows-count,rejected_cells=rejected))
        print(json.dumps(dict(event='file',completed=i+1,total=len(files),points=count)),flush=True)
    manifest=dict(schema=1,source_directory=str(source),coordinate_order='XYZ',units='mm',dtype='float64',
                  processing='finite XYZ only; no interpolation/smoothing/segmentation/sampling/deduplication',
                  records=records,total_points=sum(r['points'] for r in records))
    if not manifest['total_points']: raise ValueError('文件中没有有限原始坐标')
    temp=out/'manifest.tmp';temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(out/'manifest.json')
    print(json.dumps(dict(event='complete',points=manifest['total_points'])),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    extract(a.root.resolve(),a.source.resolve(),a.output.resolve())
else:
    import numpy as np
    from PySide6.QtCore import QProcess,QProcessEnvironment,QTimer
    from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QPushButton,QLabel,QCheckBox,QSpinBox,QFileDialog
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkPolyData
    from vtkmodules.vtkRenderingCore import vtkActor,vtkPointGaussianMapper
    from vtkmodules.util.numpy_support import numpy_to_vtk

    class RawPointsPanel(QWidget):
        def __init__(self,view):
            super().__init__(view);self.view=view;self.root=view.root;self.process=None;self.loading=False;self.cancelled=False
            self.items=[];self.pending=[];self.new_items=[];self.source=None;self.buffer='';self.tail='';self.saved={}
            layout=QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
            self.only=QCheckBox('仅原始采样点（全部，不连线）');self.only.setEnabled(False);self.only.toggled.connect(self.mode);layout.addWidget(self.only)
            row=QHBoxLayout();self.choose=QPushButton('选择 MAT 文件夹');self.choose.clicked.connect(self.select_source)
            self.start=QPushButton('加载全部原始点');self.start.clicked.connect(self.start_load);row.addWidget(self.choose);row.addWidget(self.start);layout.addLayout(row)
            row=QHBoxLayout();self.cancel=QPushButton('取消加载');self.cancel.setEnabled(False);self.cancel.clicked.connect(self.stop)
            self.size=QSpinBox();self.size.setRange(1,8);self.size.setValue(2);self.size.setSuffix(' px');self.size.valueChanged.connect(self.point_size)
            row.addWidget(QLabel('点的屏幕大小'));row.addWidget(self.size);row.addWidget(self.cancel);layout.addLayout(row)
            self.info=QLabel('只显示 MAT 中有限的 XYZ 坐标。点大小是屏幕像素，不是微泡直径。\n全部点可能占用大量内存和显存；不会自动抽样。');self.info.setWordWrap(True);layout.addWidget(self.info)
            if list(view.input_directory.glob('*.mat')):self.source=view.input_directory

        def select_source(self):
            path=QFileDialog.getExistingDirectory(self,'选择含原始 tracks MAT 的文件夹',str(self.source or self.root/'tracks'))
            if path:self.source=Path(path);self.info.setText('已选择：'+path+'\n点击加载后读取全部有效坐标。')

        def busy(self,value):
            self.start.setEnabled(not value);self.choose.setEnabled(not value);self.cancel.setEnabled(value)
            self.view.rebuild.setEnabled(not value and self.view.process is None)

        def start_load(self):
            if self.process or self.loading:return
            if self.view.process is not None:self.info.setText('请等待血管重建结束后再加载原始点。');return
            if self.source is None:self.select_source()
            if self.source is None:return
            if not list(self.source.glob('*.mat')):self.info.setText('所选文件夹没有 MAT 文件。');return
            self.output=self.root/'outputs/raw_points'/uuid.uuid4().hex
            self.output.parent.mkdir(parents=True,exist_ok=True)
            self.cancelled=False;self.buffer='';self.tail='';self.busy(True)
            proc=QProcess(self);self.process=proc;proc.setWorkingDirectory(str(self.root));proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            env=QProcessEnvironment.systemEnvironment();env.insert('PYTHONIOENCODING','utf-8');proc.setProcessEnvironment(env)
            proc.readyReadStandardOutput.connect(self.read);proc.finished.connect(self.finished);proc.errorOccurred.connect(self.error)
            python=self.root/'runtime/python.exe'
            proc.start(str(python) if python.exists() else sys.executable,['-B','-u',str(Path(__file__).resolve()),'--root',str(self.root),'--source',str(self.source),'--output',str(self.output)])
            self.info.setText('正在读取全部原始位置；现有显示保留。')

        def read(self):
            if self.process is None:return
            chunk=bytes(self.process.readAllStandardOutput()).decode('utf-8',errors='replace');self.buffer+=chunk;self.tail=(self.tail+chunk)[-2000:]
            with (self.output.parent/(self.output.name+'.log')).open('a',encoding='utf-8') as f:f.write(chunk)
            while '\n' in self.buffer:
                line,self.buffer=self.buffer.split('\n',1)
                try:r=json.loads(line)
                except ValueError:continue
                if r.get('event')=='file':self.info.setText(f"读取文件 {r['completed']}/{r['total']}；本文件 {r['points']:,} 个原始点。")

        def error(self,error):
            if error==QProcess.ProcessError.FailedToStart:
                proc=self.process;self.process=None;self.busy(False);self.info.setText('原始点读取进程无法启动。')
                if proc:proc.deleteLater()

        def finished(self,code,status):
            self.read();proc=self.process;self.process=None
            if proc:proc.deleteLater()
            if self.cancelled or self.view.closed:self.busy(False);self.info.setText('已取消，原显示保留。');return
            if code or status!=QProcess.ExitStatus.NormalExit:
                self.busy(False);self.info.setText('加载失败，原显示保留。\n'+self.tail.strip().split('\n')[-1]);return
            try:
                self.manifest=json.loads((self.output/'manifest.json').read_text(encoding='utf-8'))
                self.pending=list(self.manifest['records']);self.new_items=[];self.loading=True
                QTimer.singleShot(0,self.load_next)
            except Exception as e:self.busy(False);self.info.setText('读取点缓存失败：'+str(e))

        def load_next(self):
            try:
                if self.cancelled or self.view.closed:raise RuntimeError('已取消')
                if self.pending:
                    r=self.pending.pop(0)
                    if r['points']:
                        a=np.load(self.output/r['file'],mmap_mode='r',allow_pickle=False)
                        if a.shape!=(r['points'],3) or not np.isfinite(a).all():raise ValueError('原始点缓存无效')
                        points=vtkPoints();points.SetData(numpy_to_vtk(a,deep=False))
                        poly=vtkPolyData();poly.SetPoints(points)
                        mapper=vtkPointGaussianMapper();mapper.SetInputData(poly);mapper.SetScaleFactor(0)
                        actor=vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetColor(.62,.83,1);actor.GetProperty().SetPointSize(self.size.value());actor.SetVisibility(False)
                        self.view.plotter.add_actor(actor,render=False)
                        self.new_items.append((actor,a,poly,mapper))
                    self.info.setText(f"准备显示 {len(self.manifest['records'])-len(self.pending)}/{len(self.manifest['records'])} 个文件。")
                    QTimer.singleShot(0,self.load_next);return
                for actor,*_ in self.items:self.view.plotter.remove_actor(actor,render=False)
                self.items=self.new_items;self.new_items=[];self.loading=False;self.busy(False)
                self.only.setEnabled(True)
                if self.only.isChecked():self.mode(True)
                else:self.only.setChecked(True)
                self.view.plotter.reset_camera();self.view.plotter.render()
                rejected=sum(len(r.get('rejected_cells',[])) for r in self.manifest['records'])
                self.info.setText(f"已显示全部 {self.manifest['total_points']:,} 个有效原始采样点；无插值、平滑、分割或抽样。\n格式不合格轨迹：{rejected}；点大小仅为屏幕显示大小。")
            except Exception as e:
                for actor,*_ in self.new_items:self.view.plotter.remove_actor(actor,render=False)
                self.new_items=[];self.loading=False;self.busy(False);self.info.setText('未切换原显示：'+str(e))

        def mode(self,enabled):
            if enabled and not self.saved:self.saved={k:b.isChecked() for k,b in self.view.layers.items()}
            for k,actor in self.view.actors.items():actor.visibility=False if enabled else self.view.layers[k].isChecked()
            for k,b in self.view.layers.items():b.setEnabled(not enabled and (k in self.view.actors))
            for actor,*_ in self.items:actor.SetVisibility(enabled)
            self.view.stats.setVisible(not enabled)
            self.view.opacity.setEnabled(not enabled)
            self.view.desc.setText('原始测量位置 · XYZ / mm' if enabled else f"当前模型：{self.view.report['grid']['spacing_mm']*1000:g} μm 网格 · XYZ / mm")
            if not enabled:self.saved={}
            self.view.plotter.render()

        def point_size(self,value):
            for actor,*_ in self.items:actor.GetProperty().SetPointSize(value)
            self.view.plotter.render()

        def stop(self):
            self.cancelled=True;self.cancel.setEnabled(False)
            if self.process:self.process.kill()

        def shutdown(self):
            self.stop()
            if self.process:self.process.waitForFinished(3000)
