"""Native vessel viewer with an isolated, cancellable parameterized reconstruction job."""
from pathlib import Path
from datetime import datetime
import json
import uuid
import sys
import numpy as np
from PySide6.QtCore import Qt, QProcess, QProcessEnvironment
from PySide6.QtWidgets import (QWidget,QHBoxLayout,QVBoxLayout,QLabel,QCheckBox,
    QPushButton,QSlider,QTabWidget,QFileDialog,QMessageBox,QScrollArea,
    QFormLayout,QDoubleSpinBox,QSpinBox,QGroupBox,QProgressBar)
import pyvista as pv
from pyvistaqt import QtInteractor
from ulmvis.app.raw_points import RawPointsPanel

DEFAULTS = dict(spacing_mm=.02,gaussian_sigma_mm=.024,low=1.8,high=4.5,
                seed_tracks=22,seed_files=4,min_component_voxels=512,
                max_gap_ms=10.,max_edge_mm=.15)

def edge_mesh(segments):
    points=np.asarray(segments,dtype=float).reshape(-1,3)
    n=len(points)//2
    cells=np.column_stack((np.full(n,2),np.arange(n)*2,np.arange(n)*2+1)).ravel()
    return pv.PolyData(points,lines=cells)

class ReconstructionView(QWidget):
    def __init__(self,directory,parent=None):
        super().__init__(parent)
        self.directory=Path(directory).resolve()
        self.root=self.directory.parent.parent
        self.code_root=Path(__file__).resolve().parents[3]
        self.input_directory=self.root/'tracks'
        local_input=self.code_root.parent/'ULMvis_血管版/tracks'
        if not list(self.input_directory.glob('*.mat')) and local_input.is_dir():self.input_directory=local_input
        dataset_config = self.code_root.parent/'current_dataset.json'
        if dataset_config.is_file():
            dataset = json.loads(dataset_config.read_text(encoding='utf-8-sig'))
            self.input_directory = Path(dataset['default_input_directory'])
        self.closed=False
        self.process=None
        self.cancelled=False
        self.actors={}
        self.buffer=''
        self.error_tail=''
        self.pointer=self.root/'assets/active_vessel.json'
        if self.pointer.exists():
            try:
                candidate=(self.root/json.loads(self.pointer.read_text(encoding='utf-8'))['directory']).resolve()
                if candidate.is_relative_to(self.root/'outputs') and (candidate/'reconstruction_report.json').is_file():
                    self.directory=candidate
            except (ValueError,KeyError,OSError): pass
        layout=QHBoxLayout(self)
        scroll=QScrollArea(); scroll.setWidgetResizable(True); scroll.setMinimumWidth(340); scroll.setMaximumWidth(390)
        self.scroll=scroll
        sidebar=QWidget(); controls=QVBoxLayout(sidebar); scroll.setWidget(sidebar)
        title=QLabel('血管重建 · 完整空间'); title.setStyleSheet('font-size:20px;font-weight:600;color:#edc59a')
        controls.addWidget(title)
        self.desc=QLabel(); controls.addWidget(self.desc)
        self.plotter=QtInteractor(self,auto_update=False)
        self.plotter.set_background('#111721'); self.plotter.enable_trackball_style(); self.plotter.add_axes()
        self.layers={}
        for key,text in [('surface','血管表面'),('skeleton','重算骨架'),('tracks','原始轨迹抽样')]:
            box=QCheckBox(text); box.setObjectName('vessel_'+key); box.setChecked(key=='surface')
            box.toggled.connect(lambda visible,k=key:self.set_visibility(k,visible))
            controls.addWidget(box); self.layers[key]=box
        self.opacity_label=QLabel('表面不透明度 100%'); controls.addWidget(self.opacity_label)
        self.raw_points=RawPointsPanel(self); controls.insertWidget(2,self.raw_points)
        self.opacity=QSlider(Qt.Orientation.Horizontal); self.opacity.setRange(10,100); self.opacity.setValue(100)
        self.opacity.valueChanged.connect(self.set_opacity); controls.addWidget(self.opacity)
        views=QHBoxLayout()
        for text,callback in [('三维',self.plotter.view_isometric),('XY',self.plotter.view_xy),('XZ',self.plotter.view_xz),('YZ',self.plotter.view_yz)]:
            b=QPushButton(text); b.clicked.connect(lambda checked=False,f=callback:self.camera(f)); views.addWidget(b)
        controls.addLayout(views)
        save=QPushButton('保存当前图片'); save.clicked.connect(self.save_image); controls.addWidget(save)
        self.stats=QLabel(); self.stats.setWordWrap(True); controls.addWidget(self.stats)
        self.settings=QGroupBox('重建参数（修改后点击重新生成）'); form=QFormLayout(self.settings)
        self.input_label=QLabel(str(self.input_directory));self.input_label.setWordWrap(True)
        form.addRow('重建 MAT 目录',self.input_label)
        self.select_input=QPushButton('选择重建用 MAT 文件夹');self.select_input.clicked.connect(self.choose_rebuild_input)
        form.addRow(self.select_input)
        self.fields={}
        specifications=[
            ('spacing_mm','体素边长',10,200,1,' μm',1000,'越小越精细，也更占内存；过大的网格会被拒绝。'),
            ('gaussian_sigma_mm','平滑尺度',1,200,1,' μm',1000,'增大可能填合小间隙，也可能合并相邻血管。'),
            ('low','弱阈值',.01,1000,.1,'',1,'降低会保留更多弱信号，也可能增加杂散结构。'),
            ('high','强阈值',.01,1000,.1,'',1,'必须不小于弱阈值。'),
            ('seed_tracks','种子最低轨迹数',1,100000,1,' 条',1,'强种子所在体素的不同轨迹数。'),
            ('seed_files','种子最低文件数',1,16,1,' 个',1,'不能超过 tracks 目录中 MAT 文件数。'),
            ('min_component_voxels','最小连通区域',1,10000000,1,' 体素',1,'删除小的独立区域，不会连接断口。'),
            ('max_gap_ms','最大时间间隔',.01,1000,1,' ms',1,'超过此间隔的相邻轨迹点不插值连接。'),
            ('max_edge_mm','最大连接距离',.001,5,.01,' mm',1,'超过此距离的相邻轨迹点不插值连接。')]
        for key,label,lo,hi,step,suffix,scale,tip in specifications:
            field=QSpinBox() if key in ('seed_tracks','seed_files','min_component_voxels') else QDoubleSpinBox()
            if isinstance(field,QDoubleSpinBox): field.setDecimals(3)
            field.setRange(lo,hi); field.setSingleStep(step); field.setSuffix(suffix); field.setToolTip(tip)
            field.setKeyboardTracking(False); field.setObjectName('parameter_'+key)
            self.fields[key]=(field,scale); form.addRow(label,field)
        controls.addWidget(self.settings)
        self.defaults=QPushButton('恢复默认参数'); self.defaults.clicked.connect(lambda:self.fill_fields(DEFAULTS)); controls.addWidget(self.defaults)
        row=QHBoxLayout(); self.rebuild=QPushButton('重新生成模型'); self.cancel=QPushButton('取消计算'); self.cancel.setEnabled(False)
        self.rebuild.clicked.connect(self.start_rebuild); self.cancel.clicked.connect(self.cancel_rebuild)
        row.addWidget(self.rebuild); row.addWidget(self.cancel); controls.addLayout(row)
        self.progress=QProgressBar(); self.progress.setRange(0,1); self.progress.setValue(0); self.progress.setTextVisible(False); controls.addWidget(self.progress)
        self.status=QLabel('就绪：修改参数后重新生成，当前模型会保留到新结果成功。'); self.status.setWordWrap(True); controls.addWidget(self.status)
        note=QLabel('后台低优先级计算，仍会占用内存和磁盘。\n改变体素或轨迹连接条件需要重新处理 MAT。\n颜色不代表动静脉；几何结果未验证解剖准确性。'); note.setWordWrap(True); note.setStyleSheet('font-size:12px;color:#a8b8ca'); controls.addWidget(note)
        controls.addStretch()
        layout.addWidget(scroll); layout.addWidget(self.plotter,1)
        self.plotter.enable_parallel_projection()
        try: self.load_model(self.directory)
        except Exception:
            fallback=self.root/'assets/vessel'
            if self.directory==fallback: raise
            self.load_model(fallback)
            self.status.setText('上次结果读取失败，已显示原完整模型。')
        self.fill_from_report()

    def fill_fields(self,values):
        for key,(field,scale) in self.fields.items(): field.setValue(values[key]*scale)

    def fill_from_report(self):
        cfg=self.report['effective_config']; values=DEFAULTS.copy()
        values.update({k:v for k,v in cfg['segmentation'].items() if k in values})
        values.update(spacing_mm=cfg['spacing_mm'],max_gap_ms=cfg['preparation']['max_time_gap_s']*1000,max_edge_mm=cfg['preparation']['max_edge_mm'])
        self.fill_fields(values)

    def parameters(self):
        v={k:field.value()/scale for k,(field,scale) in self.fields.items()}
        if v['low']>v['high']: raise ValueError('弱阈值不能大于强阈值。')
        n=len(list(self.input_directory.glob('*.mat')))
        if not 1<=n<=16: raise ValueError('请选择包含 1–16 个 MAT 文件的重建目录。')
        if v['seed_files']>n: raise ValueError(f'当前只有 {n} 个 MAT 文件，请降低种子最低文件数。')
        return dict(spacing_mm=v['spacing_mm'],segmentation={k:int(v[k]) if k in ('seed_tracks','seed_files','min_component_voxels') else v[k] for k in ('gaussian_sigma_mm','low','high','seed_tracks','seed_files','min_component_voxels')},
                    preparation=dict(max_time_gap_s=v['max_gap_ms']/1000,max_edge_mm=v['max_edge_mm']))

    def load_model(self,directory):
        directory=Path(directory)
        report=json.loads((directory/'reconstruction_report.json').read_text(encoding='utf-8'))
        with np.load(directory/'vessel_surface.npz',allow_pickle=False) as data:
            vertices,faces=data['vertices_xyz_mm'],data['triangles']
        if not len(vertices) or not len(faces) or not np.isfinite(vertices).all() or faces.min()<0 or faces.max()>=len(vertices): raise ValueError('模型网格无效')
        meshes={'surface':pv.PolyData(vertices,np.column_stack((np.full(len(faces),3),faces)).ravel())}
        with np.load(directory/'overlay_segments.npz',allow_pickle=False) as data:
            for key in ('skeleton','tracks'):
                if not np.isfinite(data[key]).all(): raise ValueError('叠加数据含无效坐标')
                meshes[key]=edge_mesh(data[key]) if data[key].size else None
        new={}
        try:
            for key,mesh in meshes.items():
                if mesh is None: continue
                options=dict(color='#e4b588',smooth_shading=True,ambient=.3,diffuse=.75,specular=.15,show_scalar_bar=False) if key=='surface' else dict(color='#72e2c4' if key=='skeleton' else '#a6c8ff',line_width=3 if key=='skeleton' else 1.5,lighting=False)
                new[key]=self.plotter.add_mesh(mesh,render=False,**options)
                new[key].visibility=self.layers[key].isChecked()
            new['surface'].prop.opacity=self.opacity.value()/100
        except Exception:
            for actor in new.values(): self.plotter.remove_actor(actor,render=False)
            raise
        for actor in self.actors.values(): self.plotter.remove_actor(actor,render=False)
        self.actors=new
        self.surface_actor=new['surface']; self.skeleton_actor=new.get('skeleton'); self.track_actor=new.get('tracks')
        self.report=report; self.directory=directory
        for key in ('skeleton','tracks'): self.layers[key].setEnabled(key in new)
        m=report['metrics']; self.desc.setText(f"当前模型：{report['grid']['spacing_mm']*1000:g} μm 网格 · XYZ / mm")
        self.stats.setText(f"区域体积：{m['volume_mm3']:.6f} mm³\n区域体素：{m['mask_voxels']:,} · 连通分量：{m['components']}\n骨架体素：{m['skeleton_voxels']:,}")
        self.layers['tracks'].setText(f"原始轨迹抽样（{m['display_sample_tracks']} 条）")
        self.plotter.view_isometric(); self.plotter.reset_camera(); self.plotter.render()
        if self.raw_points.only.isChecked():self.raw_points.mode(True)

    def busy(self,value):
        self.settings.setEnabled(not value); self.defaults.setEnabled(not value); self.rebuild.setEnabled(not value); self.cancel.setEnabled(value)
        self.progress.setRange(0,0 if value else 1); self.progress.setValue(0)

    def start_rebuild(self):
        if self.process is not None: return
        if self.raw_points.process is not None or self.raw_points.loading:
            self.status.setText('请先等待或取消原始点加载。');self.scroll.ensureWidgetVisible(self.status);return
        if not list(self.input_directory.glob('*.mat')):self.choose_rebuild_input()
        try:
            cfg=self.parameters()
            self.job=self.root/'outputs/rebuild_jobs'/ (datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
            self.job.mkdir(parents=True)
            config=self.job/'parameters.json'; config.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
        except Exception as exc:
            self.status.setText(str(exc));self.scroll.ensureWidgetVisible(self.status);return
        self.cancelled=False; self.buffer=''; self.error_tail=''
        process=QProcess(self); self.process=process
        process.setWorkingDirectory(str(self.root)); process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env=QProcessEnvironment.systemEnvironment(); env.insert('PYTHONIOENCODING','utf-8')
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): env.insert(key,'1')
        process.setProcessEnvironment(env)
        process.readyReadStandardOutput.connect(self.read_progress)
        process.finished.connect(self.finished)
        process.errorOccurred.connect(self.process_error)
        self.busy(True); self.status.setText('正在启动后台计算，当前模型保持可用。')
        self.scroll.ensureWidgetVisible(self.status)
        process.start(str(self.root/'runtime/python.exe') if (self.root/'runtime/python.exe').exists() else sys.executable,['-B','-u',str(self.code_root/'rebuild_full_space.py'),'--root',str(self.root),'--input',str(self.input_directory),'--config',str(config),'--output',str(self.job)])

    def choose_rebuild_input(self):
        selected=QFileDialog.getExistingDirectory(self,'选择重建用原始 MAT 文件夹',str(self.input_directory))
        if selected:self.input_directory=Path(selected);self.input_label.setText(str(self.input_directory))

    def read_progress(self):
        if self.process is None: return
        chunk=bytes(self.process.readAllStandardOutput()).decode('utf-8',errors='replace')
        if not chunk: return
        with (self.job/'worker.log').open('a',encoding='utf-8') as log: log.write(chunk)
        self.error_tail=(self.error_tail+chunk)[-3000:]; self.buffer+=chunk
        while '\n' in self.buffer:
            line,self.buffer=self.buffer.split('\n',1)
            try: item=json.loads(line)
            except ValueError: continue
            labels={'memory':'准备计算','check_source':'校验原始文件','reuse_counts':'复用已验证的体素投票','scan':'扫描原始轨迹','grid':'建立完整空间网格','accumulate':'累计轨迹投票','smoothing':'平滑密度','segment':'分割血管区域','marching_cubes':'生成血管表面','surface':'表面已生成','skeletonize':'生成骨架','validate':'验证新模型','complete':'计算完成，正在加载新模型'}
            label=labels.get(item.get('event'))
            if label:
                detail=f" {item['completed']}/{item['total']}" if 'completed' in item else (' · '+item['file'] if 'file' in item else '')
                self.status.setText(label+detail)

    def process_error(self,error):
        if error==QProcess.ProcessError.FailedToStart:
            self.status.setText('计算进程无法启动，旧模型未改变。请检查包内 runtime/python.exe。')
            self.busy(False); proc=self.process; self.process=None
            if proc: proc.deleteLater()

    def finished(self,code,status):
        self.read_progress()
        proc=self.process; self.process=None
        self.busy(False)
        if proc: proc.deleteLater()
        if self.closed: return
        if self.cancelled:
            self.status.setText('已取消计算，旧模型未改变。'); return
        if code!=0 or status!=QProcess.ExitStatus.NormalExit:
            detail=self.error_tail.strip().splitlines()[-1] if self.error_tail.strip() else '计算进程异常退出'
            self.status.setText('重建失败，旧模型未改变。\n'+detail+'\n详细记录：'+str(self.job/'worker.log')); return
        old=self.directory
        try:
            target=self.job/'assets'
            self.load_model(target)
            if self.raw_points.only.isChecked():self.raw_points.only.setChecked(False)
            temp=self.pointer.with_name('active_vessel.'+uuid.uuid4().hex+'.tmp')
            temp.write_text(json.dumps({'directory':str(target.relative_to(self.root))}),encoding='utf-8')
            temp.replace(self.pointer)
            self.status.setText('重建成功，已显示新模型；下次启动会自动打开此结果。')
        except Exception as exc:
            if self.directory!=old: self.load_model(old)
            self.status.setText('新结果加载失败，已保留旧模型。\n'+str(exc))

    def cancel_rebuild(self):
        if self.process is not None:
            self.cancelled=True; self.cancel.setEnabled(False); self.status.setText('正在取消计算…'); self.process.kill()

    def set_visibility(self,key,visible):
        if key in self.actors: self.actors[key].visibility=visible; self.plotter.render()

    def set_opacity(self,value):
        if 'surface' in self.actors: self.actors['surface'].prop.opacity=value/100
        self.opacity_label.setText(f'表面不透明度 {value}%'); self.plotter.render()

    def camera(self,function):
        function(); self.plotter.reset_camera(); self.plotter.render()

    def save_image(self):
        path,_=QFileDialog.getSaveFileName(self,'保存血管视图','血管重建.png','PNG 图片 (*.png)')
        if path:
            try: self.plotter.screenshot(path)
            except Exception as exc: QMessageBox.warning(self,'保存失败',str(exc))

    def shutdown(self):
        if not self.closed:
            self.closed=True
            self.raw_points.shutdown()
            if self.process is not None:
                proc=self.process; self.cancelled=True; proc.kill(); proc.waitForFinished(3000)
            self.plotter.close()

def install_reconstruction_tab(window):
    original=window.takeCentralWidget(); tabs=QTabWidget(window); tabs.setObjectName('ulmvis_views')
    tabs.addTab(original,'轨迹可视化')
    panel=ReconstructionView(Path(__file__).resolve().parents[3]/'assets/vessel',tabs)
    tabs.addTab(panel,'血管重建'); window.setCentralWidget(tabs)
    window.reconstruction_panel=panel; window.view_tabs=tabs
    window.setWindowTitle('ULMvis 0.2.0 · 轨迹可视化 / 血管重建')
    def switched(index):
        if index==1: window.pause(); panel.plotter.render()
        else: window.draw()
    tabs.currentChanged.connect(switched); tabs.setCurrentIndex(1)
