"""Minimal Qt depth controls over the existing read-only cache/player."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import json
import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (QApplication,QLabel,QSlider,QDoubleSpinBox,QCheckBox,QPushButton,QComboBox,QGridLayout,QGroupBox,QHBoxLayout)
from .playback_window import PlaybackWindow
from ulmvis.data.scene_assets import SceneAssets
from ulmvis.rendering.orientation import SpatialAids


class DepthViewer(PlaybackWindow):
    def __init__(self,assets:SceneAssets,*,session:Path,initial_frame:int=225):
        self.r3_ready=False
        self.r3_assets=assets
        super().__init__(assets,mode="A",session=session,initial_frame=initial_frame)
        self.aids=SpatialAids(self.scene)
        self.mode_box.blockSignals(True)
        self.mode_box.clear()
        for name,value in (("A · R2 原始空间","A"),("B · 深度衰减","B"),("C · 深度切片","C"),("D · 焦点与背景","D")):
            self.mode_box.addItem(name,value)
        self.mode_box.setCurrentIndex(0)
        self.mode_box.blockSignals(False)
        self.setWindowTitle("ULMvis | D8-R3 stable | Interactive Depth Slab")
        layout=self.centralWidget().layout()
        layout.itemAt(0).layout().itemAt(0).widget().setText("D8-R3 · 空间深度")
        self.r3_footer=layout.itemAt(3).layout()
        self.depth_widgets={}
        self.pending={}
        self.control_requests=0
        self.control_latencies=[]
        self.camera_latencies=[]
        self.last_camera_check=0.
        self.pending_since=None
        self.depth_timer=QTimer(self)
        self.depth_timer.setSingleShot(True)
        self.depth_timer.setInterval(self.r3_assets.r3_config["slider_throttle_ms"])
        self.depth_timer.timeout.connect(self.apply_pending)
        group=QGroupBox("相机对齐的深度窗口 · 隐藏不改变粒子生命")
        grid=QGridLayout(group)
        self.enabled_box=QCheckBox("启用深度显示")
        self.enabled_box.setChecked(True)
        self.enabled_box.toggled.connect(lambda value:self.queue_parameters(enabled=value))
        grid.addWidget(self.enabled_box,0,0)
        self.depth_note=QLabel()
        grid.addWidget(self.depth_note,0,1,1,5)
        for col,(key,title,maximum) in enumerate((("focus","焦点",1000),("thickness","厚度",1000),("feather","羽化",250))):
            slider=QSlider(Qt.Orientation.Horizontal)
            slider.setRange(10 if key=="thickness" else 0,maximum)
            slider.setValue(round(getattr(self.scene.depth_controller.parameters,key)*1000))
            label=QLabel(title)
            spin=QDoubleSpinBox()
            spin.setDecimals(3);spin.setSuffix(" mm");spin.setRange(.001 if key=="thickness" else 0,1000);spin.setSingleStep(.1)
            self.depth_widgets[key]=(slider,spin,label)
            slider.valueChanged.connect(lambda value,k=key:self.queue_parameters(**{k:value/1000}))
            spin.valueChanged.connect(lambda value,k=key:self.from_mm(k,value))
            grid.addWidget(label,1,col*2);grid.addWidget(spin,1,col*2+1);grid.addWidget(slider,2,col*2,1,2)
        self.background_slider=QSlider(Qt.Orientation.Horizontal)
        self.background_slider.setRange(0,100);self.background_slider.setValue(12)
        self.background_slider.valueChanged.connect(lambda v:self.queue_parameters(background_opacity=v/100))
        self.background_label=QLabel("切片外 12%")
        grid.addWidget(self.background_label,3,0);grid.addWidget(self.background_slider,3,1)
        self.near_spin=self._spin(.0,.99,.1,.05)
        self.far_spin=self._spin(.01,1,.9,.05)
        self.strength_spin=self._spin(.01,10,1.5,.1)
        self.minimum_spin=self._spin(0,1,.12,.05)
        attenuation=QHBoxLayout()
        for key,label,widget in (("near","近端",self.near_spin),("far","远端",self.far_spin),("strength","强度",self.strength_spin),("minimum_opacity","最低",self.minimum_spin)):
            attenuation.addWidget(QLabel(label));attenuation.addWidget(widget)
            widget.valueChanged.connect(lambda v,k=key:self.queue_parameters(**{k:v}))
        grid.addLayout(attenuation,3,2,1,4)
        self.context_spin=self._spin(0,1,.15,.05)
        self.context_spin.valueChanged.connect(lambda v:self.queue_parameters(context_opacity=v))
        self.roi_spins=[]
        roirow=QHBoxLayout();roirow.addWidget(QLabel("D 背景"));roirow.addWidget(self.context_spin)
        for axis in range(3):
            roirow.addWidget(QLabel("XYZ"[axis]))
            pair=[]
            for edge in range(2):
                spin=self._spin(-1000,1000,self.scene.depth_controller.parameters.focus_roi[axis][edge],.1)
                spin.setSuffix(" mm");spin.setDecimals(3);spin.setMaximumWidth(105)
                spin.editingFinished.connect(self.roi_changed);pair.append(spin);roirow.addWidget(spin)
            self.roi_spins.append(pair)
        self.focus_roi_button=QPushButton("靠近焦点框")
        self.focus_roi_button.clicked.connect(self.focus_roi)
        roirow.addWidget(self.focus_roi_button)
        grid.addLayout(roirow,4,0,1,6)
        layout.insertWidget(1,group)
        aidsrow=QHBoxLayout()
        for key,title in (("axes","XYZ"),("box","点云范围"),("roi","焦点框"),("marker","相机焦点")):
            box=QCheckBox(title)
            box.toggled.connect(lambda value,k=key:self.toggle_aid(k,value))
            aidsrow.addWidget(box)
        self.perspective_box=QCheckBox("透视")
        self.perspective_box.toggled.connect(self.set_perspective)
        aidsrow.addWidget(self.perspective_box)
        self.camera_box=QComboBox()
        for label,value in (("相机预设","Reset"),("正面","Front"),("侧面","Side"),("顶部","Top")):
            self.camera_box.addItem(label,value)
        self.camera_box.activated.connect(lambda *_:self.camera_preset(self.camera_box.currentData()))
        aidsrow.addWidget(self.camera_box)
        aidsrow.addWidget(QLabel("点云框不是器官边界；切片沿相机视线，非世界 z"));aidsrow.addStretch()
        layout.insertLayout(2,aidsrow)
        self.r3_ready=True
        self.refresh_legend()
        self.update_depth_labels()
        self._sync_controls()
        self.save_state()

    @staticmethod
    def _spin(low,high,value,step):
        spin=QDoubleSpinBox();spin.setRange(low,high);spin.setDecimals(2);spin.setSingleStep(step);spin.setValue(value)
        return spin

    def queue_parameters(self,**values):
        if not self.r3_ready or self.closed:return
        self.pending.update(values);self.control_requests+=1
        if not self.depth_timer.isActive():
            self.pending_since=perf_counter();self.depth_timer.start()

    def apply_pending(self):
        if not self.pending or self.closed:return
        values=self.pending;self.pending={}
        try:
            self.scene.depth_controller.update(**values)
            cpu=self.scene.refresh_depth()
            rendered=self.draw()
            self.control_latencies.append({"latency_ms":1000*(perf_counter()-self.pending_since),"rgba_cpu_ms":cpu,"rendered":rendered,"revision":self.scene.depth_controller.revision})
            self.control_latencies=self.control_latencies[-1000:]
            self.update_depth_labels()
        except ValueError as error:
            self.update_depth_labels()
            self.depth_note.setText(str(error))

    def from_mm(self,key,value):
        depth=self.scene.camera_depth
        if depth.span_mm<=1e-12:return
        normalized=(value-depth.minimum_mm)/depth.span_mm if key=="focus" else value/depth.span_mm
        low=.01 if key=="thickness" else 0
        maximum=.25 if key=="feather" else 1
        self.queue_parameters(**{key:float(np.clip(normalized,low,maximum))})

    def roi_changed(self):
        self.queue_parameters(focus_roi=[[spin.value() for spin in pair] for pair in self.roi_spins])

    def update_depth_labels(self):
        p=self.scene.depth_controller.parameters;depth=self.scene.camera_depth
        window=self.scene.depth_controller.physical_window(depth)
        self.depth_note.setText(f"深度 {depth.minimum_mm:.2f}–{depth.maximum_mm:.2f} mm · 窗口 {window['slab_bounds_mm'][0]:.2f}–{window['slab_bounds_mm'][1]:.2f} mm · 朝向跟随相机")
        for key,(slider,spin,label) in self.depth_widgets.items():
            slider.setEnabled(p.enabled and p.mode=="C");spin.setEnabled(p.enabled and p.mode=="C")
            slider.blockSignals(True);slider.setValue(round(getattr(p,key)*1000));slider.blockSignals(False)
            spin.blockSignals(True)
            spin.setRange(depth.minimum_mm if key=="focus" else .001 if key=="thickness" else 0,depth.maximum_mm if key=="focus" else max(.001,depth.span_mm))
            spin.setValue(window[{"focus":"centre_mm","thickness":"thickness_mm","feather":"feather_mm"}[key]])
            spin.blockSignals(False)
            label.setText({"focus":"焦点","thickness":"厚度","feather":"羽化"}[key]+f" {100*getattr(p,key):.1f}%")
        self.background_label.setText(f"切片外 {100*p.background_opacity:.0f}%")
        self.background_slider.blockSignals(True);self.background_slider.setValue(round(100*p.background_opacity));self.background_slider.blockSignals(False)
        self.background_slider.setEnabled(p.enabled and p.mode=="C")
        for key,widget in (("near",self.near_spin),("far",self.far_spin),("strength",self.strength_spin),("minimum_opacity",self.minimum_spin),("context_opacity",self.context_spin)):
            widget.blockSignals(True);widget.setValue(getattr(p,key));widget.blockSignals(False)
            widget.setEnabled(p.enabled and p.mode==("D" if key=="context_opacity" else "B"))
        for axis,pair in enumerate(self.roi_spins):
            for edge,spin in enumerate(pair):
                spin.blockSignals(True);spin.setValue(p.focus_roi[axis][edge]);spin.blockSignals(False)
                spin.setEnabled(p.enabled and p.mode=="D")
        self.perspective_box.blockSignals(True);self.perspective_box.setChecked(not self.plotter.camera.parallel_projection);self.perspective_box.blockSignals(False)

    def refresh_legend(self):
        super()._legend()
        low,high=self.scene.colors.limits
        self.r3_footer.itemAt(2).widget().setText(f"{low:.1f}")
        self.r3_footer.itemAt(4).widget().setText(f"{high:.1f} mm/s")
        self.meaning.setText("R2 速度色标保持 · 隐藏 ≠ 死亡 · Synthetic representative flow · 轨迹同步未验证")

    def change_mode(self,*_):
        if not self.r3_ready:return super().change_mode()
        self.scene.set_depth_mode(self.mode_box.currentData());self.draw();self.update_depth_labels();self.save_state()

    def change_view(self,*_):
        if not self.r3_ready:return super().change_view()
        self.scene.restore_camera(self.view_box.currentData());self.refresh_legend();self.aids.update();self.update_depth_labels();self.draw();self.save_state()

    def tick(self):
        if not self.r3_ready:return super().tick()
        if self.closed:return
        changed=False
        now=perf_counter()
        if now-self.last_camera_check>=self.r3_assets.r3_config["camera_throttle_ms"]/1000:
            self.last_camera_check=now
            changed=self.scene.refresh_camera()
            if changed:
                self.camera_latencies.append(self.scene.last_camera_update_ms)
                self.camera_latencies=self.camera_latencies[-1000:]
                self.update_depth_labels()
        status=self.controller.tick()
        if status.requested_frame_index!=self.current_index:
            self.loader.request(status.request_generation,status.requested_frame_index)
        elif changed:self.draw()
        self._sync_controls()

    def _sync_controls(self):
        super()._sync_controls()
        if self.r3_ready and not self.last_error:
            coverage=self.scene.coverage
            static=sum(coverage[k]["positive_byte_alpha"] for k in ("structure","detail"))
            self.info.setText(f"有非零 alpha 的静态点 {static:,}/{len(self.scene.static_xyz):,} · 合成头 {coverage['head']['positive_byte_alpha']:,}/{coverage['head']['total']:,}")

    def toggle_aid(self,key,value):
        self.aids.update(**{key:value});self.draw()

    def camera_preset(self,name):
        self.aids.preset(name);self.update_depth_labels();self.draw()

    def set_perspective(self,value):
        self.aids.perspective(value);self.update_depth_labels();self.draw()

    def focus_roi(self):
        self.aids.focus_roi();self.update_depth_labels();self.draw()

    def save_state(self):
        state=super().save_state()
        if self.r3_ready:
            state.update(depth_mode=self.scene.depth_controller.parameters.mode,depth=self.scene.metadata(),control_requests=self.control_requests,
                parameter_updates=self.scene.depth_update_count,recent_slider_latency=self.control_latencies[-10:])
            temp=self.session/"state.tmp";temp.write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding="utf-8");temp.replace(self.session/"state.json")
        return state

    def closeEvent(self,event):
        if self.r3_ready:self.depth_timer.stop()
        super().closeEvent(event)

