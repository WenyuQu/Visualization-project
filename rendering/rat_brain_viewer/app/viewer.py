"""Native, offline, rotatable 4D viewer for the complete rat-brain acquisition."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as Q
import numpy as np

from renderer import Dataset, Renderer, HERE, ZOOM_START_MM, INSPECTION_HEIGHT_MM
from picking import pick_displayed
from acquisition import AcquisitionSequence, file_clock
from motion import between_frames
from speed_colour import STOPS, COLOURS, UNKNOWN

Qt=C.Qt
COLOUR_NAMES={'direction':'Flow direction','speed':'Track speed'}
MODES={'side':'Whole brain (side)','front':'Whole brain (front)','detail':'Gold/blue close-up'}
PLAYBACK_RATES=(.025,.05,.10,.25,1.)
STYLES="""
QWidget { background:#12111c; color:#ece8f3; }
QFrame#panel { background:#1b1927; border:1px solid #373244; border-radius:10px; }
QFrame#panel QLabel, QFrame#panel QWidget#clear { background:transparent; }
QLabel#title { font-size:26px; font-weight:600; }
QLabel#sub, QLabel#help { color:#bdb3c6; font-size:13px; }
QLabel#section { color:#bbafc9; font-size:13px; font-weight:600; }
QLabel#readout { color:#f4edf6; font-size:18px; font-weight:600; }
QPushButton, QComboBox { background:#242130; border:1px solid #443e51;
                         border-radius:6px; padding:6px 12px; min-height:19px; }
QPushButton:hover, QComboBox:hover { background:#343042; border-color:#686077; }
QPushButton:checked { background:#493c28; color:#ffe197; border-color:#947644; }
QPushButton#play { background:#f1cd83; color:#211b14; border:0; font-weight:600; }
QPushButton#play:hover { background:#ffe0a2; }
QPushButton:focus, QComboBox:focus { border:1px solid #c5a76d; }
QSlider::groove:horizontal { height:5px; border-radius:2px; background:#393344; }
QSlider::sub-page:horizontal { background:#b89153; border-radius:2px; }
QSlider::handle:horizontal { background:#ffdf9e; width:13px; margin:-5px 0; border-radius:6px; }
QToolTip { background:#302b3e; color:#f8f1fb; padding:4px; border:1px solid #655971; }
"""


class Signals(C.QObject):
    done=C.pyqtSignal(object)
    error=C.pyqtSignal(str)


class Worker(threading.Thread):
    def __init__(self,sequence):
        super().__init__(name='measured-flow-renderer',daemon=True)
        self.sequence=sequence
        self.renderer=Renderer(sequence.data);self.signals=Signals()
        self.cv=threading.Condition();self.latest=None;self.stopping=False

    def submit(self,request):
        with self.cv:
            self.latest=request
            self.cv.notify()

    def stop(self):
        with self.cv:
            self.stopping=True;self.cv.notify()

    def run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.latest is not None or self.stopping)
                if self.stopping:return
                epoch,cam,position,w,h,look,light,preview,ordered,colour,phase=self.latest;self.latest=None
            try:
                block,local=self.sequence.locate(position,ordered)
                source=self.sequence.source(block)
                self.renderer.use_source(source)
                heads=between_frames(source,local,phase)
                rgb,n=self.renderer.draw(cam,local,w,h,look,light,navigating=preview,colour=colour,heads=heads)
                image=G.QImage(rgb.data,w,h,rgb.strides[0],G.QImage.Format_RGB888).copy()
                self.signals.done.emit((epoch,cam,position,n,image,look,light,self.renderer.device_label,
                                        self.renderer.device_kind,preview,source,colour,phase,heads,block,local))
            except Exception:
                self.signals.error.emit(traceback.format_exc());return


class Canvas(Q.QWidget):
    def __init__(self,window):
        super().__init__();self.owner=window;self.image=None;self.last=None;self.button=None
        self.down=None;self.dragged=False;self.painted=None;self.press_view=None
        self.notice=None;self.recent_click=None
        self.notice_timer=C.QTimer(self);self.notice_timer.setSingleShot(True)
        self.notice_timer.timeout.connect(self.clear_notice)
        self.setMinimumSize(320,260);self.setSizePolicy(Q.QSizePolicy.Expanding,Q.QSizePolicy.Expanding)
        self.setCursor(Qt.OpenHandCursor);self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName('Interactive 3D microbubble playback')

    def paintEvent(self,event):
        p=G.QPainter(self);p.fillRect(self.rect(),G.QColor('#0b0916'))
        if self.image is None:
            p.setPen(G.QColor('#d3c8de'));p.drawText(self.rect(),Qt.AlignCenter,'Loading measured tracks…');return
        p.setRenderHint(G.QPainter.SmoothPixmapTransform,True)
        p.drawImage(self.rect(),self.image)
        cam=self.owner.display_camera
        if cam is None:return
        look=self.owner.display_look
        if look=='studio' and self.owner.worker.renderer.lighting_error:look='beads'
        self.painted=(self.image,cam,self.owner.display_local,look,
                      self.owner.display_preview,self.width(),self.height(),self.owner.display_source,
                      self.owner.display_colour,self.owner.display_heads)
        p.setRenderHint(G.QPainter.Antialiasing,True);p.setFont(G.QFont('Segoe UI',9))
        scale=.1 if cam.height<1.1 else (.25 if cam.height<2.8 else (.5 if cam.height<5 else 2))
        if self.owner.selected:
            scale=10.**math.floor(math.log10(cam.height*.12))
            scale*=5 if 5*scale<=cam.height*.12 else (2 if 2*scale<=cam.height*.12 else 1)
        px=scale*self.height()/cam.height
        x=18;y=self.height()-18
        p.setPen(G.QPen(G.QColor('#e0d7e7'),1.3))
        p.drawLine(C.QPointF(x,y),C.QPointF(x+px,y))
        for xx in (x,x+px):p.drawLine(C.QPointF(xx,y-3),C.QPointF(xx,y+2))
        p.drawText(C.QPointF(x,y-8),f'{scale:g} mm*')
        if self.owner.display_colour=='direction':self.draw_direction(p,cam)
        if self.notice is not None:self.draw_notice(p,cam)

    def draw_direction(self,p,cam):
        # Physical direction stays fixed in space as the observer orbits it.
        axis=np.array(self.owner.data.meta['reference']['direction'])
        vx,vy,vz=cam.axes@axis
        origin=C.QPointF(self.width()-43,self.height()-30)
        for sign,color in ((1,'#ffd362'),(-1,'#45c9ff')):
            d=C.QPointF(23*vx*sign,-23*vy*sign);tip=origin+d
            p.setPen(G.QPen(G.QColor(color),2));p.drawLine(origin,tip)
            if abs(vx)+abs(vy)>.23:
                ang=math.atan2(d.y(),d.x())
                for delta in (-.55,.55):
                    p.drawLine(tip,tip-C.QPointF(6*math.cos(ang+delta),6*math.sin(ang+delta)))
        p.setBrush(G.QColor('#f0e8f2'));p.setPen(Qt.NoPen);p.drawEllipse(origin,2,2)

    def clear_notice(self):
        self.notice=None;self.update()

    def show_notice(self,pos,world,message):
        self.notice=(pos,world,message)
        self.setAccessibleDescription(message)
        self.notice_timer.start(1900);self.update()

    def draw_notice(self,p,cam):
        pos,world,message=self.notice
        cx,cy=pos.x(),pos.y()
        if world is not None:
            dx,dy,_=cam.axes@(world-cam.center)
            cx=self.width()/2+dx*self.height()/cam.height
            cy=self.height()/2-dy*self.height()/cam.height
        if not self.rect().contains(round(cx),round(cy)):return
        p.setBrush(Qt.NoBrush)
        center=C.QPointF(cx,cy)
        for color,width in (('#15121e',3.5),('#f5eed6',1.4)):
            p.setPen(G.QPen(G.QColor(color),width))
            p.drawEllipse(center,9,9)
        p.setFont(G.QFont('Segoe UI',9))
        width=p.fontMetrics().horizontalAdvance(message)+16
        x=max(4,min(cx+14,self.width()-width-4));y=max(4,min(cy-31,self.height()-27))
        box=C.QRectF(x,y,width,24)
        p.setPen(Qt.NoPen);p.setBrush(G.QColor(25,23,34,235));p.drawRoundedRect(box,5,5)
        p.setPen(G.QColor('#faf4e4'));p.drawText(box,Qt.AlignCenter,message)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self.owner,'resize_timer'):self.owner.resize_timer.start()

    def mousePressEvent(self,e):
        self.setFocus();self.last=e.pos();self.down=e.pos();self.button=e.button()
        self.dragged=False;self.press_view=self.painted

    def mouseReleaseEvent(self,e):
        if self.dragged:
            self.owner.end_navigation()
        elif self.button==e.button()==Qt.LeftButton and not e.modifiers()&Qt.ShiftModifier:
            self.select_at(e.pos(),self.press_view)
        self.last=None;self.button=None;self.setCursor(Qt.OpenHandCursor)
        self.down=None;self.press_view=None;self.dragged=False

    def mouseMoveEvent(self,e):
        if self.last is None:return
        if not self.dragged:
            if (e.pos()-self.down).manhattanLength()<Q.QApplication.startDragDistance():return
            self.dragged=True;self.recent_click=None;self.setCursor(Qt.ClosedHandCursor)
        delta=e.pos()-self.last;self.last=e.pos()
        if self.button in (Qt.RightButton,Qt.MiddleButton) or e.modifiers()&Qt.ShiftModifier:
            cam=self.owner.camera
            cam.center+=(-delta.x()*cam.axes[0]+delta.y()*cam.axes[1])*cam.height/self.height()
            self.owner.pivot=None
        elif self.button==Qt.LeftButton:
            self.owner.orbit(-delta.x()*.0065,-delta.y()*.0065)
        self.owner.navigate()

    def wheelEvent(self,e):
        cam=self.owner.camera;old=cam.height
        new=float(np.clip(old*math.exp(-e.angleDelta().y()*.00155),*self.owner.zoom_limits))
        pos=e.pos()
        if new<ZOOM_START_MM<=old and self.owner.ready and self.owner.look=='studio' and cam.slab:
            offset=self.owner.display_source.focus_depth(cam,self.width(),self.height(),self.owner.display_local,
                                               pos.x(),pos.y(),self.owner.worker.renderer.support)
            if offset is not None:cam.center+=offset*cam.axes[2]
        v=(pos.x()-self.width()/2)*cam.axes[0]-(pos.y()-self.height()/2)*cam.axes[1]
        cam.center+=v*(old-new)/self.height();cam.height=new
        self.recent_click=None
        self.owner.navigate();self.owner.wheel_timer.start();e.accept()

    def mouseDoubleClickEvent(self,e):
        if e.button()!=Qt.LeftButton:return
        self.select_at(e.pos(),self.painted,double=True)
        # Windows follows this event with a release from the second press.
        self.button=None;self.last=None;self.down=None;self.press_view=None
        e.accept()

    def select_at(self,pos,snapshot,double=False):
        if snapshot is None:
            self.show_notice(pos,None,'Loading measured tracks');return
        image,shown,frame,look,preview,logical_w,logical_h,source_data,colour,heads=snapshot
        window=self.owner;now=time.monotonic()
        if source_data is not window.display_source:
            self.show_notice(pos,None,'The acquisition changed. Click a bubble in this frame.');return
        recent=self.recent_click
        if (double and recent and now-recent[0]<=Q.QApplication.doubleClickInterval()/1000.
                and (pos-recent[1]).manhattanLength()<Q.QApplication.startDragDistance()):
            picked,frame=recent[2:]
        else:
            w,h=image.width(),image.height()
            bits=image.constBits();bits.setsize(image.byteCount())
            rgb=np.frombuffer(bits,'u1').reshape(h,image.bytesPerLine())[:,:w*3].reshape(h,w,3)
            table=window.worker.renderer.support
            picked=pick_displayed(source_data,shown,frame,rgb,(pos.x()+.5)*w/logical_w,
                                  (pos.y()+.5)*h/logical_h,12*w/logical_w,look,table,preview,colour,heads)
        self.recent_click=(now,pos,picked,frame)
        if picked is None:
            self.show_notice(pos,None,'No bubble at this point');return
        world,source=picked
        cam=window.camera
        window.pivot=world
        if double and cam.height>=ZOOM_START_MM:
            cam.center=world.copy();cam.height=(max(window.zoom_limits[0],min(window.data.meta['reference']['width'],cam.height*.58)) if window.selected else max(.65,min(2.2,cam.height*.58)))
            cam.slab=window.slab_depth;window.slab.setChecked(True)
        else:
            cam.center+=float((world-cam.center)@cam.axes[2])*cam.axes[2]
        self.show_notice(pos,world,'Focused on current bubble' if source==frame else 'Focused on trail position')
        window.camera_changed()


def label(text,kind=None):
    item=Q.QLabel(text)
    if kind:item.setObjectName(kind)
    return item


class Window(Q.QMainWindow):
    def __init__(self,receipt=None,closeup=False,ordered=True,look='studio',colour='direction',scene_dir=None,rate=.10,on_choose=None,view_mode=None):
        super().__init__();self.receipt=receipt;self.receipt_phase=0;self.first_paint=0.;self.paints=0
        self.data=Dataset(scene_dir)
        self.sequence=AcquisitionSequence(self.data)
        self.selected='selection_key' in self.data.meta
        self.subject='Microbubble tracks' if self.selected else 'Rat brain'
        self.slab_depth=self.data.meta['reference']['half_depth']
        field=self.data.home('side').height
        self.zoom_limits=(max(self.data.min_field*.25,field/200.),field*4) if self.selected else (.27,37.)
        inputs=self.data.meta.get('inputs',[])
        self.track_clock=any(row['kind']=='tracks' for row in inputs)
        self.mixed_clock=not np.allclose(self.sequence.rates,self.sequence.hz)
        self.ordered=ordered;self.last_block=1
        self.mode=view_mode or ('detail' if closeup or not ordered else 'side');self.camera=self.data.home(self.mode)
        if closeup and not self.selected:self.camera.height=INSPECTION_HEIGHT_MM
        self.frame=1 if ordered else min(121,self.sequence.per_file)
        self.phase=0.;self.display_phase=0.;self.display_heads=None
        self.display_camera=None;self.display_frame=self.frame;self.display_local=self.frame
        self.display_block=0;self.display_source=self.data
        self.playing=True;self.ready=False;self.closed=False;self.rate=rate
        self.look=look;self.display_look=None;self.light='left';self.display_light=None
        self.colour=colour;self.display_colour=None
        self.navigating=False;self.display_preview=False;self.pivot=None
        self.epoch=0;self.touched=closeup;self.frame_anchor=self.frame;self.time_anchor=0.
        self.resize(1280,790);self.setMinimumSize(790,520)
        base=Q.QWidget();self.setCentralWidget(base)
        root=Q.QVBoxLayout(base);root.setContentsMargins(20,15,20,13);root.setSpacing(12)
        header=Q.QHBoxLayout();root.addLayout(header)
        self.heading=label(self.subject+' · '+COLOUR_NAMES[colour],'title')
        identity=Q.QVBoxLayout()
        identity.setSpacing(1)
        identity.addWidget(self.heading)
        identity.addWidget(label('Timestamped tracks · Interpolated playback' if self.track_clock else 'Measured tracks · Interpolated playback','sub'))
        header.addLayout(identity);header.addStretch()
        if on_choose is not None:
            self.select_mat=Q.QPushButton('MAT files…')
            self.select_mat.setAccessibleName('Select MAT files')
            self.select_mat.clicked.connect(lambda:on_choose(self))
            header.addWidget(self.select_mat)
        header.addWidget(label('Timeline','sub'))
        self.timeline=Q.QComboBox();self.timeline.setAccessibleName('Playback timeline')
        self.timeline.addItem('File order',True);self.timeline.addItem('Frame overlay',False)
        self.timeline.setCurrentIndex(0 if ordered else 1)
        self.timeline.setToolTip('File order plays each acquisition in turn. Frame overlay aligns matching frame numbers across acquisitions.')
        self.timeline.currentIndexChanged.connect(self.change_timeline);header.addWidget(self.timeline)
        self.device=label('','sub');header.addWidget(self.device)
        self.fullscreen=Q.QPushButton('Full screen');self.fullscreen.setToolTip('F11');header.addWidget(self.fullscreen)
        self.fullscreen.clicked.connect(self.toggle_fullscreen)
        body=Q.QHBoxLayout();body.setSpacing(13);root.addLayout(body,1)
        self.canvas=Canvas(self);body.addWidget(self.canvas,1)
        panel=Q.QFrame();panel.setObjectName('panel');panel.setFixedWidth(256);body.addWidget(panel)
        side=Q.QVBoxLayout(panel);side.setContentsMargins(16,17,16,16);side.setSpacing(9)
        side.addWidget(label('View','section'));self.views={}
        for mode,name in MODES.items():
            b=Q.QPushButton(name.replace('Whole brain','Full view') if self.selected else name);b.setCheckable(True);b.setChecked(mode==self.mode)
            b.clicked.connect(lambda checked,k=mode:self.home(k));side.addWidget(b);self.views[mode]=b
        side.addSpacing(5)
        appearance=Q.QHBoxLayout();appearance.addWidget(label('Style','section'))
        self.appearance=Q.QComboBox()
        self.appearance.setAccessibleName('Rendering style')
        self.appearance.addItem('Side lighting','studio')
        self.appearance.addItem('Microbubble close-up','beads')
        self.appearance.addItem('Vessel focus','clean')
        self.appearance.addItem('Crisp','clear');self.appearance.addItem('Original soft light','soft')
        self.appearance.setCurrentIndex(self.appearance.findData(self.look))
        self.appearance.setToolTip('Microbubble close-up shows current positions as matte particles. Dimmer particles mark recent positions. Pause to compare styles on the same frame.')
        self.appearance.currentIndexChanged.connect(self.change_look)
        appearance.addWidget(self.appearance,1);side.addLayout(appearance)
        self.lamp=Q.QPushButton('Key light · upper left');self.lamp.setAccessibleName('Switch key light direction')
        self.lamp.setToolTip('Switch the key light between the upper left and upper right. Pause to compare shadows and occlusion on the same frame.')
        self.lamp.clicked.connect(self.change_light);side.addWidget(self.lamp)
        self.lamp.setVisible(self.look=='studio')
        self.add_colour_controls(side)
        side.addSpacing(11)
        self.slab=Q.QPushButton('Depth slice');self.slab.setCheckable(True)
        self.slab.setChecked(bool(self.camera.slab))
        self.slab.setToolTip(f'Show positions within {self.slab_depth:.3g} mm on either side of the focus.')
        self.slab.clicked.connect(self.toggle_slab);side.addWidget(self.slab)
        from render_orbit import export_orbit
        movie = Q.QPushButton('Export orbit video…')
        movie.setToolTip('7 s orbit, 7 s zoom, 1 s still. Click a bubble to choose the close-up target.')
        movie.clicked.connect(lambda: export_orbit(self))
        side.addWidget(movie)
        side.addStretch();side.addWidget(label('Bubbles in view','section'))
        self.heads=label('…','readout');side.addWidget(self.heads)
        self.heads.setToolTip('Counts visible track positions at the displayed time, including dim bubbles. Timestamped tracks may be sampled on a display clock.')
        self.file_picker=Q.QComboBox();self.file_picker.setAccessibleName('Jump to acquisition file')
        for block,name in enumerate(self.sequence.names,1):
            self.file_picker.addItem(f'{block:03d} / {len(self.sequence.names)}')
            self.file_picker.setItemData(block-1,name,Qt.ToolTipRole)
        file_row=Q.QHBoxLayout();self.file_label=label('File','section');file_row.addWidget(self.file_label)
        file_row.addWidget(self.file_picker,1);side.addLayout(file_row)
        self.file_picker.activated[int].connect(self.jump_file)
        self.source_note=label('','help');side.addWidget(self.source_note)
        transport=Q.QHBoxLayout();transport.setSpacing(8);root.addLayout(transport)
        self.play=Q.QPushButton('Pause');self.play.setObjectName('play');self.play.setMinimumWidth(63)
        self.play.clicked.connect(self.toggle_play);transport.addWidget(self.play)
        self.back=Q.QPushButton('‹');self.next=Q.QPushButton('›')
        for b,d in ((self.back,-1),(self.next,1)):
            b.setFixedWidth(35);b.setToolTip('Previous frame' if d<0 else 'Next frame')
            b.clicked.connect(lambda checked,delta=d:self.step(delta));transport.addWidget(b)
        self.scrub=Q.QSlider(Qt.Horizontal);self.scrub.setRange(1,self.frame_limit);self.scrub.setValue(self.frame)
        self.scrub.sliderPressed.connect(lambda:self.set_playing(False))
        self.scrub.valueChanged.connect(self.seek);transport.addWidget(self.scrub,1)
        self.clock=label('');transport.addWidget(self.clock)
        self.speed=Q.QComboBox()
        for value in PLAYBACK_RATES:
            self.speed.addItem(f'{value:.3f}×' if value==.025 else f'{value:.2f}×',value)
        self.speed.setCurrentIndex(self.speed.findData(rate))
        self.speed.setToolTip('Slow playback interpolates consecutive positions. Pause or use the arrow keys to step through the file timeline.')
        self.speed.currentIndexChanged.connect(self.change_rate);transport.addWidget(self.speed)
        calibration='Scale assumes 9 µm per native unit.'
        if self.selected:
            choices=set()
            for row in inputs:
                if row['unit_um'] is None:choices.add('track coordinates in mm')
                else:
                    units=row['unit_um']
                    txt=(format(units[0],'g') if min(units)==max(units) else ' × '.join(format(x,'g') for x in units))
                    choices.add(txt+' µm / unit ('+row['space_source']+')')
            calibration='Scale: '+('per-file calibration in mm' if len(choices)>2 else ' · '.join(sorted(choices)))
        help_text=label('Click a bubble to focus  ·  Drag to rotate  ·  Scroll to zoom  ·  Shift+drag to pan  ·  Space to play/pause      * '+calibration,'help')
        help_text.setWordWrap(True)
        if self.track_clock:
            help_text.setToolTip('Physical tracks use the timestamps stored in each trajectory. A shared acquisition start is unknown unless supplied by the data. Off-grid tracks are interpolated onto their file display clock.')
        root.addWidget(help_text)
        self.resize_timer=C.QTimer(self);self.resize_timer.setSingleShot(True);self.resize_timer.setInterval(80)
        self.resize_timer.timeout.connect(self.resized)
        self.wheel_timer=C.QTimer(self);self.wheel_timer.setSingleShot(True);self.wheel_timer.setInterval(100)
        self.wheel_timer.timeout.connect(self.wheel_settled)
        self.timer=C.QTimer(self);self.timer.setTimerType(Qt.PreciseTimer);self.timer.setInterval(6)
        self.timer.timeout.connect(self.tick)
        self.update_time_controls()
        self.show_time(self.frame,1 if ordered else 0,self.frame)
        self.worker=Worker(self.sequence);self.worker.signals.done.connect(self.present);self.worker.signals.error.connect(self.failed)
        self.worker.start()
        for key,action in [('Space',self.toggle_play),('Left',lambda:self.step(-1)),('Right',lambda:self.step(1)),
                           ('F11',self.toggle_fullscreen),('R',lambda:self.home(self.mode)),
                           ('Escape',lambda:self.showNormal() if self.isFullScreen() else None)]:
            shortcut=Q.QShortcut(G.QKeySequence(key),self);shortcut.activated.connect(action)
        C.QTimer.singleShot(0,self.resized)

    def add_colour_controls(self,side):
        row=Q.QHBoxLayout();row.addWidget(label('Colour','section'))
        self.colour_picker=Q.QComboBox();self.colour_picker.setAccessibleName('Microbubble colour mode')
        for value,name in COLOUR_NAMES.items():self.colour_picker.addItem(name,value)
        self.colour_picker.setCurrentIndex(self.colour_picker.findData(self.colour))
        self.colour_picker.setToolTip('Pause to compare flow direction and track speed on the same frame.')
        row.addWidget(self.colour_picker,1);side.addLayout(row)
        self.legend=Q.QStackedWidget()
        self.legend.setSizePolicy(Q.QSizePolicy.Preferred,Q.QSizePolicy.Maximum)
        side.addWidget(self.legend)
        direction,speed=Q.QWidget(),Q.QWidget()
        for page in (direction,speed):
            page.setObjectName('clear');layout=Q.QVBoxLayout(page)
            layout.setContentsMargins(0,2,0,0);layout.setSpacing(3)
            self.legend.addWidget(page)
        for text,color in [('●   Gold · Along the reference axis','#ffcf62'),('●   Blue · Against the reference axis','#64d6ff'),('●   Lilac · Direction uncertain','#bea5c7')]:
            item=label(text);item.setStyleSheet('color:'+color+';');direction.layout().addWidget(item)
        speed.layout().addWidget(label('Median track speed (mm/s*)','section'))
        bar=Q.QFrame();bar.setFixedHeight(8)
        stops=', '.join(f'stop:{v/STOPS[-1]:g} rgb({r},{g},{b})' for v,(r,g,b) in zip(STOPS,COLOURS))
        bar.setStyleSheet('background:qlineargradient(x1:0,y1:0,x2:1,y2:0,'+stops+');border-radius:3px;')
        speed.layout().addWidget(bar)
        ticks=Q.QHBoxLayout()
        for i,text in enumerate(('0','20','40+')):
            if i:ticks.addStretch()
            ticks.addWidget(label(text,'help'))
        speed.layout().addLayout(ticks)
        missing=label('●   Grey · Speed unknown','help')
        missing.setStyleSheet('color:rgb(%d,%d,%d);'%tuple(UNKNOWN))
        speed.layout().addWidget(missing)
        speed.setToolTip('Each track is coloured by its median speed between consecutive 3D positions. A single-frame track has no speed estimate and appears grey.')
        self.show_colour(self.colour)
        self.colour_picker.currentIndexChanged.connect(self.change_colour)

    def show_colour(self,colour):
        self.legend.setCurrentIndex(self.colour_picker.findData(colour))
        self.heading.setText(self.subject+' · '+COLOUR_NAMES[colour])
        self.views['detail'].setText('Branch close-up' if colour=='speed' else MODES['detail'])

    def change_colour(self,index):
        self.colour=self.colour_picker.itemData(index)
        if self.playing and self.ready and bool(self.display_block)==self.ordered:
            self.frame,self.phase=self.display_frame,self.display_phase
        self.canvas.recent_click=None;self.canvas.clear_notice()
        self.anchor();self.epoch+=1;self.request()

    @property
    def frame_limit(self):
        return self.sequence.total if self.ordered else self.sequence.per_file

    def update_time_controls(self):
        self.file_label.setVisible(self.ordered);self.file_picker.setVisible(self.ordered)
        self.scrub.setAccessibleName('Frame across all acquisitions' if self.ordered else 'Frame within an acquisition')
        note=('Playback time sums the selected file durations and excludes unknown gaps between files.'
              if self.ordered else 'Overlay all acquisitions at the same within-file frame.')
        if self.track_clock: note+=' Timestamp tracks follow their stored time origins; a common acquisition start is not established.'
        if not self.ordered and self.mixed_clock: note+=' The display advances at the first file’s rate; matching frame numbers may correspond to different times.'
        self.clock.setToolTip(note);self.scrub.setToolTip(note)
        self.setWindowTitle(self.heading.text()+' | Click to focus · '+self.timeline.currentText()+' · '+self.appearance.currentText())

    def show_time(self,position,block,local,phase=0.):
        per_file=self.sequence.lengths[block-1] if block else self.sequence.per_file
        elapsed=self.sequence.clock(position,phase,bool(block))
        if block:
            if self.file_picker.currentIndex()!=block-1:self.file_picker.setCurrentIndex(block-1)
            name=self.sequence.names[block-1]
            self.file_picker.setToolTip(name)
            stamp=file_clock(name)
            caption=f'Filename time {stamp}' if stamp!=name else name
            self.source_note.setText(f'Frame {local:03d} / {per_file} in file'+(f'\n{caption}' if caption else ''))
            self.clock.setText(f'Frame {position:,} / {self.sequence.total:,}   ·   Playback {elapsed:.4f} s')
        else:
            self.source_note.setText(f'{len(self.sequence.names)} acquisitions\nOverlaid by frame number')
            suffix='mixed frame intervals' if self.mixed_clock else f'{elapsed*1000:.1f} ms'
            self.clock.setText(f'Frame {local:03d} / {per_file}   ·   {suffix}')

    def change_timeline(self,index):
        ordered=self.timeline.itemData(index)
        if ordered==self.ordered:return
        if self.playing and self.ready and bool(self.display_block)==self.ordered:
            current,self.phase=self.display_frame,self.display_phase
        else:current=self.frame
        block,local=self.sequence.locate(current,self.ordered)
        if block:self.last_block=block
        self.ordered=ordered
        self.frame=self.sequence.position(self.last_block,local) if ordered else local
        self.phase=0.
        self.scrub.blockSignals(True)
        self.scrub.setRange(1,self.frame_limit);self.scrub.setValue(self.frame)
        self.scrub.blockSignals(False)
        self.canvas.clear_notice();self.canvas.recent_click=None;self.pivot=None
        self.update_time_controls()
        self.anchor();self.epoch+=1;self.request()

    def jump_file(self,index):
        if self.ordered:self.seek(self.sequence.position(index+1,1))

    def request(self):
        if self.closed:return
        width,height=max(1,self.canvas.width()),max(1,self.canvas.height())
        target=1280 if self.playing else 1920
        if self.look in ('studio','beads'):
            target=1920 if self.playing else 2560
        if self.look=='studio' and self.camera.height<ZOOM_START_MM:
            target=2560 if self.playing else 3840
        if self.navigating:
            target=min(target,1536 if self.camera.height<3. else 1280)
        scale=min(self.canvas.devicePixelRatioF(),target/max(width,height))
        rw=max(1,round(width*scale));rh=max(1,round(height*scale))
        self.worker.submit((self.epoch,self.camera.copy(),self.frame,rw,rh,self.look,self.light,self.navigating,
                            self.ordered,self.colour,self.phase))

    def resized(self):
        if not self.touched:self.camera=self.data.home(self.mode,self.canvas.width()/max(1,self.canvas.height()))
        self.epoch+=1;self.request()

    def home(self,mode):
        self.mode=mode;self.touched=False;self.pivot=None;self.navigating=False;self.wheel_timer.stop()
        self.canvas.recent_click=None;self.canvas.clear_notice()
        self.camera=self.data.home(mode,self.canvas.width()/max(1,self.canvas.height()))
        for k,b in self.views.items():b.setChecked(k==mode)
        self.slab.setChecked(bool(self.camera.slab));self.epoch+=1;self.request()

    def camera_changed(self):
        self.wheel_timer.stop();self.navigating=False
        self.touched=True;self.epoch+=1;self.request()

    def orbit(self,yaw,pitch):
        cam=self.camera
        if self.pivot is not None:offset=cam.axes@(self.pivot-cam.center)
        cam.orbit(yaw,pitch)
        if self.pivot is not None:cam.center=self.pivot-offset@cam.axes

    def navigate(self):
        # All poses in one gesture can be presented in order. The worker keeps
        # only the most recent pending pose while an image is in flight.
        if not self.navigating:
            self.navigating=True;self.epoch+=1
        self.touched=True;self.request()

    def wheel_settled(self):
        if not self.canvas.dragged:self.end_navigation()

    def end_navigation(self):
        if self.navigating:self.camera_changed()

    def toggle_slab(self,checked):
        self.camera.slab=self.slab_depth if checked else 0.
        self.camera_changed()

    def change_look(self,index):
        self.look=self.appearance.itemData(index)
        self.lamp.setVisible(self.look=='studio')
        if self.playing and self.ready and bool(self.display_block)==self.ordered:
            self.frame,self.phase=self.display_frame,self.display_phase
            self.anchor()
        self.update_time_controls()
        self.epoch+=1;self.request()

    def change_light(self):
        self.light='right' if self.light=='left' else 'left'
        self.lamp.setText('Key light · upper right' if self.light=='right' else 'Key light · upper left')
        self.epoch+=1;self.request()

    def toggle_fullscreen(self):
        if self.isFullScreen():self.showNormal()
        else:self.showFullScreen()
        self.fullscreen.setText('Exit full screen' if self.isFullScreen() else 'Full screen')

    def anchor(self):
        self.frame_anchor=self.sequence.clock(self.frame,self.phase,self.ordered);self.time_anchor=time.perf_counter()
        self.substeps=max(2,round(60*self.sequence.interval(self.frame,self.ordered)[0]/self.rate)) if self.rate<=.10 else 1
        self.next_source_due=self.time_anchor+self.sample_interval()

    def sample_interval(self):
        if self.rate>.10:return 1/60.
        interval,boundary=self.sequence.interval(self.frame,self.ordered)
        self.substeps=max(2,round(60*interval/self.rate))
        return interval/(self.rate*(1 if boundary else self.substeps))

    def set_playing(self,on):
        if self.playing==on:return
        self.playing=on
        if not on:
            if self.ready and bool(self.display_block)==self.ordered:
                self.frame=self.display_frame+int(self.display_phase>=.5)
            self.phase=0.
        if on and self.ordered and self.frame==self.frame_limit:self.frame=1
        self.anchor();self.play.setText('Pause' if on else 'Play')
        self.epoch+=1;self.request()

    def toggle_play(self):
        self.set_playing(not self.playing)

    def seek(self,frame):
        self.set_playing(False);self.frame=max(1,min(self.frame_limit,frame));self.phase=0.
        self.epoch+=1;self.anchor();self.request()

    def step(self,delta):
        self.set_playing(False);self.seek(self.frame+delta)

    def change_rate(self,index):
        if self.playing and self.ready and bool(self.display_block)==self.ordered:
            self.frame,self.phase=self.display_frame,self.display_phase
        self.rate=self.speed.itemData(index);self.anchor()
        self.epoch+=1;self.request()

    def tick(self):
        if not self.playing or not self.ready:return
        if self.display_colour!=self.colour:return
        if self.ordered and self.display_block and self.display_frame==self.frame==self.frame_limit:
            self.set_playing(False);return
        now=time.perf_counter()
        if now<self.next_source_due:return
        if self.rate<=.10:
            # Under load, finish each intermediate image before advancing.
            if (self.display_look!=self.look or self.display_frame!=self.frame
                    or self.display_phase!=self.phase or bool(self.display_block)!=self.ordered):return
            step=math.floor(self.phase*self.substeps+1.e-8)+1
            if step>=self.substeps or self.sequence.interval(self.frame,self.ordered)[1]:
                self.frame=self.frame%self.frame_limit+1
                self.phase=0.
            else:self.phase=step/self.substeps
        else:
            target=self.frame_anchor+(now-self.time_anchor)*self.rate
            position=self.sequence.from_seconds(target,self.ordered)
            self.frame=int(position)
            self.phase=0. if self.sequence.interval(self.frame,self.ordered)[1] else position-self.frame
        self.next_source_due=max(now,self.next_source_due+self.sample_interval())
        self.request()

    def present(self,result):
        if self.closed:return
        epoch,cam,f,n,img,look,light,device,backend,preview,source,colour,phase,heads,block,local=result
        if epoch!=self.epoch:return
        if colour!=self.display_colour:
            self.display_colour=colour;self.show_colour(colour);self.update_time_controls()
            if self.ready and self.playing:self.anchor()
        if block!=self.display_block:
            self.canvas.clear_notice();self.canvas.recent_click=None
        self.display_block=block;self.display_local=local;self.display_source=source
        self.display_phase=phase;self.display_heads=heads
        if block:self.last_block=block
        self.display_camera=cam;self.display_frame=f;self.display_look=look;self.canvas.image=img;self.canvas.update()
        self.display_light=light;self.display_preview=preview
        device_text=('GPU · ' if backend=='gpu' else '')+device
        device_width=max(60,min(300,self.width()-700))
        self.device.setText(self.device.fontMetrics().elidedText(device_text,Qt.ElideRight,device_width))
        self.lamp.setEnabled(backend in ('gpu','warp'))
        error={'soft':self.worker.renderer.soft_error,'studio':self.worker.renderer.lighting_error,
               'beads':self.worker.renderer.bead_error,'clean':self.worker.renderer.layer_error,
               'clear':self.worker.renderer.layer_error}.get(look)
        self.device.setToolTip(error or device)
        self.scrub.blockSignals(True);self.scrub.setValue(f);self.scrub.blockSignals(False)
        self.show_time(f,block,local,phase)
        self.heads.setText(f'{n:,}')
        if not self.ready:
            self.ready=True;self.anchor();self.timer.start()
        self.paints+=1
        if self.paints==1:self.first_paint=time.perf_counter()
        elapsed=time.perf_counter()-self.first_paint
        if self.receipt and self.receipt_phase<3 and elapsed>=(0,1.5,12. if self.ordered else 8.)[self.receipt_phase] and self.isVisible():
            handle=self.windowHandle()
            if handle and handle.isExposed():
                stage=self.receipt.with_suffix('.pending.json')
                stage.write_text(json.dumps(dict(pid=os.getpid(),title=self.windowTitle(),frame=f,
                    timeline='file_order' if block else 'overlay',total_frames=self.frame_limit,
                    file_number=block,filename=self.sequence.names[block-1] if block else None,
                    within_file_frame=local,interpolation_fraction=phase,time_s=self.sequence.clock(f,phase,bool(block)),
                    visible_heads=n,blocks=self.data.meta['blocks'],full_data=self.data.meta['heads'],
                    presented=self.paints,elapsed=elapsed,playing=self.playing,visible=True,
                    look=look,colour=colour,light=light,render_backend=backend,device=device,view=self.mode,
                    field_height_mm=cam.height,center=cam.center.tolist(),half_depth_mm=cam.slab,
                    render_pixels=[img.width(),img.height()])),encoding='utf-8')
                stage.replace(self.receipt);self.receipt_phase+=1

    def failed(self,message):
        self.timer.stop();self.playing=False;self.play.setDisabled(True)
        Q.QMessageBox.critical(self,'3D Microbubble Viewer',message)

    def closeEvent(self,event):
        self.closed=True;self.timer.stop();self.worker.stop();self.worker.join(timeout=8)
        super().closeEvent(event)


def application():
    Q.QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    C.QLocale.setDefault(C.QLocale(C.QLocale.English,C.QLocale.UnitedKingdom))
    app=Q.QApplication.instance() or Q.QApplication(sys.argv[:1])
    app.setApplicationName('3D Microbubble Viewer')
    fonts=G.QFontDatabase()
    if 'Segoe UI' not in fonts.families():
        font_dir=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
        for name in ('segoeui.ttf','segoeuib.ttf'):
            G.QFontDatabase.addApplicationFont(str(font_dir/name))
    app.setFont(G.QFont('Segoe UI',10));app.setStyle('Fusion');app.setStyleSheet(STYLES)
    return app


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--ready-file',type=Path)
    parser.add_argument('--closeup',action='store_true',help='Open the gold/blue branch at the inspection magnification.')
    parser.add_argument('--overlay',action='store_true',help='Overlay the acquisitions by within-file frame.')
    parser.add_argument('--look',choices=['studio','beads','clean','clear','soft'],default='studio')
    parser.add_argument('--colour',choices=COLOUR_NAMES,default='direction')
    parser.add_argument('--rate',choices=PLAYBACK_RATES,type=float,default=.10,help='Initial playback speed.')
    args=parser.parse_args();app=application()
    try:
        window=Window(args.ready_file,args.closeup,ordered=not args.overlay,look=args.look,colour=args.colour,rate=args.rate)
        window.show();sys.exit(app.exec_())
    except Exception:
        Q.QMessageBox.critical(None,'Rat Brain Microbubble Viewer',traceback.format_exc());sys.exit(1)
