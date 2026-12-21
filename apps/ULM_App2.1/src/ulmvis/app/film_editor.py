"""Preview and export a camera path using the recording already open in the viewer."""
from dataclasses import replace
from datetime import datetime
import logging
import math
import time
from pathlib import Path

from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from ulmvis.measured import film
from ulmvis.measured.rat_playback import RATES
from ulmvis.measured.styles import COLOURS, LOOKS
from .palette_progress import BranchColours
from .quick_guide import APP_VERSION, GuideButton, Step
from .film_encode import encode
from .film_scene import Plan, starting_frame
from .film_widgets import Q, STYLE, Combo, Screen, Track, label, button, hrow, frame, line, integer, seconds, glyph
from .tour_search import AUTO, automatic, options, select

TITLES={"fixed":"Fixed view","orbit":"Orbit","move":"Move between views","auto":"Auto tour"}
HINTS={
    "fixed":"Drag to rotate, Shift-drag to pan and scroll to zoom. Choose Save view to use this angle in another shot.",
    "orbit":"Rotate around one view. A negative angle reverses the turn.",
    "move":"Glide between two views. Set how long to hold each view and how long the move takes.",
    "auto":"End on a clear branch when possible. Otherwise use a continuous vessel segment.",
}
CUSTOM="Adjusted view"


def field(title,widget):
    row=hrow()
    txt=label(title,"hint")
    txt.setFixedWidth(84)
    row.addWidget(txt)
    row.addWidget(widget,1)
    return row


class Motion(W.QWidget):
    changed=C.Signal()
    def __init__(self,mode,scene):
        super().__init__()
        self.mode=mode
        col=W.QVBoxLayout(self)
        col.setContentsMargins(0,0,0,0)
        col.setSpacing(10)
        hint=label(HINTS[mode],"hint",True)
        hint.setMinimumHeight(37)
        col.addWidget(hint)
        options=[(k,k) for k in scene.views]
        close="Gold/blue close-up"
        start="Current view"
        self.first=Combo(options,start)
        self.last=Combo(([("Auto · Branch or vessel",AUTO)] if mode=="auto" else [])+options,
                        AUTO if mode=="auto" else close)
        self.angle=integer(-720,720,60,"°")
        self.angle.setSingleStep(15)
        if mode!="auto":
            col.addLayout(field("From" if mode=="move" else "View",self.first))
        if mode in ("move","auto"):
            col.addLayout(field("To",self.last))
        if mode=="auto":
            self.result=label("","value",True)
            col.addWidget(self.result)
            self.next_target=button("Next target")
            self.next_target.setToolTip("Preview the next ranked location. The To list also includes manual views.")
            self.next_target.hide()
            col.addWidget(self.next_target)
        if mode=="orbit":
            col.addLayout(field("Angle",self.angle))
        self.first.currentIndexChanged.connect(self.changed)
        self.last.currentIndexChanged.connect(self.changed)
        self.angle.valueChanged.connect(self.changed)
        self.times=[]
        if mode in ("fixed","orbit"):
            self.times.append(seconds(.5,8.))
            col.addLayout(field("Duration",self.times[0]))
        else:
            row=hrow(9)
            labels=("Orbit","Move","End hold") if mode=="auto" else ("Start hold","Move","End hold")
            initial=(9.,4.,2.) if mode=="auto" else (1.,5.,2.)
            for i,(name,duration) in enumerate(zip(labels,initial)):
                cc=W.QVBoxLayout()
                cc.setSpacing(5)
                cc.addWidget(label(name,"hint"))
                box=seconds(.5 if name in ("Move","Orbit") else 0.,duration)
                cc.addWidget(box)
                self.times.append(box)
                row.addLayout(cc,1)
            col.addLayout(row)
        for box in self.times:
            box.valueChanged.connect(self.changed)
        col.addStretch(1)

    def add_view(self,name):
        for combo in (self.first,self.last):
            if combo.findData(name)<0:
                combo.addItem(name,name)


class FilmEditor(W.QDialog):
    def __init__(self,scene,parent):
        super().__init__(parent)
        self.scene=scene
        self.output_dir=parent.session
        self.setWindowFlag(Q.WindowType.WindowMaximizeButtonHint,True)
        self.setWindowTitle(f"ULMvis {APP_VERSION}   |   Export film   |   "+scene.name[:48])
        self.setMinimumSize(990,605)
        self.setStyleSheet(STYLE)
        self.t=0.
        self.mode="move"
        self.busy=False
        self.allowed=False
        self.choice_key=None
        self.options_ready=False
        self.poll=C.QTimer(self)
        self.poll.setInterval(100)
        self.poll.timeout.connect(self.check_search)
        self.exporting=False
        self.last_key=None
        self.current_pose=None
        self.closed=False
        self.buttons={}
        self.pages={}
        self.names=[]
        self.timer=C.QTimer(self)
        self.timer.setTimerType(Q.TimerType.PreciseTimer)
        self.timer.setInterval(12)
        self.timer.timeout.connect(self.tick)
        self.dirty=C.QTimer(self)
        self.dirty.setSingleShot(True)
        self.dirty.timeout.connect(self.draw)

        main=W.QVBoxLayout(self)
        main.setContentsMargins(22,18,22,15)
        main.setSpacing(14)
        top=hrow(14)
        top.addWidget(label("ULMvis","brand"))
        top.addWidget(label(" / ","hint"))
        top.addWidget(label("Export film","title"))
        top.addWidget(label(scene.timeline,"badge"))
        top.addStretch()
        self.guide_button = GuideButton("film", self)
        top.addWidget(self.guide_button)
        top.addWidget(button("Close",self.reject))
        top.addWidget(button("Open exports",self.folder))
        self.export_button=button("Export MP4",self.export,"primary")
        self.export_button.setToolTip("Save this film as an MP4. You can cancel during rendering.")
        top.addWidget(self.export_button)
        main.addLayout(top)
        middle=hrow(16)
        main.addLayout(middle,1)
        left=W.QVBoxLayout()
        left.setSpacing(12)
        middle.addLayout(left,1)
        preview,col=frame(15,10)
        left.addWidget(preview,1)
        row=hrow(10)
        row.addWidget(label("Preview","section"))
        row.addStretch()
        row.addWidget(label("Style","hint"))
        self.style=Combo(LOOKS,parent.look)
        self.style.setFixedWidth(199)
        row.addWidget(self.style)
        row.addWidget(label("Colour","hint"))
        self.colour=Combo(COLOURS)
        self.colour.setFixedWidth(151)
        row.addWidget(self.colour)
        self.branch_box=BranchColours(self.colour,parent.color_mode)
        self.preview_controls=hrow(10)
        self.preview_controls.addLayout(row,1)
        self.preview_controls.addWidget(self.branch_box,0,Q.AlignmentFlag.AlignRight)
        col.addLayout(self.preview_controls)
        self.screen=Screen()
        self.screen.moved.connect(self.rotate)
        self.screen.zoomed.connect(self.zoom)
        self.screen.panned.connect(lambda x,y:self.adjust(px=x,py=y))
        col.addWidget(self.screen,1)

        row=hrow(8)
        self.play=button("Play",self.toggle,"primary")
        self.play.setMinimumWidth(87)
        self.play.setToolTip("Play or pause the preview")
        row.addWidget(self.play)
        self.begin=button("Start",lambda:self.seek(0.))
        self.end=button("End",lambda:self.seek(self.plan().length))
        row.addWidget(self.begin)
        row.addWidget(self.end)
        self.readout=label("","value")
        self.readout.setMinimumWidth(94)
        row.addWidget(self.readout)
        row.addStretch()
        self.source=label("","hint")
        self.source.setMinimumWidth(165 if scene.ordered else 115)
        self.source.setAlignment(Q.AlignmentFlag.AlignRight | Q.AlignmentFlag.AlignVCenter)
        row.addWidget(self.source)
        self.save_view=button("Save view…",self.save_camera)
        self.save_view.setToolTip("Add this camera to the view lists for this preview session only.")
        row.addWidget(self.save_view)
        col.addLayout(row)
        self.track=Track()
        self.track.seek.connect(self.seek)
        col.addWidget(self.track)

        output,ocol=frame(14,8)
        left.addWidget(output)
        row=hrow(10)
        row.addWidget(label("Video","section"))
        sizes = [size for _, size in film.RESOLUTIONS]
        self.size_box=Combo([(title,idx) for idx,(title,size) in enumerate(film.RESOLUTIONS)],sizes.index(film.SIZE))
        self.size_box.setMinimumWidth(93)
        self.fps=integer(*film.FPS_RANGE,film.FPS," fps")
        self.fps.setMinimumWidth(100)
        self.quality=integer(*film.QUALITY_RANGE,film.QUALITY)
        self.quality.setMinimumWidth(63)
        self.quality.setToolTip("Higher values preserve more detail. Quality 10 uses lossless H.264 and has limited player support.")
        self.quality.valueChanged.connect(self.warn)
        row.addWidget(self.size_box)
        row.addWidget(self.fps)
        row.addWidget(label("Quality","hint"))
        row.addWidget(self.quality)
        row.addStretch()
        self.ruler=W.QCheckBox("Scale bar")
        self.ruler.setChecked(parent.scale_box.isChecked())
        row.addWidget(self.ruler)
        ocol.addLayout(row)

        outer,right=frame(1,0)
        outer.setFixedWidth(357)
        middle.addWidget(outer)
        scroll=W.QScrollArea()
        self.scroll=scroll
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Q.ScrollBarPolicy.ScrollBarAlwaysOff)
        right.addWidget(scroll)
        controls=W.QWidget()
        scroll.setWidget(controls)
        side=W.QVBoxLayout(controls)
        side.setContentsMargins(17,15,17,14)
        side.setSpacing(12)
        side.addWidget(label("Camera path","section"))
        grid=W.QGridLayout()
        grid.setSpacing(8)
        self.group=W.QButtonGroup(self)
        for i,key in enumerate(TITLES):
            name="Move" if key=="move" else TITLES[key]
            b=button(name,lambda checked=False,m=key:self.choose(m))
            b.setIcon(glyph(key))
            b.setIconSize(C.QSize(22,22))
            b.setMinimumHeight(36)
            b.setCheckable(True)
            b.setToolTip(HINTS[key])
            self.group.addButton(b)
            self.buttons[key]=b
            grid.addWidget(b,i//2,i%2)
        side.addLayout(grid)
        self.stack=W.QStackedWidget()
        for key in TITLES:
            page=Motion(key,scene)
            self.pages[key]=page
            self.stack.addWidget(page)
        side.addWidget(self.stack)
        self.depth=W.QCheckBox("Show full depth")
        self.depth.setToolTip("Turn off the depth slice used by the close-up and automatic vessel views.")
        side.addWidget(self.depth)
        side.addWidget(line())
        side.addWidget(label("Bubble motion","section"))
        rates = [("Freeze bubbles", 0.)] + [(f"{rate:g}×", rate) for rate in RATES]
        self.speed=Combo(rates,film.DEFAULT_PLAYBACK_RATE)
        side.addLayout(field("Speed",self.speed))
        self.file=None
        if scene.ordered:
            n=len(scene.data.names)
            self.file=Combo([(f"{i+1} / {n}",i) for i in range(n)],scene.initial_file)
            side.addLayout(field("Start file",self.file))
            self.file.currentIndexChanged.connect(self.file_changed)
        limit=scene.local_frames(scene.initial_file)
        self.requested_start=film.DEFAULT_START_FRAME
        self.start=integer(1,limit,starting_frame(limit))
        self.start.setSuffix(f" / {limit}")
        self.start.setToolTip("The source frame shown at the start of the film. Choose Start under the preview to see it.")
        side.addLayout(field("Start frame",self.start))
        self.extent=label("","hint",True)
        self.extent.setMinimumHeight(34)
        side.addWidget(self.extent)
        side.addStretch()
        side.addWidget(line())
        self.output_summary=label("","value",True)
        side.addWidget(self.output_summary)
        layers=f"Vessels at {scene.opacity:.0%} opacity" if scene.vessels else "Bubbles only"
        self.run_note=label(f"{len(scene.data.names)} files  ·  {layers}","hint",True)
        side.addWidget(self.run_note)

        bottom=hrow()
        self.note=label(scene.issue or "Save view keeps a camera until you close this editor. For a permanent bookmark, save it in the viewer.","hint")
        self.note.setSizePolicy(W.QSizePolicy.Policy.Ignored,W.QSizePolicy.Policy.Preferred)
        bottom.addWidget(self.note,1)
        self.device=label(f"960 × 540 preview   ·   {scene.styles.device_label}","hint")
        bottom.addWidget(self.device)
        main.addLayout(bottom)

        for page in self.pages.values():
            page.changed.connect(self.edit)
        self.colour.currentIndexChanged.connect(self.change_colour)
        self.branch_box.toggled.connect(self.change_colour)
        for combo in (self.style,self.speed,self.size_box):
            combo.currentIndexChanged.connect(self.edit)
        self.start.valueChanged.connect(self.remember_start)
        for spin in (self.fps,self.start,self.quality):
            spin.valueChanged.connect(self.edit)
        self.ruler.toggled.connect(self.edit)
        self.depth.toggled.connect(self.edit)
        self.pages["auto"].last.setToolTip("Auto ranks candidates from this recording. Manual entries use a chosen preset or bookmark.")
        self.pages["auto"].last.currentIndexChanged.connect(self.destination_changed)
        self.pages["auto"].next_target.clicked.connect(self.next_target)
        self.choose("auto")
        settings=getattr(getattr(parent,"research",None),"film",None)
        if settings:
            from .session_state import restore_film
            restore_film(self,settings)
        for b in self.findChildren(W.QPushButton):
            b.setAutoDefault(False)
        screen=parent.screen().availableGeometry()
        self.resize(min(1430,screen.width()-46),min(930,screen.height()-65))
        self.move(screen.center()-self.rect().center())

    def resizeEvent(self,event):
        super().resizeEvent(event)
        # At narrow widths keep the switch directly below the colour menu.
        layout=W.QBoxLayout.Direction
        self.preview_controls.setDirection(layout.TopToBottom if event.size().width()<1160 else layout.LeftToRight)

    def plan(self):
        page=self.pages[self.mode]
        return Plan(mode=self.mode,first="Full view (side)" if self.mode=="auto" else page.first.currentData(),
                    last=page.last.currentData(),times=tuple(b.value() for b in page.times),
                    start_file=self.file.currentData() if self.file is not None else 0,
                    angle=page.angle.value(),start=self.start.value(),rate=self.speed.currentData(),
                    look=self.style.currentData(),colour=self.branch_box.mode(),ruler=self.ruler.isChecked(),
                    full_depth=self.depth.isChecked(),fps=self.fps.value(),quality=self.quality.value(),
                    size=film.RESOLUTIONS[self.size_box.currentData()][1])

    def guide_steps(self, mode):
        """Point at the controls that are visible for the selected camera path."""
        page = self.pages[mode]
        choices = {
            "auto": (page.last, "Check the ending",
                     "Auto tour opens on its last frame. It looks for a visible branch, then a continuous "
                     "vessel segment. Try <b>Next target</b> when available, or choose a manual view under "
                     "<b>To</b>. A suggested branch needs visual review."),
            "move": (page.last, "Choose two views",
                     "Select <b>From</b> and <b>To</b>. Set the time to hold each view and the time to move "
                     "between them. A saved camera works with any film style."),
            "fixed": (page.first, "Frame a still camera",
                      "Choose a view. Drag the preview to rotate, Shift-drag to pan and scroll to zoom. "
                      "The camera stays still while bubbles move. Set the duration below."),
            "orbit": (page.angle, "Set the turn",
                      "Pick a view, then set the angle and duration. Use a negative angle to reverse the "
                      "turn or 360° for one complete orbit."),
        }
        file_steps = ()
        if self.file is not None:
            file_steps = (Step(self.file, "Choose the first file",
                               "In <b>File order</b>, the start frame belongs to this file. Playback continues "
                               "into later files and holds the last frame at the end."),)
        return (
            Step(self.buttons[mode], "Choose a camera path",
                 "<b>Auto tour</b> turns and moves in. <b>Fixed view</b> holds the camera still. "
                 "<b>Orbit</b> rotates it. <b>Move</b> travels between views. You can switch paths during this guide."),
            Step(*choices[mode]),
            Step(self.colour, "Choose film colours",
                 "Choose <b>Flow direction</b> to show the <b>Branch colours</b> switch. "
                 "Tick it to group tracks by branch. Changes here apply to the preview and exported film only.",
                 placement="below"),
            Step(self.begin, "Preview from the start",
                 "Click <b>Start</b> for the first output frame or <b>End</b> for the last. "
                 "Press <b>Play</b> or drag the timeline. The number beside the preview shows the source frame.",
                 placement="above"),
            Step(self.save_view, "Reuse a camera",
                 "<b>Save view…</b> adds a camera to this editor until you close it. For a permanent view, "
                 "save a bookmark in the 3D viewer before opening the editor.", placement="above"),
            Step(self.speed, "Set bubble motion",
                 "At <b>0.025×</b>, one second of film covers 25 ms of recorded motion. "
                 "Choose <b>Freeze bubbles</b> to move the camera over a single instant."),
            *file_steps,
            Step(self.start, "Choose the first source frame",
                 "The default is <b>frame 50</b>, or the last available frame for a shorter recording. "
                 "In <b>Frame overlay</b>, the sequence loops when it reaches the end."),
            Step(self.fps, "Set the video frame rate",
                 "The default is <b>60 fps</b> at <b>1080p</b>. A 15 s tour contains 900 output frames. "
                 "Changing fps changes the number of frames in the video while keeping its duration.",
                 placement="above"),
            Step(self.quality, "Choose compression",
                 "<b>Quality 8</b> is the default. Higher values usually make larger files. "
                 "Some players cannot open lossless H.264 at <b>Quality 10</b>. Try 8 or 9 for sharing.",
                 placement="above"),
            Step(self.export_button, "Save the MP4",
                 "Choose <b>Export MP4</b> and a location. The progress window shows how many frames "
                 "have rendered. Choose <b>Cancel</b> to stop, or <b>Open exports</b> to find the finished film.",
                 placement="below"),
        )

    def choose(self,mode):
        self.mode=mode
        self.buttons[mode].setChecked(True)
        self.stack.setCurrentWidget(self.pages[mode])
        self.guide_button.set_steps(self.guide_steps(mode), intro=(
            Step(self.buttons[mode], "Choose how the camera moves",
                 "Use <b>Auto tour</b> for a guided close-up or <b>Fixed view</b> to keep your current angle."),
            Step(self.begin, "Preview the film",
                 "Choose <b>Start</b> and press <b>Play</b>. Drag the timeline to check the final close-up.",
                 placement="above"),
            Step(self.export_button, "Save your movie",
                 "Choose <b>Export MP4</b> and a folder. You can cancel while it renders. "
                 "Press <b>F1</b> for all film settings.", placement="below"),
        ))
        self.screen.editable=mode=="fixed"
        self.screen.setCursor(Q.CursorShape.OpenHandCursor if mode=="fixed" else Q.CursorShape.ArrowCursor)
        self.t=self.plan().length if mode=="auto" else 0.
        self.edit()

    def change_colour(self):
        self.pause()
        if self.branch_box.mode()=="branch" and self.scene.styles.palette is None:
            self.dirty.stop()
            self.busy=True
            try:
                self.branch_box.prepare(self,self.scene.styles)
            finally:
                self.busy=False
        self.edit()

    def warn(self,value):
        if value==10:
            W.QMessageBox.warning(self,"Quality 10 playback",
                                  "Some players cannot open lossless H.264 videos at Quality 10. Choose Quality 9 for wider compatibility.")

    def pause(self):
        self.timer.stop()
        self.play.setText("Play")

    def edit(self,*_):
        """Keep the preview at the ending when the user changes tour timing there."""
        self.pause()
        p=self.plan()
        self.t=p.length if self.mode=="auto" and self.t>=self.track.length else min(self.t,p.length)
        self.track.stages=p.stages
        self.track.length=p.length
        self.track.t=self.t
        self.track.update()
        start=self.scene.start_time(p)
        end=start+p.length*p.rate
        period=self.scene.data.clock(self.scene.frames,0.,self.scene.ordered)+self.scene.data.interval(self.scene.frames,self.scene.ordered)[0]
        if p.rate==0:
            text="The bubbles stay on the start frame while the camera follows its path."
        else:
            text=f"{p.length:g} s of film covers {p.length*p.rate*1000:,.0f} ms of recorded time."
            if end>period+1.e-8:
                text+=(" The last frame is held at the end of the recording." if self.scene.ordered else " The overlay loops at the last frame.")
        self.extent.setText(text)
        self.output_summary.setText(f"{p.length:g} s   ·   {p.count:,} frames   ·   {p.size[0]} × {p.size[1]}")
        self.last_key=None
        self.allow_play(self.mode!="auto" or not automatic(p.last))
        self.dirty.start(110 if self.mode=="auto" else 25)

    def remember_start(self,value):
        # Keep the requested frame when passing through a shorter file.
        self.requested_start=value

    def file_changed(self,*_):
        limit=self.scene.local_frames(self.file.currentData())
        with C.QSignalBlocker(self.start):
            self.start.setRange(1,limit)
            self.start.setValue(min(limit,self.requested_start))
            self.start.setSuffix(f" / {limit}")
        self.edit()

    def destination_changed(self,*_):
        if self.mode=="auto":
            self.t=self.plan().length
            self.edit()
            self.dirty.start(0)

    def refresh_choices(self,targets,selected):
        combo=self.pages["auto"].last
        manual=[k for k in self.scene.views if k!=CUSTOM]
        items=options(targets)
        heading="Auto · Branch or vessel"
        if items:
            heading="Auto · Best branch" if targets[0].kind=="branch" else "Auto · Best vessel"
        with C.QSignalBlocker(combo):
            combo.clear()
            combo.addItem(heading,AUTO)
            for title,key in items:combo.addItem(title,key)
            combo.insertSeparator(combo.count())
            for key in manual:combo.addItem("Manual · "+key,key)
            combo.setCurrentIndex(max(0,combo.findData(selected)))
            combo.view().setMinimumWidth(310)

    def next_target(self):
        p=self.plan()
        targets,_=self.scene.search.result(p)
        if len(targets)<2:return
        i=(select(targets,p.last)+1)%len(targets)
        combo=self.pages["auto"].last
        combo.setCurrentIndex(combo.findData(options(targets)[i][1]))

    def allow_play(self,on):
        for b in (self.play,self.save_view,self.export_button):b.setEnabled(on)
        self.allowed=on

    def prepare_target(self):
        """Refresh the destination menu only when the ranking inputs change."""
        p=self.plan()
        page=self.pages["auto"]
        search=self.scene.search
        search.collect()
        if self.mode!="auto":
            self.allow_play(True)
            return True
        key=search.key(p)
        if search.display_key(p)!=self.choice_key:
            # A different time window can change the ranking. Never silently
            # reuse an index from a previous search with a different location.
            chosen=AUTO if automatic(p.last) else p.last
            self.refresh_choices([],chosen)
            self.choice_key=search.display_key(p)
            self.options_ready=False
            p=self.plan()
        if not automatic(p.last):
            page.next_target.hide()
            page.result.setText("Manual view. Choose Auto to search the current recording.")
            self.allow_play(True)
            return True
        if key not in search.ready:
            self.allow_play(False)
            page.next_target.hide()
            page.result.setText("Checking 3D continuity, the final frames and the projected view…")
            self.source.clear()
            self.screen.image=None
            self.screen.message="Finding a clear ending in this recording…"
            self.screen.repaint()
            search.launch(p)
            self.poll.start()
            return False
        try:
            targets,meta=search.result(p)
        except Exception as exc:
            targets,meta=[],dict(error=str(exc))
        if not self.options_ready:
            self.refresh_choices(targets,p.last)
            self.options_ready=True
            p=self.plan()
        page.next_target.setVisible(len(targets)>1)
        if not targets:
            self.allow_play(False)
            text=meta.get("error","No clear target in the ending frames. Choose a manual view or change the timing.")
            page.result.setText(text)
            self.screen.image=None
            self.source.clear()
            self.screen.message=text
            self.screen.update()
            return False
        i=select(targets,p.last)
        t=targets[i]
        e=t.evidence
        label_text=options(targets)[i][0]
        reason="No clear fork. " if targets[0].kind=="segment" else ""
        info=f"{reason}{label_text}   ·   {e['visible_samples']}/{e['samples']} sampled instants"
        if p.full_depth:info+="\nFull depth can add background clutter."
        page.result.setText(info)
        page.result.setToolTip("A branch candidate is a three-arm pattern in measured positions. It does not establish anatomical connectivity.")
        self.allow_play(True)
        return True

    def check_search(self):
        search=self.scene.search
        search.collect()
        if not search.pending:self.poll.stop()
        p=self.plan()
        if self.mode=="auto" and search.key(p) in search.ready and not self.options_ready:
            self.last_key=None
            self.dirty.start(0)

    def seek(self,t):
        self.pause()
        self.t=max(0.,min(t,self.plan().length))
        self.track.t=self.t
        self.track.update()
        self.dirty.start(0)

    def toggle(self):
        if not self.allowed:return
        if self.timer.isActive():
            self.pause()
            return
        p=self.plan()
        if self.t>=p.length-1./p.fps:
            self.t=0.
        self.draw()
        if not self.allowed or self.screen.message:return
        self.anchor=time.perf_counter()-self.t
        self.play.setText("Pause")
        self.timer.start()

    def tick(self):
        p=self.plan()
        self.t=min(p.length,time.perf_counter()-self.anchor)
        if self.t>=p.length:self.pause()
        self.draw()

    def failure(self,exc):
        self.pause()
        self.last_key=None
        self.screen.message=f"Preview unavailable. {exc}"
        self.screen.update()
        self.note.setText("Try a different view or style.")
        self.note.setToolTip(str(exc))
        self.allow_play(False)
        logging.exception("Film preview failed")

    def draw(self):
        if self.busy or self.closed:return
        self.dirty.stop()
        self.busy=True
        try:
            if not self.prepare_target():return
            p=self.plan()
            t=p.sample(self.t)
            self.track.t=self.t
            self.track.update()
            self.readout.setText(f"{self.t:.1f} / {p.length:g} s")
            key=(p,t)
            if key==self.last_key:return
            image,frame,count,self.current_pose=self.scene.draw(p,t,(960,540))
            self.last_key=key
            self.screen.image=image
            self.screen.message=""
            self.screen.update()
            self.source.setText(self.scene.frame_label(frame))
            method = f"   ·   {self.scene.styles.palette.method}" if p.colour=="branch" else ""
            self.device.setText(f"960 × 540 preview   ·   {self.scene.styles.device_label}{method}")
        except Exception as exc:
            self.failure(exc)
        finally:
            self.busy=False

    def adjust(self,dx=0.,dy=0.,zoom=0.,px=0.,py=0.):
        if self.mode!="fixed":return
        from renderer import Camera
        self.pause()
        p=self.plan()
        v=self.scene.view(p,p.first)
        camera=Camera(v.center.copy(),v.axes.copy(),v.height,v.slab)
        camera.orbit(dx*.006,dy*.006)
        height=max(self.scene.data.data.min_field,min(200.,v.height*math.exp(-.15*zoom)))
        center=v.center+v.height*(-px*v.axes[0]+py*v.axes[1])
        self.scene.views[CUSTOM]=replace(v,center=center,axes=camera.axes,height=height)
        field=self.pages["fixed"].first
        if field.findData(CUSTOM)<0:field.addItem(CUSTOM,CUSTOM)
        field.setCurrentIndex(field.findData(CUSTOM))
        self.last_key=None
        self.dirty.start(0)

    def rotate(self,x,y):
        self.adjust(dx=x,dy=y)

    def zoom(self,steps):
        self.adjust(zoom=steps)

    def save_camera(self):
        self.pause()
        self.draw()
        if not self.allowed or self.screen.message or self.current_pose is None:return
        text,ok=W.QInputDialog.getText(self,"Save a temporary view",
                                      "Name this camera for use in this preview session.",text=f"Camera {len(self.names)+1}")
        if not ok:return
        text=" ".join(text.split())
        key="Session · "+text
        if not text or len(text)>48 or key.casefold() in (k.casefold() for k in self.scene.views):
            W.QMessageBox.information(self,"Choose another name","Use a unique name with 1 to 48 characters.")
            return
        self.scene.views[key]=self.current_pose
        self.names.append(key)
        for page in self.pages.values():page.add_view(key)
        self.note.setText(f"Saved {text} for this session. Choose it in any camera list.")
        self.note.setToolTip(self.note.text())

    def folder(self):
        G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(self.output_dir)))

    def export(self):
        if self.exporting or not self.allowed:return
        self.pause()
        self.draw()
        if not self.allowed or self.screen.message:return
        p=self.plan()
        name=datetime.now().strftime("film_%Y%m%d_%H%M%S")+"_"+p.mode+".mp4"
        choice,_=W.QFileDialog.getSaveFileName(self,"Export film",str(self.output_dir/name),
                                               "MP4 video (*.mp4)",options=W.QFileDialog.Option.DontConfirmOverwrite)
        if not choice:return
        path=Path(choice)
        if path.suffix.lower()!=".mp4":
            path=path.with_name(path.name+".mp4")
        # Preserve existing films and reports as a pair, even on a repeated export.
        base=path
        number=1
        while path.exists() or path.with_suffix(".camera.json").exists():
            number+=1
            path=base.with_name(f"{base.stem}_{number}.mp4")
        progress=W.QProgressDialog("Preparing frames…","Cancel",0,p.count,self)
        progress.setWindowTitle("Export MP4")
        progress.setWindowModality(Q.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumWidth(390)
        progress.setValue(0)
        self.exporting=True
        progress.show()
        def advance(i,n):
            if progress.wasCanceled():return False
            if i%3==0 or i>=n-1:
                progress.setLabelText(f"Rendering {min(i+1,n):,} of {n:,} frames")
                progress.setValue(i)
                W.QApplication.processEvents()
            return not progress.wasCanceled()
        try:
            if encode(self.scene,p,path,advance):
                progress.setValue(p.count)
                self.output_dir=path.parent
                self.note.setText("Saved "+path.name+(" and its camera report." if p.mode=="auto" else "."))
                self.note.setToolTip(str(path))
            else:
                self.note.setText("Export cancelled. No unfinished MP4 was kept.")
        except Exception as exc:
            progress.close()
            from .validation import explain
            W.QMessageBox.critical(self,"Cannot export film",explain(exc))
        finally:
            progress.close()
            progress.deleteLater()
            self.exporting=False

    def stop_preview(self):
        if not self.closed and hasattr(self.scene.viewer,"research"):
            from .session_state import capture_film
            self.scene.viewer.research.film=capture_film(self)
        self.closed=True
        self.pause()
        self.dirty.stop()
        self.poll.stop()

    def reject(self):
        if not self.exporting:
            self.stop_preview()
            super().reject()
