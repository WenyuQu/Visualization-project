"""Controls for the film editor."""
import math
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

Q = C.Qt
ALIGN = Q.AlignmentFlag
GOLD="#f4cd83"
BLUE="#85cdf4"
MUTE="#aaa9be"
STYLE="""
QWidget { background:#11121b; color:#f0eff8; font:14px "Segoe UI"; }
QFrame#card { background:#1b1c29; border:1px solid #353649; border-radius:12px; }
QFrame#card QWidget { background:transparent; }
QFrame#line { background:#343546; max-height:1px; min-height:1px; border:none; }
QLabel { background:transparent; border:none; }
QLabel#title { font-size:25px; font-weight:600; }
QLabel#brand { font-size:22px; font-weight:700; color:#f5ce83; }
QLabel#section { font-size:17px; font-weight:600; }
QLabel#hint { color:#b6b5c9; font-size:13px; }
QLabel#value { color:#f6d696; font-weight:600; }
QLabel#badge { color:#a9d6ef; background:#1a3143; border:1px solid #32526b; padding:3px 9px; border-radius:10px; font:12px "Segoe UI"; }
QPushButton, QFrame#card QPushButton, QComboBox, QFrame#card QComboBox, QSpinBox, QFrame#card QSpinBox, QDoubleSpinBox, QFrame#card QDoubleSpinBox, QLineEdit {
  border:1px solid #454658; background:#272835; border-radius:6px; min-height:24px; padding:4px 10px; selection-background-color:#52687e; }
QFrame#card QSpinBox, QFrame#card QDoubleSpinBox, QSpinBox, QDoubleSpinBox { padding-right:19px; padding-left:7px; }
QPushButton:hover, QFrame#card QPushButton:hover, QFrame#card QComboBox:hover, QComboBox:hover { background:#343648; border-color:#777994; }
QPushButton:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color:#88c5e9; }
QFrame#card QPushButton:checked { color:#ffdc98; border:1px solid #be914c; background:#433728; font-weight:600; }
QPushButton#primary, QFrame#card QPushButton#primary { background:#f3ce88; border:1px solid #f3ce88; color:#191923; font-weight:650; padding:5px 16px; }
QPushButton#primary:hover, QFrame#card QPushButton#primary:hover { background:#ffe0a3; }
QPushButton:disabled, QFrame#card QPushButton:disabled { color:#9999aa; background:#262631; border-color:#363745; }
QComboBox, QFrame#card QComboBox { padding:4px 25px 4px 10px; }
QComboBox::drop-down, QFrame#card QComboBox::drop-down { width:23px; border:0px; }
QComboBox QAbstractItemView, QFrame#card QComboBox QAbstractItemView { color:#f6f5fd; background:#262735; border:1px solid #575970; outline:0; selection-background-color:#434966; padding:4px; }
QComboBox QAbstractItemView::item { min-height:30px; padding:4px 7px; }
QCheckBox { spacing:8px; }
QCheckBox::indicator { width:16px; height:16px; border:1px solid #77788b; border-radius:4px; background:#14151f; }
QCheckBox::indicator:checked { background:#f3ce88; border:3px solid #5f513b; width:12px; height:12px; }
QScrollArea { border:none; background:transparent; }
QScrollBar:vertical { border:none; background:#1b1c29; width:7px; margin:0; }
QScrollBar::handle:vertical { background:#57586d; border-radius:3px; min-height:25px; }
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical { height:0; }
QToolTip { background:#303142; color:white; border:1px solid #6c6e86; padding:5px; }
QProgressBar { border:1px solid #515365; text-align:center; min-height:20px; }
QProgressBar::chunk { background:#386686; }
"""


def label(text,kind="",wrap=False):
    o=W.QLabel(text)
    o.setObjectName(kind)
    o.setWordWrap(wrap)
    o.setTextFormat(Q.TextFormat.PlainText)
    return o


def button(text,slot=None,kind=""):
    b=W.QPushButton(text)
    b.setObjectName(kind)
    b.setCursor(Q.CursorShape.PointingHandCursor)
    if slot is not None:
        b.clicked.connect(slot)
    return b


def hrow(gap=9):
    r=W.QHBoxLayout()
    r.setContentsMargins(0,0,0,0)
    r.setSpacing(gap)
    return r


def frame(pad=16,gap=12):
    box=W.QFrame()
    box.setObjectName("card")
    col=W.QVBoxLayout(box)
    col.setContentsMargins(pad,pad,pad,pad)
    col.setSpacing(gap)
    return box,col


def line():
    o=W.QFrame()
    o.setObjectName("line")
    return o


class Combo(W.QComboBox):
    def __init__(self,options,initial=None):
        super().__init__()
        self.setView(W.QListView())
        for title,value in options:
            self.addItem(title,value)
        if initial is not None:
            self.setCurrentIndex(self.findData(initial))
        self.setCursor(Q.CursorShape.PointingHandCursor)
        self.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(3)

    def paintEvent(self,event):
        super().paintEvent(event)
        painter=G.QPainter(self)
        painter.setRenderHint(G.QPainter.RenderHint.Antialiasing)
        x,y=self.width()-16,self.height()//2
        painter.fillRect(x-9,3,17,self.height()-6,G.QColor("#272835"))
        painter.setPen(G.QPen(G.QColor("#c7c8dc"),1.5))
        painter.drawPolyline(G.QPolygon([C.QPoint(x-4,y-2),C.QPoint(x,y+2),C.QPoint(x+4,y-2)]))
        painter.end()

    def wheelEvent(self,e):
        e.ignore()


def integer(low,high,value,suffix=""):
    o=W.QSpinBox()
    o.setRange(low,high)
    o.setValue(value)
    o.setSuffix(suffix)
    o.setButtonSymbols(W.QAbstractSpinBox.ButtonSymbols.PlusMinus)
    o.setKeyboardTracking(False)
    return o


def seconds(low,value):
    o=W.QDoubleSpinBox()
    o.setDecimals(1)
    o.setRange(low,120.)
    o.setSingleStep(.5)
    o.setSuffix(" s")
    o.setValue(value)
    o.setButtonSymbols(W.QAbstractSpinBox.ButtonSymbols.PlusMinus)
    o.setKeyboardTracking(False)
    o.setMinimumWidth(83)
    return o


def glyph(kind):
    pix=G.QPixmap(48,48)
    pix.fill(Q.GlobalColor.transparent)
    p=G.QPainter(pix)
    p.scale(2.,2.)
    p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
    p.setPen(G.QPen(G.QColor("#efcf94"),1.6,Q.PenStyle.SolidLine,Q.PenCapStyle.RoundCap,Q.PenJoinStyle.RoundJoin))
    def path(*points):
        p.drawPolyline(G.QPolygonF([C.QPointF(*pt) for pt in points]))
    if kind=="fixed":
        for x,y,i,j in [(4,4,1,1),(20,4,-1,1),(4,20,1,-1),(20,20,-1,-1)]:
            path((x+5*i,y),(x,y),(x,y+5*j))
        p.drawEllipse(C.QPointF(12,12),3.,3.)
    elif kind=="orbit":
        p.drawArc(C.QRectF(2,6,20,12),-58*16,309*16)
        path((6,14),(8.5,17.6),(4,19))
        p.drawEllipse(C.QPointF(12,11),2.,2.)
    elif kind=="move":
        p.drawRoundedRect(C.QRectF(2,11,9,8),1,1)
        p.drawRoundedRect(C.QRectF(14,3,8,7),1,1)
        path((5,8),(5,6),(11,6))
        path((14,15),(19,15),(19,12))
    else:
        path((4,4),(20,4),(20,20),(4,20),(4,4))
        path((4,9),(20,9))
        path((8,4),(6,9));path((14,4),(12,9));path((19,5),(18,9))
        path((10,12),(15,14.5),(10,17),(10,12))
    p.end()
    return G.QIcon(pix)


class Screen(W.QWidget):
    moved=C.Signal(float,float)
    zoomed=C.Signal(float)
    panned=C.Signal(float,float)
    def __init__(self):
        super().__init__()
        self.image=None
        self.message="Loading the recording…"
        self.editable=False
        self.last=None
        self.setMinimumHeight(190)
        self.setSizePolicy(W.QSizePolicy.Policy.Expanding,W.QSizePolicy.Policy.Expanding)
    def paintEvent(self,e):
        p=G.QPainter(self)
        p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
        p.setRenderHint(G.QPainter.RenderHint.SmoothPixmapTransform)
        p.setPen(Q.PenStyle.NoPen)
        p.setBrush(G.QColor("#070812"))
        p.drawRoundedRect(self.rect(),8,8)
        if self.image is not None:
            size=self.image.size().scaled(self.size(),Q.AspectRatioMode.KeepAspectRatio)
            rect=C.QRect(C.QPoint(0,0),size)
            rect.moveCenter(self.rect().center())
            p.drawImage(rect,self.image)
        if self.message:
            p.fillRect(self.rect(),G.QColor(8,9,18,180))
            p.setPen(G.QColor("#edeef9"))
            p.drawText(self.rect().adjusted(20,10,-20,-10),int(ALIGN.AlignCenter)|int(Q.TextFlag.TextWordWrap),self.message)
        p.end()
    def mousePressEvent(self,e):
        if self.editable and e.button() in (Q.MouseButton.LeftButton,Q.MouseButton.MiddleButton):
            self.last=e.position()
    def mouseReleaseEvent(self,e):
        self.last=None
    def mouseMoveEvent(self,e):
        if self.last is not None and self.editable and e.buttons():
            d=e.position()-self.last
            self.last=e.position()
            if e.buttons() & Q.MouseButton.MiddleButton or e.modifiers() & Q.KeyboardModifier.ShiftModifier:
                height=max(1.,min(self.height(),self.width()*9./16))
                self.panned.emit(d.x()/height,d.y()/height)
            else:
                self.moved.emit(d.x(),d.y())
    def wheelEvent(self,e):
        if self.editable:
            self.zoomed.emit(e.angleDelta().y()/120.)
            e.accept()
        else:e.ignore()


class Track(W.QWidget):
    seek=C.Signal(float)
    def __init__(self):
        super().__init__()
        self.setFixedHeight(61)
        self.setCursor(Q.CursorShape.PointingHandCursor)
        self.stages=[]
        self.length=1.
        self.t=0.
        self.setToolTip("Click or drag to preview any point in the film.")
        self.setAccessibleName("Film timeline")
    def paintEvent(self,e):
        p=G.QPainter(self)
        p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
        x,y,w=7,11,max(1,self.width()-14)
        t=0.
        for title,duration in self.stages:
            a=x+w*t/self.length
            b=x+w*(t+duration)/self.length
            fill,ink={"Hold":("#35364b","#dad9ed"),"Move":("#20445a","#abe0ff"),
                      "Orbit":("#38325d","#d3c8ff"),"Fixed view":("#20445a","#abe0ff")}[title]
            p.setPen(Q.PenStyle.NoPen)
            p.setBrush(G.QColor(fill))
            r=C.QRectF(a+1,y,max(1,b-a-2),29)
            p.drawRoundedRect(r,5,5)
            p.setPen(G.QColor(ink))
            for msg in (f"{title}  {duration:g} s",title,f"{duration:g}s"):
                if p.fontMetrics().horizontalAdvance(msg)+12<r.width():
                    p.drawText(r,int(ALIGN.AlignCenter),msg)
                    break
            t+=duration
        p.setPen(G.QColor(MUTE))
        p.drawText(x,58,"0 s")
        end=f"{self.length:g} s"
        p.drawText(x+w-p.fontMetrics().horizontalAdvance(end),58,end)
        pos=x+w*self.t/self.length
        p.setPen(G.QPen(G.QColor(GOLD),2))
        p.drawLine(C.QPointF(pos,8),C.QPointF(pos,43))
        p.setBrush(G.QColor(GOLD))
        p.drawEllipse(C.QPointF(pos,6),4.,4.)
        p.end()
    def jump(self,e):
        self.seek.emit(self.length*max(0.,min(1.,(e.position().x()-7)/max(1,self.width()-14))))
    def mousePressEvent(self,e):self.jump(e)
    def mouseMoveEvent(self,e):
        if e.buttons() & Q.MouseButton.LeftButton:self.jump(e)
