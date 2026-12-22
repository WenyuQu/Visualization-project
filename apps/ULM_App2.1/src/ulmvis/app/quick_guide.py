"""An in-window, button-anchored walkthrough for first-time ULMvis users."""
from dataclasses import dataclass
from math import hypot
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSettings, QSize, QStandardPaths, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QColor, QKeySequence, QPainter, QPainterPath, QPainterPathStroker, QPen, QPolygonF, QRegion
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget


APP_VERSION = "2.1"
MANUAL = Path(__file__).resolve().parents[3] / f"ULM App {APP_VERSION} User Guide.pdf"


@dataclass(frozen=True)
class Step:
    target: QWidget
    title: str
    text: str
    canvas: bool = False
    placement: str = "right"


THEMES = {"planar":("2D viewer","#84ead6"),"launcher": ("Run launcher", "#9dd4fa"), "viewer": ("3D viewer", "#f4d08c"),
          "film": ("Export film", "#f4d08c")}
CARD_STYLE = """
QFrame#tourCard { background:#182333; border:1px solid #54657a; border-radius:10px; }
QLabel { color:#e3ecf6; background:transparent; border:0;
                         font-family:"Segoe UI"; font-size:14px; }
QLabel#tourSection { color:ACCENT; font-size:13px; font-weight:600; }
QLabel#tourCount { color:#b4c4d4; font-size:12px; }
QLabel#tourTitle { color:#f4f8ff; font-size:20px; font-weight:600; }
QPushButton { background:#223247; color:#e1eaf4; border:1px solid #465a70; border-radius:5px;
              padding:5px 12px; font-family:"Segoe UI"; font-size:13px; }
QPushButton:hover { background:#30445b; }
QPushButton#tourPdf { background:transparent; color:ACCENT; border:1px solid #54657a; padding:2px 7px; font-size:12px; }
QPushButton#tourSkip { background:transparent; color:#b8c8d9; border:1px solid transparent; }
QPushButton#tourNext { background:ACCENT; color:#142130; border-color:ACCENT; font-weight:600; }
QPushButton:focus { border:2px solid #f0f5fc; padding:4px 11px; }
"""


def guide_settings():
    local = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    return QSettings(str(Path(local) / "ULMvis" / "quick-guide.ini"), QSettings.Format.IniFormat)


def _clamp(value, low, high):
    return max(low, min(value, high))


def _rounded(rect, radius):
    path = QPainterPath()
    path.addRoundedRect(QRectF(rect), radius, radius)
    return path


def _region(path):
    return QRegion(path.toFillPolygon().toPolygon())


class GuidedTour(QWidget):
    """Only the callout, arrow and target outline occupy the overlay's input region."""
    def __init__(self, button, steps):
        window = button.window()
        super().__init__(window.centralWidget() if isinstance(window, QMainWindow) else window)
        self.button = button
        self.steps = tuple(steps)
        self.index = 0
        name, accent = THEMES[button.page]
        self.accent = QColor(accent)
        self.setObjectName("tourOverlay")
        # The VTK canvas has a native child window. Give the guide its own sibling
        # surface and clip it to the callout and ink so the canvas stays interactive.
        if button.page == "viewer":
            self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.arrow = QPainterPath()
        self.outline = QPainterPath()
        self.reflow = QTimer(self)
        self.reflow.setSingleShot(True)
        self.reflow.timeout.connect(self.place)

        self.card = QFrame(self)
        self.card.setObjectName("tourCard")
        self.card.setStyleSheet(CARD_STYLE.replace("ACCENT", accent))
        box = QVBoxLayout(self.card)
        box.setContentsMargins(17, 13, 17, 13)
        box.setSpacing(7)
        top = QHBoxLayout()
        section = QLabel(name)
        section.setObjectName("tourSection")
        top.addWidget(section, 1)
        self.pdf = QPushButton("PDF guide")
        self.pdf.setObjectName("tourPdf")
        self.pdf.setToolTip(f"Open the ULM App {APP_VERSION} user guide")
        self.pdf.clicked.connect(self.open_manual)
        top.addWidget(self.pdf)
        self.count = QLabel()
        self.count.setObjectName("tourCount")
        top.addWidget(self.count)
        box.addLayout(top)
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.title.setObjectName("tourTitle")
        box.addWidget(self.title)
        self.body = QLabel()
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setWordWrap(True)
        box.addWidget(self.body)
        box.addSpacing(3)
        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.skip = QPushButton("Skip tour")
        self.skip.setObjectName("tourSkip")
        self.skip.clicked.connect(self.finish)
        buttons.addWidget(self.skip)
        buttons.addStretch()
        self.back = QPushButton("Back")
        self.back.clicked.connect(lambda: self.show_step(self.index - 1))
        buttons.addWidget(self.back)
        self.next = QPushButton()
        self.next.setObjectName("tourNext")
        self.next.clicked.connect(self.advance)
        buttons.addWidget(self.next)
        box.addLayout(buttons)
        self.watched = set()
        self.parentWidget().installEventFilter(self)
        for action in (self.pdf, self.skip, self.back, self.next):
            action.setAutoDefault(False)
            action.installEventFilter(self)
        self.hide()

    def open_manual(self):
        """Resolve the PDF relative to the portable installation, even after a move."""
        if MANUAL.is_file() and QDesktopServices.openUrl(QUrl.fromLocalFile(str(MANUAL))):
            return
        QMessageBox.information(
            self, "Open the user guide",
            f"Open {MANUAL.name} with a PDF reader. If the file is missing, extract the full app ZIP again.\n\n{MANUAL}",
        )

    def _watch_target(self, target):
        for widget in self.watched:
            widget.removeEventFilter(self)
        self.watched.clear()
        widget = target
        host = self.parentWidget()
        while widget is not None and widget is not host:
            self.watched.add(widget)
            widget.installEventFilter(self)
            if isinstance(widget, QScrollArea):
                widget.ensureWidgetVisible(target, 8, 8)
            widget = widget.parentWidget()

    def show_step(self, index):
        self.index = index
        step = self.steps[index]
        self._watch_target(step.target)
        self.count.setText(f"{index + 1} of {len(self.steps)}")
        self.title.setText(step.title)
        self.body.setText(step.text)
        self.card.setAccessibleName(f"{self.count.text()}. {step.title}")
        self.back.setVisible(index > 0)
        self.next.setText("Done" if index == len(self.steps) - 1 else "Next")
        self.place()
        self.show()
        self.raise_()
        self.next.setFocus(Qt.FocusReason.OtherFocusReason)

    def advance(self):
        if self.index + 1 == len(self.steps):
            self.finish()
        else:
            self.show_step(self.index + 1)

    def finish(self):
        self.reflow.stop()
        for widget in self.watched:
            widget.removeEventFilter(self)
        self.watched.clear()
        self.hide()
        self.button.setFocus(Qt.FocusReason.OtherFocusReason)

    def eventFilter(self, watched, event):
        kind = event.type()
        if self.isVisible():
            if kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
                if event.key() == Qt.Key.Key_Escape:
                    event.accept()
                    if kind == QEvent.Type.KeyPress:
                        self.finish()
                    return True
                if watched in (self.pdf, self.skip, self.back, self.next) and event.key() in (
                    Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter
                ):
                    event.accept()
                    if kind == QEvent.Type.KeyPress and not event.isAutoRepeat():
                        watched.click()
                    return True
            if kind in (QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.LayoutRequest, QEvent.Type.Show):
                if watched is self.parentWidget() or watched in self.watched:
                    if not self.reflow.isActive():
                        self.reflow.start(0)
        return super().eventFilter(watched, event)

    def _visible_target(self):
        host = self.parentWidget()
        step = self.steps[self.index]
        widget = step.target
        rect = QRect(widget.mapTo(host, QPoint()), widget.size())
        ancestor = widget.parentWidget()
        while ancestor is not None and ancestor is not host:
            rect = rect.intersected(QRect(ancestor.mapTo(host, QPoint()), ancestor.size()))
            ancestor = ancestor.parentWidget()
        rect = rect.intersected(host.rect())
        if step.canvas and not rect.isEmpty():
            centre = rect.center()
            rect.setSize(rect.size().boundedTo(QSize(84, 62)))
            rect.moveCenter(centre)
        return rect

    def place(self):
        host = self.parentWidget()
        self.setGeometry(host.rect())
        area = self.rect().adjusted(8, 8, -8, -8)
        width = min(326, area.width())
        if width <= 0:
            return
        self.card.ensurePolished()
        self.card.setFixedWidth(width)
        # Ask Qt for the wrapped content height, including the styled frame.
        # QLabel.heightForWidth honours the previous minimum height. Feeding it
        # back with extra padding makes the card grow on every playback update.
        layout = self.card.layout()
        layout.activate()
        height = max(layout.totalHeightForWidth(width), self.card.minimumSizeHint().height()) + 6
        self.card.resize(width, height)
        target = self._visible_target()
        if target.isEmpty():
            # A user may scroll the target out of view while reading. Keep the
            # navigation available and omit the arrow until its control returns.
            self.outline = QPainterPath()
            self.arrow = QPainterPath()
            self.card.move(area.center() - self.card.rect().center())
            self.setMask(_region(_rounded(self.card.geometry(), 10)))
            self.update()
            return

        target = target.adjusted(-3, -3, 3, 3).intersected(self.rect().adjusted(2, 2, -2, -2))
        mid = target.center()
        gap = 34
        candidates = (
            ("right", QPoint(target.right() + gap, mid.y() - height // 2)),
            ("left", QPoint(target.left() - gap - width, mid.y() - height // 2)),
            ("below", QPoint(mid.x() - width // 2, target.bottom() + gap)),
            ("above", QPoint(mid.x() - width // 2, target.top() - gap - height)),
        )
        def fitted(point):
            return QPoint(_clamp(point.x(), area.left(), area.right() - width + 1),
                          _clamp(point.y(), area.top(), area.bottom() - height + 1))

        # Minimise displacement along the arrow. The other axis can slide to
        # keep the entire card inside the window even for a corner control.
        def penalty(candidate):
            side, point = candidate
            delta = fitted(point) - point
            distance = abs(delta.x()) if side in ("left", "right") else abs(delta.y())
            return distance, side != self.steps[self.index].placement

        side, requested = min(candidates, key=penalty)
        self.card.move(fitted(requested))
        card = self.card.geometry()
        if side in ("left", "right"):
            right = side == "right"
            tail = QPointF(card.left() if right else card.right(), _clamp(mid.y(), card.top() + 14, card.bottom() - 14))
            tip = QPointF(target.right() if right else target.left(), mid.y())
        else:
            below = side == "below"
            tail = QPointF(_clamp(mid.x(), card.left() + 14, card.right() - 14), card.top() if below else card.bottom())
            tip = QPointF(mid.x(), target.bottom() if below else target.top())
        shaft = QPainterPath(tail)
        shaft.lineTo(tip)
        stroke = QPainterPathStroker()
        stroke.setWidth(3)
        self.arrow = stroke.createStroke(shaft)
        vector = tip - tail
        length = max(1.0, hypot(vector.x(), vector.y()))
        direction = vector / length
        base = tip - direction * 11
        wing = QPointF(-direction.y(), direction.x()) * 6
        head = QPainterPath()
        head.addPolygon(QPolygonF([tip, base + wing, base - wing]))
        head.closeSubpath()
        self.arrow = self.arrow.united(head)
        self.outline = _rounded(target, 6)
        stroke.setWidth(3)
        ring = stroke.createStroke(self.outline)
        self.setMask(_region(_rounded(card, 10)) | _region(self.arrow) | _region(ring))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillPath(self.arrow, self.accent)
        painter.setPen(QPen(self.accent, 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.outline)


class GuideButton(QPushButton):
    def __init__(self, page, parent):
        super().__init__("Quick guide", parent)
        self.page = page
        self.settings = guide_settings()
        # Show each revised tour once, independently of workspace and run.
        self.seen_key = f"tour/seen/{APP_VERSION}-short/{page}"
        self.steps = ()
        self.intro = ()
        self.brief = False
        self.tour = None
        self.setToolTip("Open the full walkthrough and PDF guide (F1)")
        self.setShortcut(QKeySequence("F1"))
        self.clicked.connect(self.open_guide)

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self, self._first_use)

    def _first_use(self):
        if self.isVisible():
            self.settings.sync()
            if not self.settings.value(self.seen_key, False, type=bool):
                self._show_tour(brief=True)

    def set_steps(self, steps, *, intro=()):
        """A change of camera path updates the current tour without restarting it."""
        self.steps = tuple(steps)
        self.intro = tuple(intro)
        if self.tour is not None and self.tour.isVisible():
            self.tour.steps = self._available_steps()
            if not self.tour.steps:
                self.tour.finish()
                return
            self.tour.show_step(min(self.tour.index, len(self.tour.steps) - 1))

    def _available_steps(self):
        steps = self.intro if self.brief and self.intro else self.steps
        return tuple(step for step in steps if step.target.isVisibleTo(self.window()))

    def open_guide(self):
        self._show_tour(brief=False)

    def _show_tour(self, *, brief):
        self.brief = brief
        steps = self._available_steps()
        if not steps:
            return
        if self.tour is None:
            self.tour = GuidedTour(self, steps)
        self.tour.steps = steps
        self.tour.show_step(0)
        if not self.settings.value(self.seen_key, False, type=bool):
            self.settings.setValue(self.seen_key, True)
            self.settings.sync()
