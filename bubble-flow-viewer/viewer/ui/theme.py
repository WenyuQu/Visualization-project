"""Dark theme matching the UI mockup.

Everything visual lives here, so the look can change without touching the
widget code. Widgets opt in to special styles with setObjectName(...) or
setProperty(...), e.g. objectName "Panel" or property role="value".
"""

from __future__ import annotations

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

COLORS = {
    "ground": "#0E141B",
    "panel": "#141C26",
    "raised": "#1B2531",
    "border": "#263241",
    "border_strong": "#3A4A5C",
    "text": "#E6EDF3",
    "muted": "#A3B1C2",
    "accent": "#5AA9FF",
    "accent_soft": "rgba(90, 169, 255, 0.16)",
}

UI_FONTS = ["Inter", "IBM Plex Sans", "Segoe UI", "SF Pro Text", "Helvetica Neue", "Arial"]
MONO_FONTS = ["IBM Plex Mono", "JetBrains Mono", "Consolas", "Menlo", "DejaVu Sans Mono"]

STYLESHEET = """
QWidget {{ color: {text}; font-size: 13px; }}
QMainWindow, QWidget#Root, QDialog, QMessageBox, QFileDialog {{ background: {ground}; }}

/* header bar */
QWidget#Header {{ background: {panel}; border-bottom: 1px solid {border}; }}
QLabel#AppName {{ font-size: 16px; font-weight: 600; background: transparent; }}
QLabel#DatasetName {{ color: {muted}; background: transparent; }}
QLabel#Pill {{ color: {muted}; border: 1px solid {border_strong}; border-radius: 10px;
              padding: 2px 8px; font-size: 11px; background: transparent; }}

/* side panels */
QWidget#LeftPanel {{ background: {panel}; border-right: 1px solid {border}; }}
QWidget#RightPanel {{ background: {panel}; border-left: 1px solid {border}; }}
QLabel[role="section"] {{ color: {muted}; font-size: 11px; font-weight: 600;
                          letter-spacing: 1px; padding-top: 6px; }}
QLabel[role="hint"] {{ color: {muted}; font-size: 12px; }}
QLabel[role="key"] {{ color: {muted}; font-size: 12px; }}
QLabel[role="value"] {{ font-size: 15px; }}
QLabel[role="title"] {{ font-size: 20px; font-weight: 600; }}

/* view-mode list: radio buttons drawn as selectable rows */
QRadioButton[role="mode"] {{ padding: 9px 12px; border-radius: 8px;
                             border: 1px solid transparent; }}
QRadioButton[role="mode"]:hover {{ background: {raised}; }}
QRadioButton[role="mode"]:checked {{ background: {accent_soft}; border-color: {accent}; }}
QRadioButton[role="mode"] {{ spacing: 0; }}
QRadioButton[role="mode"]::indicator {{ image: none; width: 0; height: 0; border: none;
                                        margin: 0; background: transparent; }}

/* segmented control */
QWidget#Segmented {{ background: {ground}; border-radius: 8px; }}
QPushButton[role="segment"] {{ background: transparent; color: {muted}; border: none;
                               border-radius: 6px; padding: 7px 10px; }}
QPushButton[role="segment"]:checked {{ background: #2A3746; color: {text}; font-weight: 600; }}

/* buttons */
QPushButton {{ background: {raised}; border: 1px solid {border_strong}; border-radius: 8px;
               padding: 7px 14px; }}
QPushButton:hover {{ border-color: {accent}; }}
QPushButton:focus {{ border-color: {accent}; }}
QPushButton[role="primary"] {{ background: {accent}; color: {ground}; border: none;
                               font-weight: 600; }}
QPushButton#PlayButton {{ background: {accent}; color: {ground}; border: none;
                          border-radius: 20px; min-width: 40px; min-height: 40px;
                          font-weight: 600; padding: 0; }}

/* inputs */
QCheckBox {{ spacing: 10px; padding: 4px 0; background: transparent; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px;
                        border: 1px solid {border_strong}; background: {ground}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}
QDoubleSpinBox, QComboBox {{ background: {ground}; border: 1px solid {border_strong};
                             border-radius: 8px; padding: 5px 8px; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; border: none; }}
QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {accent}; }}
QComboBox QAbstractItemView {{ background: {raised}; selection-background-color: {accent_soft}; }}

/* timeline */
QWidget#Timeline {{ background: {panel}; border-top: 1px solid {border}; }}
QWidget#Timeline QLabel {{ background: transparent; color: {muted}; }}
QSlider::groove:horizontal {{ height: 4px; background: {border_strong}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {text}; width: 14px; height: 14px;
                              margin: -5px 0; border-radius: 7px; }}

QToolTip {{ background: {raised}; color: {text}; border: 1px solid {border_strong}; }}
QMessageBox {{ background: {panel}; }}
""".format(**COLORS)


def mono_font(size: int = 15) -> QFont:
    font = QFont()
    font.setFamilies(MONO_FONTS)
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPixelSize(size)
    return font


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")                     # same base look on every OS
    font = QFont()
    font.setFamilies(UI_FONTS)
    font.setPixelSize(13)
    app.setFont(font)
    app.setStyleSheet(STYLESHEET)
    QFontDatabase.families()                   # warm the font cache once
