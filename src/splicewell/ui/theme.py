"""Colours, sizes and the style sheet. Panels take every colour from here."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette

# Warm near-black surfaces, so graded pictures are judged against something neutral-dark,
# with one marigold accent. Video clips are slate blue, sound is moss, titles are plum.
C = {
    "bg": "#141517", "panel": "#1b1d20", "raised": "#24272b", "field": "#101113", "line": "#30343a",
    "line_soft": "#24272b", "text": "#e6e4df", "text_dim": "#9b9a94", "text_faint": "#65665f",
    "accent": "#e8a33d", "accent_dim": "#7a5a2a", "accent_text": "#1a1409",
    "active": "#3b3020", "active_line": "#94703a", "focus": "#f3bd6b",
    "danger": "#e0604c", "ok": "#7fb069", "info": "#6aa5c9",
    "clip_video": "#3f5f7d", "clip_audio": "#4b6b48", "clip_title": "#70517a", "clip_generator": "#7a5f3d",
    "clip_adjust": "#5b5f66", "clip_compound": "#3f6f6b", "clip_subtitle": "#6b6844",
    "playhead": "#e0604c", "wave": "#b9d3a8", "marker": "#4fb3a5",
}
TAGS = {"amber": "#e8a33d", "coral": "#e0604c", "rose": "#c9688f", "plum": "#8b6bb0", "blue": "#5b8fc4",
        "teal": "#4fb3a5", "moss": "#7fb069", "sand": "#b9a37b"}
SPACE = 8
RADIUS = 4
FONT_PX = 12


def color(name: str, alpha: int = 255) -> QColor:
    c = QColor(C.get(name) or TAGS.get(name) or name)
    c.setAlpha(alpha)
    return c


STYLE = f"""
* {{ font-size: {FONT_PX}px; }}
QWidget {{ background: {C['panel']}; color: {C['text']}; }}
QMainWindow, QMainWindow > QWidget {{ background: {C['bg']}; }}
QDialog, QMainWindow > QDialog, QMainWindow > QMessageBox {{ background: {C['panel']}; }}
QMainWindow::separator, QSplitter::handle {{ background: {C['bg']}; width: 4px; height: 4px; }}
QLabel {{ background: transparent; }}
QLabel[role="dim"] {{ color: {C['text_dim']}; }}
QLabel[role="heading"] {{ font-weight: 600; }}
QToolTip {{ background: {C['raised']}; color: {C['text']}; border: 1px solid {C['line']}; padding: 4px; }}
QPushButton, QToolButton {{ background: {C['raised']}; border: 1px solid {C['line']}; border-radius: {RADIUS}px; padding: 4px 10px; }}
QToolButton {{ padding: 4px; background: transparent; border-color: transparent; }}
QPushButton:hover, QToolButton:hover {{ background: {C['line']}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {C['field']}; }}
QPushButton:checked, QToolButton:checked {{ background: {C['active']}; border-color: {C['active_line']}; }}
QPushButton:checked:hover, QToolButton:checked:hover {{ background: #493b26; }}
QPushButton:disabled, QToolButton:disabled {{ color: {C['text_faint']}; }}
QPushButton[role="primary"] {{ background: {C['accent']}; color: {C['accent_text']}; border-color: {C['accent']}; font-weight: 600; }}
QPushButton[role="primary"]:hover {{ background: {C['focus']}; }}
QPushButton[role="primary"]:disabled {{ background: {C['accent_dim']}; color: {C['text_dim']}; }}
QPushButton:focus, QToolButton:focus, QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {C['focus']}; }}
QLineEdit, QAbstractSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{ background: {C['field']}; border: 1px solid {C['line']}; border-radius: {RADIUS}px; padding: 3px 6px; selection-background-color: {C['accent_dim']}; }}
QComboBox QAbstractItemView {{ background: {C['raised']}; border: 1px solid {C['line']}; selection-background-color: {C['active']}; }}
QAbstractItemView {{ background: {C['panel']}; border: none; outline: none; }}
QAbstractItemView::item:selected {{ background: {C['active']}; color: {C['text']}; }}
QTreeView::item, QListWidget::item {{ padding: 3px 4px; }}
#sections {{ background: transparent; }}
#sections::item {{ padding: 6px 10px; border-radius: {RADIUS}px; }}
QHeaderView::section {{ background: {C['raised']}; border: none; border-right: 1px solid {C['line']}; padding: 4px 6px; }}
QMenuBar {{ background: transparent; }}
QMenuBar::item {{ background: transparent; padding: 6px 8px; border-radius: {RADIUS}px; }}
QMenu {{ background: {C['raised']}; }}
QMenu {{ border: 1px solid {C['line']}; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 12px; border-radius: 3px; }}
QMenu::item:selected, QMenuBar::item:selected {{ background: {C['active']}; }}
QMenu::item:disabled {{ color: {C['text_faint']}; }}
QMenu::separator {{ height: 1px; background: {C['line']}; margin: 4px 6px; }}
QTabBar::tab {{ background: transparent; color: {C['text_dim']}; padding: 6px 12px; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {C['text']}; border-bottom-color: {C['accent']}; }}
#cell {{ background: {C['bg']}; }}
#cell::tab {{ background: transparent; border: none; padding: 5px 14px 6px 14px; margin: 3px 0 0 0; font-weight: 600; border-top-left-radius: {RADIUS}px; border-top-right-radius: {RADIUS}px; }}
#cell::tab:hover {{ color: {C['text']}; }}
#cell::tab:selected {{ background: {C['panel']}; color: {C['text']}; }}
QTabWidget {{ background: {C['bg']}; }}
QTabWidget::pane {{ border: none; }}
QScrollArea {{ border: none; }}
QScrollBar {{ background: {C['panel']}; border: none; }}
QScrollBar:vertical {{ width: 10px; }} QScrollBar:horizontal {{ height: 10px; }}
QScrollBar::handle {{ background: {C['line']}; border-radius: 4px; min-height: 24px; min-width: 24px; margin: 1px; }}
QScrollBar::handle:hover {{ background: {C['text_faint']}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: none; width: 0; height: 0; }}
QSlider::groove:horizontal {{ height: 3px; background: {C['line']}; border-radius: 1px; }}
QSlider::sub-page:horizontal {{ background: {C['accent']}; }}
QSlider::handle:horizontal {{ background: {C['text']}; width: 10px; margin: -4px 0; border-radius: 5px; }}
QProgressBar {{ background: {C['field']}; border: 1px solid {C['line']}; border-radius: {RADIUS}px; text-align: center; }}
QProgressBar::chunk {{ background: {C['accent']}; }}
QCheckBox, QRadioButton {{ background: transparent; spacing: 6px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {C['text_faint']}; border-radius: 3px; background: {C['field']}; }}
QCheckBox::indicator:checked {{ background: {C['accent']}; border-color: {C['accent']}; }}
QStatusBar {{ background: {C['bg']}; color: {C['text_dim']}; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ padding: 0 4px; }}
QToolBar {{ background: {C['bg']}; border: none; padding: 0; spacing: 0; }}
#header {{ background: {C['bg']}; min-height: 32px; }}
#header > QWidget {{ background: transparent; }}
QPushButton[role="page"] {{ background: transparent; border: 1px solid transparent; color: {C['text_dim']}; padding: 4px 16px; font-weight: 600; }}
QPushButton[role="page"]:hover {{ color: {C['text']}; background: {C['panel']}; }}
QPushButton[role="page"]:checked {{ color: {C['text']}; background: {C['raised']}; border-color: {C['line']}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QDialogButtonBox {{ dialogbuttonbox-buttons-have-icons: 0; }}
"""


def _glyphs() -> str:
    """Style sheets take pictures only from files, so the tick and the arrow are drawn into the cache."""
    from ..config import cache_dir
    from .icons import pixmap

    folder = cache_dir() / "theme"
    folder.mkdir(parents=True, exist_ok=True)
    for name, ink in (("check", C["accent_text"]), ("chevron_down", C["text_dim"])):
        for ratio, end in ((1.0, ""), (2.0, "@2x")):
            pixmap(name, 14, ink, ratio).save(str(folder / f"{name}{end}.png"))
    at = folder.as_posix()
    return (f'QCheckBox::indicator:checked {{ image: url("{at}/check.png"); }}'
            f'QComboBox::down-arrow {{ image: url("{at}/chevron_down.png"); width: 14px; height: 14px; }}')


def install(app) -> None:
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)  # also darkens the title bar on Windows and Mac
    pal = QPalette()
    for role, name in ((QPalette.Window, "panel"), (QPalette.Base, "field"), (QPalette.Text, "text"),
                       (QPalette.WindowText, "text"), (QPalette.Button, "raised"), (QPalette.ButtonText, "text"),
                       (QPalette.Highlight, "accent_dim"), (QPalette.HighlightedText, "text"),
                       (QPalette.PlaceholderText, "text_faint"), (QPalette.ToolTipBase, "raised"),
                       (QPalette.ToolTipText, "text"), (QPalette.AlternateBase, "raised")):
        pal.setColor(role, color(name))
    app.setPalette(pal)
    try:
        extra = _glyphs()
    except OSError:  # no place to write: Qt's own arrow, and a plain filled box
        extra = ""
    app.setStyleSheet(STYLE + extra)
