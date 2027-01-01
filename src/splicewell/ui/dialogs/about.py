"""Version, licence, and the open source work inside."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QTextBrowser, QVBoxLayout, QWidget

from ... import APP_NAME, __version__
from ..appicon import icon_image
from .base import Dialog, dim


def third_party() -> str:
    """The list of libraries and their licences, as Markdown. From the packaged app or the source tree."""
    here = Path(__file__).resolve()
    places = [Path(getattr(sys, "_MEIPASS", here.parent)) / "THIRD_PARTY.md",
              Path(getattr(sys, "_MEIPASS", here.parent)) / "docs" / "THIRD_PARTY.md",
              here.parents[4] / "docs" / "THIRD_PARTY.md"]
    for p in places:
        try:
            return p.read_text("utf-8")
        except OSError:
            continue
    return ("Splicewell stands on Python, Qt and PySide6 (LGPL), FFmpeg and PyAV, NumPy, SciPy, wgpu and PortAudio. "
            "Each keeps its own licence.")


class AboutDialog(Dialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, f"About {APP_NAME}", 560)
        self.resize(600, 520)
        row = QHBoxLayout()
        mark = QLabel()
        pm = QPixmap.fromImage(icon_image(144))
        pm.setDevicePixelRatio(2)
        mark.setPixmap(pm)
        words = QVBoxLayout()
        words.setSpacing(2)
        name = QLabel(APP_NAME)
        name.setStyleSheet("font-size: 20px; font-weight: 600;")
        words.addStretch(1)
        words.addWidget(name)
        words.addWidget(dim(f"Version {__version__}"))
        words.addWidget(dim("A free, open source video editor for cutting, grading, mixing and exporting."))
        words.addStretch(1)
        row.addWidget(mark)
        row.addSpacing(10)
        row.addLayout(words, 1)
        self.body.addLayout(row)
        text = QTextBrowser()
        text.setOpenExternalLinks(True)
        text.setMarkdown(third_party())
        text.setAccessibleName("Open source licences")
        text.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.body.addWidget(text, 1)
        self.button("Close", self.accept, primary=True)
