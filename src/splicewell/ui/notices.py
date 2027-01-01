"""Short notes in the corner of the window that never stop the work."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QToolButton, QVBoxLayout, QWidget

from .icons import icon
from .theme import C

WIDTH = 380
KEEP = 4


class Notice(QFrame):
    def __init__(self, parent: Notices, text: str, level: str, action: str, do: Callable[[], object] | None):
        super().__init__(parent)
        self.text, self.count = text, 1
        colour = {"info": C["info"], "warn": C["accent"], "error": C["danger"]}[level]
        self.setObjectName("notice")
        self.setStyleSheet(f"#notice {{ background: {C['raised']}; border: 1px solid {C['line']}; "
                           f"border-left: 3px solid {colour}; border-radius: 4px; }}")
        self.setAccessibleName(text)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 4, 6)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.label, 1)
        if action and do:
            b = QPushButton(action)
            b.clicked.connect(lambda: (parent.drop(self), do()))
            lay.addWidget(b, 0, Qt.AlignVCenter)
        x = QToolButton()
        x.setIcon(icon("close"))
        x.setToolTip("Dismiss")
        x.setAccessibleName("Dismiss")
        x.clicked.connect(lambda: parent.drop(self))
        lay.addWidget(x, 0, Qt.AlignTop)
        if level == "info" and not action:
            QTimer.singleShot(7000, self, lambda: parent.drop(self))


class Notices(QWidget):
    """Sits over the bottom right corner of ``host``."""

    def __init__(self, host: QWidget, below: int = 28):
        super().__init__(host)
        self.below = below
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setStyleSheet("background: transparent;")
        self.items: list[Notice] = []
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(6)
        host.installEventFilter(self)
        self.hide()

    def show_notice(self, text: str, level: str = "warn", action: str = "", do: Callable[[], object] | None = None) -> None:
        for n in self.items:
            if n.text == text:  # the same trouble again: count it, do not pile up
                n.count += 1
                n.label.setText(f"{text} ({n.count} times)")
                self._place()
                return
        while len(self.items) >= KEEP:
            self.drop(self.items[0])
        n = Notice(self, text, level, action, do)
        self.items.append(n)
        self.lay.addWidget(n)
        self._place()

    def drop(self, n: Notice) -> None:
        if n in self.items:
            self.items.remove(n)
            n.hide()
            self.lay.removeWidget(n)
            n.deleteLater()
            self._place()

    def _place(self) -> None:
        self.setVisible(bool(self.items))
        if self.items:
            host = self.parentWidget()
            w = min(WIDTH, host.width() - 24)
            h = -6
            for n in self.items:
                n.setFixedWidth(w)
                n.setFixedHeight(max(36, n.layout().totalHeightForWidth(w)))
                h += n.height() + 6
            self.setGeometry(host.width() - w - 12, host.height() - h - self.below - 8, w, h)
            self.raise_()

    def eventFilter(self, host: QObject, e: QEvent) -> bool:
        if e.type() in (QEvent.Resize, QEvent.Show):
            self._place()
        return False
