"""What every dialog shares: margins, a heading, a row of buttons and labelled rows."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def dim(text: str, wrap: bool = True) -> QLabel:
    w = QLabel(text)
    w.setProperty("role", "dim")
    w.setWordWrap(wrap)
    return w


def heading(text: str) -> QLabel:
    w = QLabel(text)
    w.setProperty("role", "heading")
    return w


class Form(QWidget):
    """Labels on the left, fields on the right, an optional hint under each field."""

    def __init__(self, label_width: int = 150, field_width: int = 260):
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(8)
        self.grid.setColumnMinimumWidth(0, label_width)
        self.grid.setColumnStretch(2, 1)
        self.field_width = field_width

    def row(self, label: str, field: QWidget, hint: str = "") -> QLabel:
        r = self.grid.rowCount()
        text = QLabel(label)
        text.setBuddy(field)
        field.setAccessibleName(label)
        if field.maximumWidth() > self.field_width:
            field.setFixedWidth(self.field_width)
        self.grid.addWidget(text, r, 0, Qt.AlignVCenter)
        self.grid.addWidget(field, r, 1, Qt.AlignVCenter | Qt.AlignLeft)
        if hint:
            h = dim(hint)
            h.setContentsMargins(0, 0, 0, 6)
            self.grid.addWidget(h, r + 1, 1, 1, 2)
        return text


class Dialog(QDialog):
    """``body`` is a column to fill, ``buttons`` a row at the foot."""

    def __init__(self, parent: QWidget | None, title: str, width: int = 520):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(width)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 16)
        outer.setSpacing(14)
        self.body = QVBoxLayout()
        self.body.setSpacing(10)
        outer.addLayout(self.body, 1)
        self.buttons = QHBoxLayout()
        self.buttons.setSpacing(8)
        self.buttons.addStretch(1)
        outer.addLayout(self.buttons)

    def button(self, text: str, fn, primary: bool = False, left: bool = False) -> QPushButton:
        b = QPushButton(text)
        b.setMinimumWidth(84)
        if primary:
            b.setProperty("role", "primary")
            b.setDefault(True)
        else:
            b.setAutoDefault(False)
        b.clicked.connect(lambda _=False: fn())
        if left:
            self.buttons.insertWidget(0, b)
        else:
            self.buttons.addWidget(b)
        return b
