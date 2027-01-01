"""Name, size and frame rate of a new project."""

from __future__ import annotations

from fractions import Fraction

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLineEdit, QVBoxLayout, QWidget

from ..formats import parse_size, rate_choices, size_choices
from ..widgets import ChoiceField, NumberField
from .base import Dialog, Form


class NewProjectForm(QWidget):
    accepted = Signal()

    def __init__(self, settings=None, label_width: int = 90, field_width: int = 230):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.form = f = Form(label_width, field_width)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Untitled")
        self.name.setMaxLength(120)
        self.name.returnPressed.connect(self.accepted)
        self.size = ChoiceField([*size_choices(), ("custom", "Custom size")], "1920x1080")
        self.width_ = NumberField(1920, 16, 16384, 2, "px", integer=True)
        self.height_ = NumberField(1080, 16, 16384, 2, "px", integer=True)
        self.rate = ChoiceField(rate_choices(), "24")
        f.row("Name", self.name)
        f.row("Picture size", self.size)
        self._labels = [f.row("Width", self.width_), f.row("Height", self.height_)]
        f.row("Frame rate", self.rate)
        lay.addWidget(f)
        self.size.edited.connect(self._size_changed)
        self._size_changed()

    def _size_changed(self, *_a) -> None:
        custom = self.size.value() == "custom"
        for w in (self.width_, self.height_, *self._labels):
            w.setVisible(custom)
        if not custom:
            w, h = parse_size(self.size.value())
            self.width_.set_value(w)
            self.height_.set_value(h)

    def values(self) -> tuple[str, dict]:
        """(name, arguments for new_project). Odd sizes are made even, since most video formats need that."""
        w, h = (int(self.width_.value()), int(self.height_.value()))
        return self.name.text().strip() or "Untitled", {
            "width": w + w % 2, "height": h + h % 2, "fps": Fraction(self.rate.value())}


class NewProjectDialog(Dialog):
    def __init__(self, parent=None):
        super().__init__(parent, "New project", 400)
        self.form = NewProjectForm()
        self.body.addWidget(self.form)
        self.button("Cancel", self.reject)
        self.button("Create", self.accept, primary=True)
        self.form.accepted.connect(self.accept)
        self.form.name.setFocus()
