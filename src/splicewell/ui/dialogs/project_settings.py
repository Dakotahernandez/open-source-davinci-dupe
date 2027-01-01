"""Settings that travel with the project."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLineEdit, QPushButton, QWidget

from ..formats import (
    SAMPLE_RATES,
    parse_size,
    project_setting,
    rate_choices,
    size_choices,
    size_key,
    timeline_format,
)
from ..services import Services
from ..session import EditorSession
from ..widgets import ChoiceField, NumberField
from .base import Dialog, Form, dim, heading


class ProjectSettingsDialog(Dialog):
    def __init__(self, session: EditorSession, services: Services, parent: QWidget | None = None):
        super().__init__(parent, "Project settings", 480)
        self.session = session
        p = session.project
        fmt = timeline_format(p)
        self.body.addWidget(heading("New timelines"))
        f = Form(130, 240)
        size = (fmt["width"], fmt["height"])
        key = size_key(*size)
        self.size = ChoiceField([*size_choices(), ("custom", "Custom size")], key if key in dict(size_choices()) else "custom")
        self.w = NumberField(size[0], 16, 16384, 2, "px", integer=True)
        self.h = NumberField(size[1], 16, 16384, 2, "px", integer=True)
        self.rate = ChoiceField(rate_choices(), str(fmt["fps"]))
        self.sound = ChoiceField([(r, f"{r / 1000:g} kHz") for r in SAMPLE_RATES], fmt["sample_rate"])
        f.row("Picture size", self.size)
        self._custom = [f.row("Width", self.w), self.w, f.row("Height", self.h), self.h]
        f.row("Frame rate", self.rate)
        f.row("Sound rate", self.sound)
        self.body.addWidget(f)
        self.body.addWidget(dim("Timelines you already have keep their own size and rate. Change those in Timeline settings."))
        self.body.addSpacing(6)
        self.body.addWidget(heading("Sound"))
        g = Form(130, 240)
        self.pan = ChoiceField(((0.0, "No change in the middle"), (-3.0, "3 dB lower in the middle"),
                                (-4.5, "4.5 dB lower in the middle"), (-6.0, "6 dB lower in the middle")),
                               float(project_setting(p, "audio.pan_law")))
        g.row("Panning", self.pan)
        self.body.addWidget(g)
        self.body.addSpacing(6)
        self.body.addWidget(heading("Proxies"))
        g = Form(130, 300)
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        self.proxies = QLineEdit(project_setting(p, "proxy.folder"))
        self.proxies.setPlaceholderText("Beside the project")
        self.proxies.setClearButtonEnabled(True)
        choose = QPushButton("Choose...")
        choose.setAutoDefault(False)
        choose.clicked.connect(lambda _=False: self._choose_folder())
        row.addWidget(self.proxies, 1)
        row.addWidget(choose)
        g.row("Keep them in", box)
        self.body.addWidget(g)
        self.body.addStretch(1)
        self.size.edited.connect(lambda *_a: self._show_custom())
        self._show_custom()
        self.button("Cancel", self.reject)
        self.button("Save", self._apply, primary=True)

    def _choose_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Keep proxies in", self.proxies.text())
        if d:
            self.proxies.setText(d)

    def _show_custom(self) -> None:
        custom = self.size.value() == "custom"
        for w in self._custom:
            w.setVisible(custom)
        if not custom:
            w, h = parse_size(self.size.value())
            self.w.set_value(w)
            self.h.set_value(h)

    def _apply(self) -> None:
        w, h = int(self.w.value()), int(self.h.value())
        new = {"timeline.width": w + w % 2, "timeline.height": h + h % 2, "timeline.fps": Fraction(self.rate.value()),
               "timeline.sample_rate": self.sound.value(), "audio.pan_law": self.pan.value(),
               "proxy.folder": self.proxies.text().strip()}
        old = {k: project_setting(self.session.project, k) for k in new}
        changed = {k: v for k, v in new.items() if v != old[k]}
        if changed:
            self.session.apply("Change project settings", lambda p: replace(p, settings=p.settings | changed))
        self.accept()
