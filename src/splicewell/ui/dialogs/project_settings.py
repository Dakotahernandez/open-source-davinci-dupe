"""Settings that travel with the project."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from typing import Any

from PySide6.QtWidgets import QWidget

from ...model.types import Project
from ..formats import SAMPLE_RATES, parse_size, rate_choices, size_choices, size_key
from ..services import Services
from ..session import EditorSession
from ..widgets import ChoiceField, NumberField
from .base import Dialog, Form, dim, heading

DEFAULTS: dict[str, Any] = {
    "timeline.width": 1920, "timeline.height": 1080, "timeline.fps": Fraction(24), "timeline.sample_rate": 48000,
    "audio.pan_law": 0.0,  # dB in the middle
}


def project_setting(project: Project, key: str) -> Any:
    """The project's own value, else what its first timeline uses, else the default."""
    if key in project.settings:
        return project.settings[key]
    if key.startswith("timeline.") and project.timelines:
        return getattr(project.timelines[0], key.split(".")[1])
    return DEFAULTS.get(key)


def timeline_format(project: Project) -> dict[str, Any]:
    """Arguments for ``new_timeline`` that follow the project's settings."""
    return {k: project_setting(project, f"timeline.{k}") for k in ("width", "height", "fps", "sample_rate")}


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
        self.body.addStretch(1)
        self.size.edited.connect(lambda *_a: self._show_custom())
        self._show_custom()
        self.button("Cancel", self.reject)
        self.button("Save", self._apply, primary=True)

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
               "timeline.sample_rate": self.sound.value(), "audio.pan_law": self.pan.value()}
        old = {k: project_setting(self.session.project, k) for k in new}
        changed = {k: v for k, v in new.items() if v != old[k]}
        if changed:
            self.session.apply("Change project settings", lambda p: replace(p, settings=p.settings | changed))
        self.accept()
