"""Which panel goes where. The one file that knows every panel.

A panel module exposes ``create(session, services) -> QWidget``. A panel that is not built
yet is left out of the window altogether: no empty tabs and no dead buttons.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PanelSpec:
    id: str
    title: str
    module: str


PANELS = {p.id: p for p in (
    PanelSpec("library", "Library", "splicewell.ui.library.panel"),
    PanelSpec("effects", "Effects", "splicewell.ui.effects_browser.panel"),
    PanelSpec("source", "Source", "splicewell.ui.viewer.source"),
    PanelSpec("viewer", "Viewer", "splicewell.ui.viewer.program"),
    PanelSpec("inspector", "Inspector", "splicewell.ui.inspector.panel"),
    PanelSpec("subtitles", "Subtitles", "splicewell.ui.subtitles.panel"),
    PanelSpec("timeline", "Timeline", "splicewell.ui.timeline.panel"),
    PanelSpec("keyframes", "Keyframes", "splicewell.ui.keyframes.panel"),
    PanelSpec("grading", "Grading", "splicewell.ui.grading.panel"),
    PanelSpec("nodes", "Nodes", "splicewell.ui.grading.nodes"),
    PanelSpec("scopes", "Scopes", "splicewell.ui.grading.scopes"),
    PanelSpec("stills", "Looks", "splicewell.ui.grading.looks"),
    PanelSpec("mixer", "Mixer", "splicewell.ui.mixer.panel"),
    PanelSpec("loudness", "Loudness", "splicewell.ui.mixer.loudness"),
    PanelSpec("export", "Export", "splicewell.ui.export.panel"),
    PanelSpec("queue", "Render queue", "splicewell.ui.export.queue"),
)}


@dataclass(frozen=True, slots=True)
class PageSpec:
    """Rows of a page from top to bottom. A row is cells left to right; a cell holds tabbed panels."""

    id: str
    title: str
    rows: tuple[tuple[tuple[tuple[str, ...], int], ...], ...]  # ((panel ids), width share)
    heights: tuple[int, ...]


PAGES = (
    PageSpec("edit", "Edit", (((("library", "effects"), 25), (("source", "viewer"), 50), (("inspector", "subtitles"), 25)), ((("timeline", "keyframes"), 100),)), (55, 45)),
    PageSpec("grade", "Grade", (((("stills",), 18), (("viewer",), 52), (("nodes",), 30)), ((("grading", "keyframes"), 68), (("scopes",), 32))), (55, 45)),
    PageSpec("sound", "Sound", (((("library", "effects"), 22), (("viewer",), 40), (("inspector", "loudness"), 38)), ((("timeline",), 60), (("mixer",), 40))), (45, 55)),
    PageSpec("export", "Export", (((("export",), 32), (("viewer",), 42), (("queue",), 26)), ((("timeline",), 100),)), (65, 35)),
)
