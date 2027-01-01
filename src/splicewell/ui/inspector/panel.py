"""The inspector: settings of whatever is selected on the timeline."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QSizePolicy,
    QStackedWidget,
    QTabBar,
    QVBoxLayout,
    QWidget,
)

from ...effects import registry
from ...model import ops
from ...model.timecode import format_tc
from ...model.types import Clip, Track, Transition
from ..theme import TAGS, color
from ..widgets import BoolField, sync_for
from ..widgets.paths import find_owner, index, is_locked, update_owner
from .clip_pages import AudioPage, VideoPage
from .commands import register
from .common import Page, Targets, targets_of
from .other_pages import (
    CaptionPage,
    EffectsPage,
    FilePage,
    GeneratorPage,
    TimelinePage,
    TrackPage,
    TransitionPage,
)

KIND_NAMES = {"media": "Clip", "title": "Title", "generator": "Generator", "adjustment": "Adjustment layer", "compound": "Compound clip",
              "subtitle": "Subtitle"}
KIND_COLOURS = {"title": "clip_title", "generator": "clip_generator", "adjustment": "clip_adjust", "compound": "clip_compound",
                "subtitle": "clip_subtitle"}
PAGES: dict[str, type[Page]] = {
    "title": GeneratorPage, "video": VideoPage, "audio": AudioPage, "effects": EffectsPage, "caption": CaptionPage, "file": FilePage,
    "transition": TransitionPage, "track": TrackPage, "timeline": TimelinePage,
}


class _Name(QLineEdit):
    """The name, which looks like a heading until it is clicked."""

    def __init__(self):
        super().__init__()
        self.setStyleSheet(
            "QLineEdit { background: transparent; border: 1px solid transparent; padding: 1px 4px; font-weight: 600; font-size: 13px; }"
            f"QLineEdit:hover:!read-only {{ border-color: {color('line').name()}; }}"
            f"QLineEdit:focus:!read-only {{ background: {color('field').name()}; border-color: {color('focus').name()}; }}")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(24)
        self.setFocusPolicy(Qt.ClickFocus)

    def keyPressEvent(self, e) -> None:
        super().keyPressEvent(e)
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
            self.clearFocus()


class Header(QWidget):
    """Name, kind and time of the selection, with its on/off switch."""

    def __init__(self, panel):
        super().__init__()
        self.panel, self.session = panel, panel.session
        self._colour = color("text_faint")
        self._ids: tuple[str, ...] = ()  # the clips whose name is shown
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 7, 12, 7)
        lay.setSpacing(8)
        text = QVBoxLayout()
        text.setSpacing(0)
        self.name, self.info = _Name(), QLabel()
        self.info.setProperty("role", "dim")
        self.info.setContentsMargins(5, 0, 0, 0)
        self.info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        text.addWidget(self.name)
        text.addWidget(self.info)
        lay.addLayout(text, 1)
        self.switch = BoolField(True)
        self.switch.setToolTip("Switch the clip on or off")
        lay.addWidget(self.switch)
        self.name.editingFinished.connect(self._rename)
        self.switch.edited.connect(self._enable)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        q.setPen(Qt.NoPen)
        q.setBrush(self._colour)
        q.drawRoundedRect(QRectF(8, 10, 4, self.height() - 20), 2, 2)

    def minimumSizeHint(self) -> QSize:
        return QSize(180, 52)

    def refresh(self) -> None:
        t, tl = self.panel.targets, self.session.timeline
        one, states, name, info, kind = False, set(), "", "", "text_faint"
        if tl is None:
            name = "No timeline"
        elif t.kind == "clips":
            clips = [c for i in t.clips if isinstance(c := find_owner(tl, i)[1], Clip)]
            if not clips:
                return
            states = {c.enabled for c in clips}
            first = clips[0]
            # A picture and its own sound count as one thing.
            one = len(clips) == 1 or (bool(first.link_id) and all(c.link_id == first.link_id for c in clips))
            locked = any(is_locked(tl, c.id) for c in clips)
            sound = not t.picture and bool(t.sound)
            kind = TAGS.get(first.color_tag) or KIND_COLOURS.get(first.kind, "clip_audio" if sound else "clip_video")
            if one:
                name = first.name
                base = "Sound" if sound else KIND_NAMES.get(first.kind, "Clip")
                info = f"{base}, {format_tc(first.duration, tl.fps)}"
            else:
                name, info = f"{len(clips)} clips", "Changes go to all of them"
            if locked:
                info += ", track locked"
        elif t.kind == "transition":
            _k, tr = find_owner(tl, t.other)
            d = registry.get(tr.type) if isinstance(tr, Transition) else None
            name, info, kind = d.name if d else "Transition", "Transition", "accent"
        elif t.kind == "track":
            _k, tr = find_owner(tl, t.other)
            if isinstance(tr, Track):
                name, info = tr.name, f"{tr.kind.capitalize()} track" + (", locked" if tr.locked else "")
                kind = TAGS.get(tr.color_tag) or {"video": "clip_video", "audio": "clip_audio"}.get(tr.kind, "clip_subtitle")
        else:
            name, info = tl.name, f"{tl.width} x {tl.height}, nothing selected"
        self._colour = color(kind)
        if self._ids != t.clips or not self.name.isModified():
            self._rename()  # a name still being typed belongs to the clip it was typed for
            self._ids = t.clips
            self.name.setText(name)
            self.name.setCursorPosition(0)
        self.name.setReadOnly(not one)
        self.info.setText(info)
        self.info.setToolTip(info)
        self.switch.setVisible(bool(states))
        self.switch.set_mixed(True) if len(states) > 1 else self.switch.set_value(True in states)
        self.update()

    def _rename(self) -> None:
        ids, new = self._ids, self.name.text().strip()
        if not self.name.isModified():
            return
        self.name.setModified(False)
        if not new or not ids:
            self.refresh()
            return

        def go(tl):
            for i in ids:
                tl = update_owner(tl, i, lambda c: c if c.name == new else replace(c, name=new))
            return tl

        self.session.edit_timeline("Rename clip", go)

    def _enable(self, on: bool, _done: bool) -> None:
        ids = self.panel.targets.clips
        self.session.edit_timeline("Switch clip on" if on else "Switch clip off", lambda tl: ops.set_enabled(tl, ids, on))


class InspectorPanel(QWidget):
    def __init__(self, session, services, parent: QWidget | None = None):
        super().__init__(parent)
        self.session, self.services = session, services
        self.targets = Targets()
        self.pages: dict[str, Page] = {}
        self._tab_ids: tuple[str, ...] = ()
        self._chosen: dict[str, str] = {}  # kind of clip -> the tab last picked for it
        self._seen: object = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.header = Header(self)
        lay.addWidget(self.header)
        self.tabs = QTabBar()
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        self.tabs.setUsesScrollButtons(False)
        self.tabs.setElideMode(Qt.ElideRight)
        lay.addWidget(self.tabs)
        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)
        self.setMinimumWidth(320)
        self.tabs.currentChanged.connect(self._tab)
        session.selection_changed.connect(self.retarget)
        session.timeline_changed.connect(lambda _t: self.retarget())
        session.project_opened.connect(self.retarget)
        session.project_changed.connect(self._project)
        self.retarget()

    # ---- what to show
    def _kind(self) -> str:
        t = self.targets
        return "title" if t.generator else "sound" if t.kind == "clips" and not t.picture else t.kind

    def _wanted(self) -> list[tuple[str, str]]:
        t = self.targets
        if t.kind != "clips":
            return [(t.kind, "")]
        out = []
        if t.generator:
            _k, c = find_owner(self.session.timeline, t.generator[0])
            out.append(("title", KIND_NAMES.get(c.kind, "Title")))
        if t.captions:
            out.append(("caption", "Subtitle"))
        if t.picture:
            out += [("video", "Video"), ("effects", "Effects")]
        if t.sound:
            out.append(("audio", "Audio"))
        first = find_owner(self.session.timeline, t.clips[0])[1]
        linked = len({c.media_id for i in t.clips if isinstance(c := find_owner(self.session.timeline, i)[1], Clip)}) == 1
        if linked and self.session.project.media_item(first.media_id):
            out.append(("file", "File"))
        return out

    def retarget(self) -> None:
        self.targets = targets_of(self.session.timeline, self.session.selection)
        want = self._wanted()
        ids = tuple(i for i, _l in want)
        if tuple(want) != self._tab_ids:
            self._tab_ids = tuple(want)
            self.tabs.blockSignals(True)
            while self.tabs.count():
                self.tabs.removeTab(0)
            for i, label in want:
                self.tabs.setTabData(self.tabs.addTab(label), i)
            self.tabs.blockSignals(False)
            self.tabs.setVisible(len(want) > 1)
        pick = self._chosen.get(self._kind(), ids[0])
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(ids.index(pick) if pick in ids else 0)
        self.tabs.blockSignals(False)
        self._show(pick if pick in ids else ids[0])
        self._seen = self._state()

    def _tab(self, index: int) -> None:
        if index >= 0:
            i = self.tabs.tabData(index)
            self._chosen[self._kind()] = i
            self._show(i)

    def show_tab(self, tab: str) -> None:
        ids = [self.tabs.tabData(i) for i in range(self.tabs.count())]
        if tab in ids:
            self.tabs.setCurrentIndex(ids.index(tab))

    def edit_text(self) -> None:
        """Put the cursor in the text of the selected title, with the text selected so that typing replaces it."""
        self.show_tab("title")
        field = next((e for e in self.stack.currentWidget().findChildren(QPlainTextEdit) if e.isEnabled() and not e.isHidden()), None)
        if field is not None:
            field.setFocus()
            field.selectAll()

    @property
    def tab(self) -> str:
        return next((k for k, p in self.pages.items() if p is self.stack.currentWidget()), "")

    def _show(self, tab: str) -> None:
        page = self.pages.get(tab)
        if page is None:
            page = self.pages[tab] = PAGES[tab](self)
            self.stack.addWidget(page)
        page.retarget()
        self.stack.setCurrentWidget(page)
        self.header.refresh()
        sync_for(self.session).refresh()

    def _state(self) -> tuple:
        """The parts of the project the open page depends on. Compared with ``is``."""
        tl, t = self.session.timeline, self.targets
        index(tl)
        if t.kind == "timeline":
            return (tl,)
        # The media list matters to the file page, and settings such as frame rate to all.
        return (self.session.project.media, *(find_owner(tl, i)[1] for i in (*t.clips, *t.sound, t.other) if i), *(tr.locked for tr in tl.tracks))

    def _gained_effect(self, old) -> bool:
        """An effect was just put on the only clip shown, from the browser or by dropping it."""
        tl = old.timeline(self.session.timeline_id)
        if len(self.targets.picture) != 1 or tl is None:
            return False
        was, now = find_owner(tl, self.targets.picture[0])[1], find_owner(self.session.timeline, self.targets.picture[0])[1]
        return isinstance(was, Clip) and isinstance(now, Clip) and len(now.effects) > len(was.effects)

    def _project(self, old, _new) -> None:
        now = self._state()
        if self._seen is not None and len(now) == len(self._seen) and all(a is b for a, b in zip(now, self._seen, strict=True)):
            return
        targets = targets_of(self.session.timeline, self.session.selection)
        if targets != self.targets:
            self.retarget()
            return
        self._seen = now
        if self.tab == "video" and self._gained_effect(old):
            self.show_tab("effects")  # where its settings are
        page = self.pages.get(self.tab)
        if page is not None:
            page.retarget()
        self.header.refresh()

    def sizeHint(self) -> QSize:
        return QSize(380, 520)


def create(session, services) -> QWidget:
    panel = InspectorPanel(session, services)
    panel.commands = register(session, services, panel)
    return panel
