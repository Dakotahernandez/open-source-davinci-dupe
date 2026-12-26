"""Pieces the inspector pages share: targets, bindings that run an operation, and plain rows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...effects.registry import ParamDef
from ...model.types import Clip, Timeline
from ..icons import icon
from ..widgets import FIELD_H, LABEL_W, NumberField, PathBinding, sync_for
from ..widgets.paths import find_owner
from ..widgets.rows import label_width


@dataclass(frozen=True, slots=True)
class Targets:
    """What the selection means to the inspector, as ids."""

    kind: str = "timeline"  # "clips" | "transition" | "track" | "timeline"
    clips: tuple[str, ...] = ()  # every selected clip
    picture: tuple[str, ...] = ()  # clips on video tracks
    sound: tuple[str, ...] = ()  # clips on sound tracks
    captions: tuple[str, ...] = ()
    generator: tuple[str, ...] = ()  # titles or generators that all use the same effect
    retime: tuple[str, ...] = ()  # one id for each group of linked clips that has a source
    other: str = ""  # transition or track id


def targets_of(tl: Timeline | None, selection: frozenset[str]) -> Targets:
    if tl is None or not selection:
        return Targets()
    picture, sound, captions, clips, gens, trans, tracks = [], [], [], [], [], [], []
    links: set[str] = set()
    retime: list[str] = []
    for t in tl.tracks:
        if t.id in selection:
            tracks.append(t.id)
        for c in t.clips:
            if c.id not in selection:
                continue
            clips.append(c.id)
            {"video": picture, "audio": sound}.get(t.kind, captions).append(c.id)
            if c.generator is not None:
                gens.append(c)
            if c.kind in ("media", "compound") and (not c.link_id or c.link_id not in links):
                links.add(c.link_id)
                retime.append(c.id)
        trans += [x.id for x in t.transitions if x.id in selection]
    if clips:
        if picture and not sound:  # the sound that belongs to a picture clip can be set from it too
            wanted = {c.link_id for t in tl.video_tracks() for c in t.clips if c.id in selection and c.link_id}
            sound = [c.id for t in tl.audio_tracks() for c in t.clips if c.link_id in wanted] if wanted else []
        same = gens and len({g.generator.type for g in gens}) == 1 and len(gens) == len(picture)
        return Targets("clips", tuple(clips), tuple(picture), tuple(sound), tuple(captions), tuple(g.id for g in gens) if same else (), tuple(retime))
    if trans:
        return Targets("transition", other=trans[0])
    if tracks:
        return Targets("track", other=tracks[0])
    return Targets()


class OpBinding(PathBinding):
    """Reads one attribute and writes it through an operation on the timeline.

    A drag always starts again from the timeline it began with, so that rounding and clipping
    at a neighbour do not add up while the value moves.
    """

    def __init__(self, session, ids, path: tuple, write: Callable[[Timeline, str, Any], Timeline], label: str = "",
                 read: Callable[[Any], Any] | None = None):
        super().__init__(session, ids, path, label)
        self._write_op, self._read_op = write, read
        self._base: Timeline | None = None
        self._key: str | None = None

    def items(self):
        if self._read_op is None:
            return super().items()
        out = []
        for i in self.ids():
            _t, owner = find_owner(self.session.timeline, i)
            if owner is not None:
                v = self._read_op(owner)
                if v is not None:
                    out.append((v, self.session.playhead - getattr(owner, "start", 0)))
        return out

    def edit(self, label, fn, merge=None) -> None:
        now = self.session.timeline
        if now is None:
            return
        if merge is None or merge != self._key or self._base is None or self._base.id != now.id:
            self._base, self._key = now, merge
        values = {}
        for i, (p, f) in zip(self.ids(), self.items(), strict=False):
            values[i] = fn(p, f)
        base = self._base

        def go(_tl):
            tl = base
            for i, v in values.items():
                tl = self._write_op(tl, i, v)
            return tl

        self.session.edit_timeline(label, go, merge)


class Page(QScrollArea):
    """A scrolling column of sections."""

    def __init__(self, panel):
        super().__init__()
        self.panel, self.session, self.services = panel, panel.session, panel.services
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.NoFrame)
        self.setFocusPolicy(Qt.NoFocus)
        self.body = QWidget()
        self.body.setMinimumWidth(1)  # always as wide as the panel: rows shrink, nothing is cut off at the side
        self.column = QVBoxLayout(self.body)
        self.column.setContentsMargins(0, 0, 0, 0)
        self.column.setSpacing(0)
        self.column.addStretch(1)
        self.setWidget(self.body)
        self.build()

    def build(self) -> None:
        raise NotImplementedError

    def add(self, w: QWidget) -> QWidget:
        self.column.insertWidget(self.column.count() - 1, w)
        return w

    def retarget(self) -> None:
        """The selection or the project changed. Rows refresh themselves; pages with a structure override this."""

    @property
    def t(self) -> Targets:
        return self.panel.targets

    def bind(self, which: str, *path) -> PathBinding:
        return PathBinding(self.session, lambda: getattr(self.panel.targets, which), path)


class PlainRow(QWidget):
    """A label and anything beside it, lined up with the parameter rows. ``refresh`` keeps it current."""

    def __init__(self, session, label: str, *widgets: QWidget, on_refresh: Callable[[], None] | None = None, tail: int = 78,
                 stretch: bool = True, tooltip: str = ""):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, tail, 0)
        lay.setSpacing(6)
        self.label = QLabel(label)
        self.label.setProperty("role", "dim")
        self.label.setFixedSize(LABEL_W, FIELD_H)
        self.label.setToolTip(tooltip)
        lay.addWidget(self.label, 0, Qt.AlignTop)
        for w in widgets:
            lay.addWidget(w, 1 if stretch else 0)
        if not stretch:
            lay.addStretch(1)
        self._on = on_refresh
        if on_refresh:
            sync_for(session).add(self)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.label.setFixedWidth(label_width(self.width()))

    def refresh(self, playhead_only: bool = False) -> None:
        if not playhead_only and self._on:
            self._on()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.refresh()


def tool(name: str, tip: str, checkable: bool = False, size: int = FIELD_H) -> QToolButton:
    b = QToolButton(checkable=checkable)
    b.setIcon(icon(name, 16))
    b.setIconSize(QSize(16, 16))
    b.setFixedSize(size + 4, size)
    b.setToolTip(tip)
    b.setStyleSheet("padding: 0;")
    return b


def note(text: str) -> QLabel:
    w = QLabel(text)
    w.setWordWrap(True)
    w.setProperty("role", "dim")
    w.setContentsMargins(12, 12, 12, 12)
    w.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
    return w


def num(id_: str, label: str, default: float, lo: float, hi: float, step: float, unit: str = "", tooltip: str = "", kind: str = "float",
        animatable: bool = True) -> ParamDef:
    return ParamDef(id_, label, kind, default, lo, hi, step, unit, tooltip=tooltip, animatable=animatable)


def frames(id_: str, label: str, tooltip: str = "", hi: int = 100_000_000, lo: int = 0) -> ParamDef:
    return ParamDef(id_, label, "int", 0, lo, hi, 1, "frames", animatable=False, tooltip=tooltip)


def time_field(session) -> Callable[[ParamDef], NumberField]:
    """A length in frames, shown and typed as timecode. A plain number counts frames."""
    from ...model.timecode import format_tc, parse_tc

    def rate():
        tl = session.timeline
        return tl.fps if tl else 24

    def read(text: str) -> float | None:
        if not any(ch in text for ch in ":;"):
            return None
        try:
            return parse_tc(text, rate())
        except ValueError:
            return None

    return lambda d: NumberField(d.default, d.min, d.max, 1, integer=True, show=lambda v: format_tc(int(v), rate()), read=read)


def write_fade(name: str, sound: bool) -> Callable[[Timeline, str, Any], Timeline]:
    """Set a fade, held to the clip and to the fade at its other end."""
    from dataclasses import replace

    from ..widgets.paths import update_owner

    other = "fade_out" if name == "fade_in" else "fade_in"

    def write(tl: Timeline, i: str, v: Any) -> Timeline:
        def go(c: Clip) -> Clip:
            o = c.audio if sound else c
            n = max(0, min(int(v), c.duration - getattr(o, other)))
            if n == getattr(o, name):
                return c
            return replace(c, audio=replace(c.audio, **{name: n})) if sound else replace(c, **{name: n})
        return update_owner(tl, i, go)

    return write


