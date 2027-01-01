"""One channel of the mixer: a sound track, or the whole mix."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from ...effects import registry
from ...model import ops
from ...model.params import Animated, evaluate, set_value
from ...model.types import EffectInstance, Timeline, Track, new_id
from ..icons import icon
from ..theme import color
from ..widgets import NumberField
from ..widgets.paths import update_owner
from .bits import FLOOR_DB, TOP_DB, Fader, Knob, Meter

STRIP_W = 96
EFFECT_MIME = "application/x-splicewell-effect"
GROUPS = (  # how the effect menu is ordered
    ("Tone", ("audio.eq", "audio.voice", "audio.telephone")),
    ("Level", ("audio.compressor", "audio.limiter", "audio.gate", "audio.deesser", "audio.ducker", "audio.trim")),
    ("Repair", ("audio.denoise", "audio.dehum")),
    ("Space", ("audio.reverb", "audio.delay", "audio.chorus", "audio.width")),
    ("Character", ("audio.saturation",)),
)


def effect_menu(parent: QWidget, chosen: Callable[[str], None]) -> QMenu:
    """Every sound effect by group. Ones registered elsewhere are listed at the end."""
    menu = QMenu(parent)
    menu.setToolTipsVisible(True)
    seen: set[str] = set()

    def put(d) -> None:
        a = menu.addAction(d.name, lambda i=d.id: chosen(i))
        a.setToolTip(d.description)
        seen.add(d.id)

    def title_row(text: str) -> None:
        label = QLabel(text)
        label.setStyleSheet(f"color: {color('text_faint').name()}; font-size: 10px; padding: 7px 12px 2px 10px; background: transparent;")
        a = QWidgetAction(menu)
        a.setDefaultWidget(label)
        a.setEnabled(False)
        menu.addAction(a)

    for title, ids in GROUPS:
        title_row(title)
        for i in ids:
            d = registry.get(i)
            if d is not None:
                put(d)
    rest = [d for d in registry.all_effects("audio") if d.id not in seen]
    if rest:
        title_row("More")
        for d in rest:
            put(d)
    return menu


class SlotRow(QWidget):
    """One effect: a switch, its name, and a drag to change the order."""

    opened = Signal()
    toggled = Signal()
    menu_wanted = Signal(QPoint)
    dragged = Signal(int)  # rows moved, on release

    def __init__(self, effect: EffectInstance):
        super().__init__()
        self.setFixedHeight(20)
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self._hover = False
        self._press: QPoint | None = None
        self._shift = 0
        self.set_effect(effect)

    def set_effect(self, e: EffectInstance) -> None:
        self.effect = e
        d = registry.get(e.type)
        self.name = d.name if d else e.type
        self.setToolTip(f"{self.name}. Click to open it, click the dot to turn it {'off' if e.enabled else 'on'}, drag to change the order")
        self.setAccessibleName(self.name)
        self.update()

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton:
            if e.position().x() < 18:
                self.toggled.emit()
            else:
                self._press = e.globalPosition().toPoint()

    def mouseMoveEvent(self, e) -> None:
        if self._press is not None:
            dy = e.globalPosition().toPoint().y() - self._press.y()
            n = int(dy / 22 + (0.5 if dy > 0 else -0.5)) if abs(dy) > 8 else 0
            if n != self._shift:
                self._shift = n
                self.setCursor(Qt.ClosedHandCursor if n else Qt.PointingHandCursor)
                self.update()

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self._press is not None:
            self._press = None
            n, self._shift = self._shift, 0
            self.setCursor(Qt.PointingHandCursor)
            self.update()
            if n:
                self.dragged.emit(n)
            else:
                self.opened.emit()

    def contextMenuEvent(self, e) -> None:
        self.menu_wanted.emit(e.globalPos())

    def enterEvent(self, _e) -> None:
        self._hover = True
        self.update()

    def leaveEvent(self, _e) -> None:
        self._hover = False
        self.update()

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        on = self.effect.enabled
        q.setPen(QPen(color("accent" if self._shift else "line"), 1))
        q.setBrush(color("line" if self._hover else "raised" if on else "panel"))
        q.drawRoundedRect(r, 3, 3)
        q.setPen(QPen(color("accent" if on else "text_faint"), 1.2))
        q.setBrush(color("accent") if on else Qt.NoBrush)
        q.drawEllipse(QRectF(6.5, 7, 6, 6))
        f = q.font()
        f.setPixelSize(10)
        q.setFont(f)
        q.setPen(color("text" if on else "text_faint"))
        text = q.fontMetrics().elidedText(self.name, Qt.ElideRight, self.width() - 22)
        q.drawText(QRectF(18, 0, self.width() - 20, 20), Qt.AlignVCenter | Qt.AlignLeft, text)


class _Toggle(QToolButton):
    """A small lettered switch with its own colour when on."""

    def __init__(self, text: str, on: str, tip: str):
        super().__init__()
        self.setText(text)
        self.setCheckable(True)
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.setFixedHeight(20)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setStyleSheet(
            f"QToolButton {{ background: {color('raised').name()}; border: 1px solid {color('line').name()}; padding: 0; font-weight: 600; font-size: 11px;"
            f" color: {color('text_dim').name()}; }}"
            f"QToolButton:hover {{ border-color: {color('text_faint').name()}; }}"
            f"QToolButton:checked {{ background: {color(on).name()}; border-color: {color(on).name()}; color: {color('accent_text').name()}; }}")


class _Title(QLabel):
    renamed = Signal(str)
    menu_wanted = Signal(QPoint)

    def __init__(self):
        super().__init__()
        self.name, self.fixed, self._edit = "", False, None

    def set_name(self, name: str) -> None:
        self.name = name
        self.setText(self.fontMetrics().elidedText(name, Qt.ElideRight, STRIP_W - 16))
        self.setToolTip(name if self.fixed else f"{name}. Double click to rename")

    def mouseDoubleClickEvent(self, _e) -> None:
        if not self.fixed:
            self.begin()

    def begin(self) -> None:
        if self._edit is not None:
            return
        e = self._edit = QLineEdit(self.name, self)
        e.setStyleSheet("padding: 0 2px;")
        e.setGeometry(self.rect())
        e.selectAll()
        e.editingFinished.connect(self._done)
        e.show()
        e.setFocus()

    def _done(self) -> None:
        e, self._edit = self._edit, None
        if e is not None:
            text = e.text().strip()
            e.hide()
            e.deleteLater()
            if text and text != self.name:
                self.renamed.emit(text)

    def contextMenuEvent(self, e) -> None:
        if not self.fixed:
            self.menu_wanted.emit(e.globalPos())


class Strip(QWidget):
    """``track_id`` "" is the master."""

    open_effect = Signal(str, str)  # track id, effect id

    def __init__(self, session, writer, track_id: str):
        super().__init__()
        self.session, self.writer, self.tid = session, writer, track_id
        self.master = track_id == ""
        self.setFixedWidth(STRIP_W + (8 if self.master else 0))
        self.setAcceptDrops(True)
        self._merge = ""
        self._owner = None
        self.rows: list[SlotRow] = []

        self.title = _Title()
        self.title.renamed.connect(self._rename)
        self.title.menu_wanted.connect(self._track_menu)
        self.title.setAlignment(Qt.AlignCenter)
        self.title.setFixedHeight(20)
        self.title.setStyleSheet("font-weight: 600;")
        holder = QWidget()
        holder.setStyleSheet("background: transparent;")
        self._slots = QVBoxLayout(holder)
        self._slots.setContentsMargins(0, 0, 0, 0)
        self._slots.setSpacing(2)
        self.add = QToolButton()
        self.add.setIcon(icon("add", 14))
        self.add.setIconSize(QSize(12, 12))
        self.add.setText("Effect")
        self.add.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.add.setToolTip("Add a sound effect")
        self.add.setFixedHeight(20)
        self.add.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.add.setStyleSheet(f"QToolButton {{ border: 1px dashed {color('line').name()}; padding: 0 4px; font-size: 10px; color: {color('text_dim').name()}; }}"
                               f"QToolButton:hover {{ border-color: {color('text_faint').name()}; }}")
        self.add.clicked.connect(self._add_menu)
        self._slots.addWidget(self.add)
        self._slots.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(holder)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setMinimumHeight(42)
        self.scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget { background: transparent; }")
        self.scroll.verticalScrollBar().setStyleSheet("QScrollBar:vertical { width: 4px; }")

        self.knob = Knob()
        self.knob.pressed.connect(lambda: self._begin("pan"))
        self.knob.edited.connect(lambda v, done: self._edit("pan", v, done))
        self.fader = Fader()
        self.fader.pressed.connect(lambda: self._begin("gain_db"))
        self.fader.edited.connect(lambda v, done: self._edit("gain_db", v, done))
        self.meter = Meter(wide=self.master)
        self.number = NumberField(0.0, FLOOR_DB, 36.0, 0.1, "dB", soft=(-60.0, TOP_DB))
        self.number.setFixedHeight(20)
        self.number.edited.connect(self._typed)
        self.number.reset_requested.connect(lambda: (self._begin("gain_db"), self._edit("gain_db", 0.0, True)))
        level = QHBoxLayout()
        level.setContentsMargins(0, 0, 0, 0)
        level.setSpacing(3)
        level.addStretch(1)
        level.addWidget(self.fader)
        level.addWidget(self.meter)
        level.addStretch(1)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 8, 6, 6)
        lay.setSpacing(4)
        lay.addWidget(self.title)
        lay.addWidget(self.scroll, 2)
        if self.master:
            lay.addSpacing(44)
            self.knob.hide()
        else:
            lay.addWidget(self.knob)
        lay.addLayout(level, 5)
        lay.addWidget(self.number)
        self.write = _Toggle("W", "danger", "Write: what you do with the fader and knob while playing is kept as keyframes")
        self.write.toggled.connect(lambda on: writer.arm(self.tid, on))
        foot = QHBoxLayout()
        foot.setContentsMargins(0, 0, 0, 0)
        foot.setSpacing(2)
        if not self.master:
            self.mute = _Toggle("M", "info", "Mute")
            self.solo = _Toggle("S", "accent", "Solo: hear only tracks with this on. Hold Ctrl to solo just this one")
            self.mute.clicked.connect(lambda on: self._set("Mute track" if on else "Unmute track", muted=on))
            self.solo.clicked.connect(self._solo)
            foot.addWidget(self.mute)
            foot.addWidget(self.solo)
        foot.addWidget(self.write)
        lay.addLayout(foot)

    # ---- project to widgets
    def owner(self) -> Track | Timeline | None:
        tl = self.session.timeline
        return tl if self.master else tl.track(self.tid) if tl else None

    def _param(self, which: str):
        o = self.owner()
        return 0.0 if o is None else o.master_gain_db if self.master else getattr(o, which)

    @property
    def effects(self) -> tuple[EffectInstance, ...]:
        o = self.owner()
        return () if o is None else o.master_effects if self.master else o.effects

    def refresh(self) -> None:
        o = self.owner()
        if o is None:
            return
        if o is not self._owner:
            self._owner = o
            name = "Master" if self.master else o.name
            self.title.fixed = self.master or o.locked
            self.title.set_name(name)
            if not self.master:
                self.mute.setChecked(o.muted)
                self.solo.setChecked(o.solo)
                for w in (self.fader, self.knob, self.number, self.add, self.write):
                    w.setEnabled(not o.locked)
            self._show_effects()
            self.update()
        self.refresh_levels()

    def refresh_levels(self) -> None:
        """Faders and knobs follow their automation."""
        f = self.session.playhead
        g = float(evaluate(self._param("gain_db"), f))
        if not self.fader.busy:
            self.fader.set_value(g)
        if not self.number.busy:
            self.number.set_value(g)
        if not self.master and not self.knob.busy:
            self.knob.set_value(evaluate(self._param("pan"), f))

    def _show_effects(self) -> None:
        effects = [e for e in self.effects if (d := registry.get(e.type)) is None or d.category == "audio"]
        if [r.effect.id for r in self.rows] != [e.id for e in effects]:
            for r in self.rows:
                r.hide()
                r.deleteLater()
            self.rows = []
            for i, e in enumerate(effects):
                r = SlotRow(e)
                r.opened.connect(lambda r=r: self.open_effect.emit(self.tid, r.effect.id))
                r.toggled.connect(lambda r=r: self.toggle_effect(r.effect.id))
                r.menu_wanted.connect(lambda p, r=r: self._slot_menu(r, p))
                r.dragged.connect(lambda n, r=r: self.move_effect(r.effect.id, n))
                self._slots.insertWidget(i, r)
                self.rows.append(r)
        else:
            for r, e in zip(self.rows, effects, strict=True):
                if r.effect is not e:
                    r.set_effect(e)

    # ---- widgets to project
    def _update(self, label: str, fn, merge: str | None = None) -> None:
        self.session.edit_timeline(label, lambda tl: update_owner(tl, self.tid, fn), merge)

    def _set(self, label: str, **changes) -> None:
        self._update(label, lambda t: replace(t, **changes))

    def _rename(self, name: str) -> None:
        self.session.edit_timeline("Rename track", lambda tl: ops.rename_track(tl, self.tid, name))

    def _track_menu(self, at: QPoint) -> None:
        m = QMenu(self)
        m.setAttribute(Qt.WA_DeleteOnClose)
        m.addAction("Rename", self.title.begin)
        moving = isinstance(self._param("gain_db"), Animated) or isinstance(self._param("pan"), Animated)
        clear = m.addAction("Remove written automation", self._clear_automation)
        clear.setEnabled(moving)
        m.addSeparator()
        m.addAction("Remove track", lambda: self.session.edit_timeline("Remove track", lambda tl: ops.remove_track(tl, self.tid)))
        m.popup(at)

    def _clear_automation(self) -> None:
        """Keep the level and pan heard at the playhead."""
        f = self.session.playhead
        self._set("Remove automation", gain_db=float(evaluate(self._param("gain_db"), f)), pan=float(evaluate(self._param("pan"), f)))

    def _solo(self, on: bool) -> None:
        from PySide6.QtWidgets import QApplication

        if QApplication.keyboardModifiers() & Qt.ControlModifier:
            self.session.edit_timeline("Solo only this track", lambda tl: replace(tl, tracks=tuple(
                replace(t, solo=t.id == self.tid) if t.kind == "audio" else t for t in tl.tracks)))
        else:
            self._set("Solo track" if on else "End solo", solo=on)

    def _begin(self, which: str) -> None:
        self._merge = f"mixer-{self.tid}-{which}-{new_id()}"
        self.writer.begin(self.tid, which)

    def _typed(self, v: float, done: bool) -> None:
        if not self._merge:
            self._begin("gain_db")
        self._edit("gain_db", v, done)

    def _edit(self, which: str, v: float, done: bool) -> None:
        label = "Change pan" if which == "pan" else "Change master level" if self.master else "Change track level"
        if which == "gain_db":
            self.number.set_value(v)
            self.fader.set_value(v)
        merge = self._merge or None
        if not self.writer.move(self.tid, which, v, label, merge):
            field = "master_gain_db" if self.master else which
            frame = self.session.playhead

            def fn(o):
                old = getattr(o, field)
                if isinstance(old, Animated) and self.writer.playing:
                    # Playing with write off: move the whole automation instead of leaving a key somewhere.
                    d = v - float(evaluate(old, frame))
                    lim = (-1.0, 1.0) if which == "pan" else (FLOOR_DB, 36.0)
                    return replace(o, **{field: Animated(tuple(replace(k, value=min(max(k.value + d, lim[0]), lim[1])) for k in old.keys))})
                return replace(o, **{field: set_value(old, frame, v)})

            self._update(label, fn, merge)
        if done:
            self.writer.end(self.tid, which, label, merge)
            self.session.end_merge()
            self._merge = ""

    # ---- effects
    def _with_effects(self, label: str, fn) -> None:
        field = "master_effects" if self.master else "effects"
        self._update(label, lambda o: replace(o, **{field: tuple(fn(list(getattr(o, field))))}))

    def add_effect(self, type_id: str) -> None:
        d = registry.get(type_id)
        if d is None or d.category != "audio":
            return
        params = {}
        if type_id == "audio.ducker":  # start with something to listen to
            other = next((t.id for t in self.session.timeline.audio_tracks() if t.id != self.tid and t.clips), "")
            params["source"] = other
        e = EffectInstance(type_id, params)
        self._with_effects(f"Add {d.name.lower()}", lambda es: [*es, e])
        if any(x.id == e.id for x in self.effects):
            self.open_effect.emit(self.tid, e.id)

    def toggle_effect(self, eid: str) -> None:
        self._with_effects("Turn effect on or off", lambda es: [replace(e, enabled=not e.enabled) if e.id == eid else e for e in es])

    def remove_effect(self, eid: str) -> None:
        self._with_effects("Remove effect", lambda es: [e for e in es if e.id != eid])

    def move_effect(self, eid: str, by: int) -> None:
        def go(es: list) -> list:
            i = next((i for i, e in enumerate(es) if e.id == eid), -1)
            if i < 0:
                return es
            e = es.pop(i)
            es.insert(min(max(i + by, 0), len(es)), e)
            return es

        self._with_effects("Move effect", go)

    def _add_menu(self) -> None:
        m = effect_menu(self, self.add_effect)
        m.setAttribute(Qt.WA_DeleteOnClose)
        m.popup(self.add.mapToGlobal(QPoint(0, self.add.height())))

    def _slot_menu(self, row: SlotRow, at: QPoint) -> None:
        eid, i, n = row.effect.id, self.rows.index(row), len(self.rows)
        m = QMenu(self)
        m.setAttribute(Qt.WA_DeleteOnClose)
        m.addAction("Open", lambda: self.open_effect.emit(self.tid, eid))
        m.addAction("Turn off" if row.effect.enabled else "Turn on", lambda: self.toggle_effect(eid))
        m.addSeparator()
        up = m.addAction("Move up", lambda: self.move_effect(eid, -1))
        down = m.addAction("Move down", lambda: self.move_effect(eid, 1))
        up.setEnabled(i > 0)
        down.setEnabled(i < n - 1)
        m.addSeparator()
        m.addAction("Remove", lambda: self.remove_effect(eid))
        m.popup(at)

    # ---- effects dropped from the browser
    @staticmethod
    def _dropped(e) -> str:
        if not e.mimeData().hasFormat(EFFECT_MIME):
            return ""
        try:
            kind = json.loads(bytes(e.mimeData().data(EFFECT_MIME)).decode()).get("type", "")
        except (ValueError, AttributeError):
            return ""
        d = registry.get(kind)
        return kind if d is not None and d.category == "audio" else ""

    def dragEnterEvent(self, e) -> None:
        if self._dropped(e) and self.add.isEnabled():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        kind = self._dropped(e)
        if kind:
            e.acceptProposedAction()
            self.add_effect(kind)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.fillRect(self.rect(), color("panel" if not self.master else "raised", 255 if not self.master else 120))
        tag = getattr(self._owner, "color_tag", "") if not self.master else ""
        q.fillRect(QRectF(0, 0, self.width() - 1, 3), color(tag or ("accent" if self.master else "clip_audio")))
        q.setPen(color("line_soft"))
        q.drawLine(self.width() - 1, 0, self.width() - 1, self.height())
