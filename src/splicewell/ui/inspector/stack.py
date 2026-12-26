"""The list of effects on a clip or track: add, reorder, switch off, copy, paste, presets."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

from PySide6.QtCore import QMimeData, QPoint, QRectF, Qt
from PySide6.QtGui import QGuiApplication, QPainter
from PySide6.QtWidgets import (
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ...effects import registry
from ...model.types import EffectInstance
from ..icons import icon
from ..stabilize_row import StabilizeRow
from ..theme import color
from ..widgets import EffectEditor, Section, sync_for
from ..widgets.paths import find_owner, is_locked
from . import edits, presets
from .common import note, tool

EFFECT_DRAG = "application/x-splicewell-effect"
GROUP_NAMES = {"key": "Keying", "utility": "Utility"}
OTHER = ("transition", "generator", "title", "matte", "audio")  # categories that are not a picture effect


def usable(category: str, sound: bool) -> bool:
    return category == "audio" if sound else category not in OTHER


def effects_menu(menu: QMenu, sound: bool, pick: Callable[[str], None]) -> None:
    """Every effect that fits, one submenu for each category, or a flat list for sound."""
    defs = [d for d in registry.all_effects() if usable(d.category, sound)]
    if sound:
        for d in defs:
            menu.addAction(d.name, lambda i=d.id: pick(i))
        return
    subs: dict[str, QMenu] = {}
    for d in defs:
        if d.category not in subs:
            subs[d.category] = menu.addMenu(GROUP_NAMES.get(d.category, d.category.capitalize()))
        subs[d.category].addAction(d.name, lambda i=d.id: pick(i))


def copy_effects(effects: Sequence[EffectInstance]) -> None:
    data = QMimeData()
    data.setData(edits.EFFECTS_MIME, edits.effects_to_json(effects).encode())
    QGuiApplication.clipboard().setMimeData(data)


def copied_effects(sound: bool | None = None) -> tuple[EffectInstance, ...]:
    mime = QGuiApplication.clipboard().mimeData()
    raw = mime.data(edits.EFFECTS_MIME) if mime is not None else b""
    out = edits.effects_from_json(bytes(raw).decode("utf-8", "replace")) if raw else ()
    if sound is None:
        return out
    return tuple(e for e in out if (d := registry.get(e.type)) is None or usable(d.category, sound))


class EffectStack(QWidget):
    """Works on every id from ``ids()``. Several clips can be edited together when their stacks match."""

    def __init__(self, session, services, ids: Callable[[], Sequence[str]], sound: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.session, self.services, self.ids, self.sound = session, services, ids, sound
        self._kind = "sound" if sound else "picture"
        self._cards: list[Section] = []
        self._shape: object = None
        self._mark = -1  # where a dragged effect would land
        self._closed: set[str] = set()
        self._windows: dict[str, QWidget] = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(12, 8, 8, 8)
        row.setSpacing(4)
        if sound:
            head = QLabel("Sound effects")
            head.setProperty("role", "heading")
            row.addWidget(head)
        self.add_button = QPushButton("Add effect")
        self.add_button.setIcon(icon("add", 16))
        self.add_button.clicked.connect(self._add_menu)
        self.copy_button = tool("copy", "Copy all effects")
        self.copy_button.clicked.connect(lambda: copy_effects(self.effects()))
        self.paste_button = tool("paste", "Paste effects")
        self.paste_button.clicked.connect(self.paste)
        self.more = tool("more", "Presets and more")
        self.more.clicked.connect(self._more_menu)
        if sound:
            row.addStretch(1)
            row.addWidget(self.add_button)
        else:
            row.addWidget(self.add_button)
            row.addStretch(1)
        for b in (self.copy_button, self.paste_button, self.more):
            row.addWidget(b)
        lay.addWidget(bar)
        self.list = QVBoxLayout()
        self.list.setSpacing(0)
        lay.addLayout(self.list)
        self.empty = note("")
        self.list.addWidget(self.empty)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.setAcceptDrops(True)
        QGuiApplication.clipboard().dataChanged.connect(self._clipboard)
        sync_for(session).add(self)
        self._clipboard()

    # ---- reading
    def has_any(self) -> bool:
        """Whether there is an effect to add at all."""
        return any(usable(d.category, self.sound) for d in registry.all_effects())

    def _owners(self) -> list:
        tl = self.session.timeline
        return [o for i in self.ids() if (o := find_owner(tl, i)[1]) is not None]

    def effects(self) -> tuple[EffectInstance, ...]:
        o = self._owners()
        return o[0].effects if o else ()

    def matching(self) -> bool:
        return len({tuple(e.type for e in o.effects) for o in self._owners()}) <= 1

    def _clipboard(self) -> None:
        self.paste_button.setEnabled(bool(copied_effects(self.sound)))

    def refresh(self, playhead_only: bool = False) -> None:
        if playhead_only:
            return
        owners = self._owners()
        same = self.matching()
        ids = tuple(self.ids())
        shape = (ids, same, tuple((e.id, e.type) for o in owners for e in o.effects))
        if shape != self._shape:
            self._shape = shape
            self._rebuild(owners, same)
        locked = any(is_locked(self.session.timeline, i) for i in ids)
        self.setEnabled(not locked)
        for n, card in enumerate(self._cards):
            states = {o.effects[n].enabled for o in owners}
            card.set_enabled_state(True in states)
            if len(states) > 1:
                card.switch.set_mixed(True)
        self.copy_button.setEnabled(bool(self.effects()))
        for w in list(self._windows.values()):
            if w.effect() is None:
                w.close()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.refresh()

    def _rebuild(self, owners, same: bool) -> None:
        for c in self._cards:
            self.list.removeWidget(c)
            c.hide()
            c.deleteLater()
        self._cards = []
        effects = owners[0].effects if owners and same else ()
        for n, e in enumerate(effects):
            card = self._card(n, e, len(owners) == 1)
            self.list.addWidget(card)
            self._cards.append(card)
        self.empty.setVisible(not effects)
        self.empty.setText("" if self.sound and same else "No effects yet. Add one here, or drag it from the effects list." if same else
                           "The selected clips have different effects. Select one clip to change its effects.")
        if self.sound and same:
            self.empty.hide()

    def _card(self, n: int, e: EffectInstance, single: bool) -> Section:
        d = registry.get(e.type)
        card = Section(d.name if d else e.type, enable=True, menu=lambda m: self._card_menu(m, n), reset=True, draggable=True,
                       open_=e.id not in self._closed)
        card.effect_id = e.id
        if self.sound and single and d is not None:
            b = card.tool("external", "Open the controls in their own window, with the graph")
            b.clicked.connect(lambda: self.open_window(e.id))
        card.header.setToolTip(((d.description + "\n") if d and d.description else "") + "Drag to change the order")
        editor = EffectEditor(self.session, lambda: self.ids(), ("effects", e.id if single else n))
        if single and e.type == "repair.stabilize":
            card.add(StabilizeRow(self.session, self.services, self.ids()[0], e.id))
        card.add(editor)
        card.editor = editor
        card.opened.connect(lambda on, i=e.id: self._closed.discard(i) if on else self._closed.add(i))
        card.toggled.connect(lambda on: self.set_enabled(n, on))
        card.reset_requested.connect(editor.reset)
        card.header.drag_moved.connect(self._drag)
        card.header.drag_done.connect(lambda p: self._dropped(n, p))
        return card

    # ---- edits
    def _edit(self, label: str, fn) -> None:
        ids = tuple(self.ids())
        self.session.edit_timeline(label, lambda tl: edits.edit_effects(tl, ids, fn))

    def add(self, type_id: str) -> None:
        d = registry.get(type_id)
        if d is not None and usable(d.category, self.sound):
            self._edit(f"Add {d.name.lower()}", lambda fx: fx + (EffectInstance(type_id),))

    def append(self, effects: Sequence[EffectInstance], label: str) -> None:
        if effects:
            self._edit(label, lambda fx: fx + edits.fresh(effects))

    def paste(self) -> None:
        self.append(copied_effects(self.sound), "Paste effects")

    def remove(self, n: int) -> None:
        self._edit("Remove effect", lambda fx: edits.remove_effect(fx, n))

    def move(self, old: int, new: int) -> None:
        self._edit("Reorder effects", lambda fx: edits.move_effect(fx, old, new))

    def set_enabled(self, n: int, on: bool) -> None:
        from dataclasses import replace

        self._edit("Switch effect on" if on else "Switch effect off", lambda fx: edits.replace_effect(fx, n, lambda e: replace(e, enabled=on)))

    def open_window(self, eid: str) -> None:
        """The same window as the mixer's, for an effect on a clip or a track."""
        from ..mixer.fxwindow import EffectWindow

        w = self._windows.get(eid)
        if w is None:
            w = self._windows[eid] = EffectWindow(self.session, self.services, self.ids()[0], eid, self)
            w.closed.connect(lambda: self._windows.pop(eid, None))
            w.adjustSize()
            at = self.mapToGlobal(QPoint(-w.width() - 24, 0))
            screen = self.screen().availableGeometry()
            w.move(max(screen.left() + 8, at.x()), min(max(at.y(), screen.top() + 30), max(screen.top() + 30, screen.bottom() - w.height())))
        w.show()
        w.raise_()

    # ---- menus
    def _popup(self, m: QMenu, under: QWidget) -> None:
        m.exec(under.mapToGlobal(QPoint(0, under.height())))
        m.deleteLater()

    def _add_menu(self) -> None:
        m = QMenu(self)
        effects_menu(m, self.sound, self.add)
        self._popup(m, self.add_button)

    def _card_menu(self, m: QMenu, n: int) -> None:
        fx = self.effects()
        if n >= len(fx):
            return
        m.addAction("Copy", lambda: copy_effects(fx[n : n + 1]))
        m.addAction("Duplicate", lambda: self._edit("Duplicate effect", lambda f: f[: n + 1] + edits.fresh(f[n : n + 1]) + f[n + 1 :]))
        m.addAction("Move up", lambda: self.move(n, n - 1)).setEnabled(n > 0)
        m.addAction("Move down", lambda: self.move(n, n + 2)).setEnabled(n < len(fx) - 1)
        m.addSeparator()
        m.addAction("Save as preset...", lambda: self._save(fx[n : n + 1], registry.get(fx[n].type)))
        m.addSeparator()
        m.addAction("Remove", lambda: self.remove(n))

    def _more_menu(self) -> None:
        m, fx = QMenu(self), self.effects()
        saved = presets.load_all(self._kind)
        if saved:
            use = m.addMenu("Apply preset")
            gone = m.addMenu("Delete preset")
            for name, effects, path in saved:
                use.addAction(name, lambda effects=effects, name=name: self.append(effects, f"Apply {name}"))
                gone.addAction(name, lambda path=path: presets.delete(path))
        m.addAction("Save all as preset...", lambda: self._save(fx)).setEnabled(bool(fx))
        m.addSeparator()
        m.addAction("Remove all effects", lambda: self._edit("Remove all effects", lambda _fx: ())).setEnabled(bool(fx))
        self._popup(m, self.more)

    def _save(self, effects, d=None) -> None:
        name, ok = QInputDialog.getText(self, "Save preset", "Name", text=d.name if d else "")
        if ok and name.strip():
            try:
                presets.save(name, effects, self._kind)
                self.session.status.emit(f"Saved the preset {name.strip()}")
            except OSError as e:
                self.session.status.emit(f"The preset was not saved: {e.strerror or e}")

    # ---- dragging cards
    def _slot(self, y: int) -> int:
        """The place in the stack for a card dropped at height ``y`` of this widget."""
        return sum(y > c.y() + c.height() / 2 for c in self._cards)

    def _drag(self, pos: QPoint) -> None:
        self._show_mark(self._slot(self.mapFromGlobal(pos).y()))

    def _dropped(self, n: int, pos: QPoint) -> None:
        self._show_mark(-1)
        self.move(n, self._slot(self.mapFromGlobal(pos).y()))

    def _show_mark(self, slot: int) -> None:
        if slot != self._mark:
            self._mark = slot
            if not hasattr(self, "_line"):
                self._line = _Line(self)
            if slot < 0 or not self._cards:
                self._line.hide()
                return
            y = self._cards[slot].y() if slot < len(self._cards) else self._cards[-1].geometry().bottom()
            self._line.setGeometry(0, max(0, y - 2), self.width(), 3)
            self._line.show()
            self._line.raise_()

    # ---- drops from the effects list
    def _dragged_type(self, e) -> str:
        raw = bytes(e.mimeData().data(EFFECT_DRAG))
        try:
            t = json.loads(raw)["type"] if raw else ""
        except (ValueError, KeyError, TypeError):
            return ""
        d = registry.get(t)
        return t if d and usable(d.category, self.sound) and self.matching() else ""

    def dragEnterEvent(self, e) -> None:
        if self._dragged_type(e):
            e.acceptProposedAction()

    def dragMoveEvent(self, e) -> None:
        e.acceptProposedAction()
        self._show_mark(self._slot(e.position().toPoint().y()))

    def dragLeaveEvent(self, _e) -> None:
        self._show_mark(-1)

    def dropEvent(self, e) -> None:
        t, at = self._dragged_type(e), self._slot(e.position().toPoint().y())
        self._show_mark(-1)
        if t:
            e.acceptProposedAction()
            self._edit(f"Add {registry.get(t).name.lower()}", lambda fx: fx[:at] + (EffectInstance(t),) + fx[at:])


class _Line(QWidget):
    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.fillRect(QRectF(self.rect()), color("accent"))

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
