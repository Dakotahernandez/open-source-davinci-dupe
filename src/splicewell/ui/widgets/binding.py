"""Connects a field to one or more parameters of the project, and keeps rows up to date."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import shiboken6
from PySide6.QtCore import QElapsedTimer, QObject, QTimer, Signal
from PySide6.QtWidgets import QWidget

from ...model.params import Param
from .paths import find_owner, get_path, index, is_locked, local_frame, update_param

REFRESH_MS = 33


@dataclass(frozen=True, slots=True)
class LastParam:
    """The parameter that was changed last, for the "add key" command."""

    owner_ids: tuple[str, ...]
    path: tuple
    label: str


class Sync(QObject):
    """Refreshes rows on the session's signals: only visible ones, and at most 30 times a second
    while the playhead moves. One per session, see :func:`sync_for`."""

    last_changed = Signal()

    def __init__(self, session):
        super().__init__(session)
        self._session = session
        self._rows: weakref.WeakSet[QWidget] = weakref.WeakSet()
        self.last: LastParam | None = None
        self._since = QElapsedTimer()
        self._since.start()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._playhead)
        session.playhead_changed.connect(self._on_playhead)
        session.project_changed.connect(lambda _o, _n: self.refresh())
        session.timeline_changed.connect(lambda _t: self._other())
        session.selection_changed.connect(self._other)

    def add(self, row: QWidget) -> None:
        """``row`` needs ``refresh(playhead_only: bool = False)``."""
        self._rows.add(row)

    def _live(self) -> Iterable[QWidget]:
        for r in list(self._rows):
            if not shiboken6.isValid(r):
                self._rows.discard(r)
            elif r.isVisible():
                yield r

    def refresh(self) -> None:
        for r in self._live():
            r.refresh()

    def _other(self) -> None:
        """Other clips are selected."""
        for r in self._live():
            if hasattr(r, "abandon"):
                r.abandon()
        self.refresh()

    def _on_playhead(self, _f: int) -> None:
        if self._since.elapsed() >= REFRESH_MS and not self._timer.isActive():
            self._playhead()
        elif not self._timer.isActive():
            self._timer.start(REFRESH_MS)

    def _playhead(self) -> None:
        self._since.restart()
        for r in self._live():
            r.refresh(playhead_only=True)

    def set_last(self, last: LastParam) -> None:
        if last != self.last:
            self.last = last
            self.last_changed.emit()


def sync_for(session) -> Sync:
    s = getattr(session, "_widget_sync", None)
    if s is None:
        s = session._widget_sync = Sync(session)
    return s


class Binding:
    """Where a field reads and writes. ``items`` gives (param, local frame) for every target."""

    def items(self) -> list[tuple[Param, float]]:
        raise NotImplementedError

    def edit(self, label: str, fn: Callable[[Param, float], Param], merge: str | None = None) -> None:
        raise NotImplementedError

    def locked(self) -> bool:
        return False

    def go_to(self, delta: float) -> None:
        """Move the playhead by ``delta`` frames (to the next or previous key)."""


class PathBinding(Binding):
    """The same path on every owner id in ``ids()``."""

    def __init__(self, session, ids: Callable[[], Sequence[str]] | Sequence[str], path: tuple, label: str = ""):
        self.session = session
        self._ids = ids if callable(ids) else (lambda: ids)
        self.path = tuple(path)
        self.label = label

    def ids(self) -> tuple[str, ...]:
        return tuple(self._ids())

    def items(self) -> list[tuple[Param, float]]:
        tl, out = self.session.timeline, []
        index(tl)
        for i in self.ids():
            _t, owner = find_owner(tl, i)
            if owner is not None:
                v = get_path(owner, self.path)
                if v is not None:
                    out.append((v, local_frame(owner, self.session.playhead)))
        return out

    def edit(self, label, fn, merge=None) -> None:
        ids, head = self.ids(), self.session.playhead

        def go(tl):
            for i in ids:
                _t, owner = find_owner(tl, i)
                if owner is not None:
                    f = local_frame(owner, head)
                    tl = update_param(tl, i, self.path, lambda p, f=f: fn(p, f))
            return tl

        sync_for(self.session).set_last(LastParam(ids, self.path, self.label or label))
        self.session.edit_timeline(label, go, merge)

    def locked(self) -> bool:
        return any(is_locked(self.session.timeline, i) for i in self.ids())

    def go_to(self, delta: float) -> None:
        self.session.set_playhead(round(self.session.playhead + delta))


class CallBinding(Binding):
    """Plain functions: ``get() -> Param`` and ``set_(param, merge)``. ``frame()`` is the local frame."""

    def __init__(self, session, get: Callable[[], Param], set_: Callable[..., Any], frame: Callable[[], float] | None = None):
        import inspect

        self.session, self._get, self._set = session, get, set_
        self._frame = frame
        try:
            n = len([p for p in inspect.signature(set_).parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
        except (TypeError, ValueError):
            n = 2
        self._takes_merge = n >= 2

    def frame(self) -> float:
        if self._frame:
            return self._frame()
        c = self.session.current_clip()
        return self.session.playhead - (c.start if c else 0)

    def items(self):
        v = self._get()
        return [] if v is None else [(v, self.frame())]

    def edit(self, label, fn, merge=None) -> None:
        old = self._get()
        new = fn(old, self.frame())
        if new is old:
            return
        self._set(new, merge) if self._takes_merge else self._set(new)

    def go_to(self, delta: float) -> None:
        self.session.set_playhead(round(self.session.playhead + delta))
