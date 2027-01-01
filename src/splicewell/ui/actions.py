"""Every command in the app, with its menu, shortcut and state, in one registry.

Panels add their commands in ``create``. The main window builds menus from it and the
shortcut editor rebinds it, so nothing else sets a QShortcut.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QAction, QKeySequence

log = logging.getLogger(__name__)


@dataclass(slots=True)
class Command:
    id: str  # "edit.ripple_delete"
    label: str
    menu: str  # "File" "Edit" "Clip" "Timeline" "Mark" "View" "Playback" "Grade" "Sound" "Help", "" for none
    group: str
    default: str  # shortcut text such as "Ctrl+B"; Qt maps Ctrl to Command on a Mac
    action: QAction
    enabled: Callable[[], bool] | None = None
    visible: Callable[[], bool] | None = None
    checked: Callable[[], bool] | None = None

    @property
    def text(self) -> str:
        """The label without its trailing dots."""
        return self.label.rstrip(".…").replace("&", "")


def normal(shortcut: str) -> str:
    """Shortcut text in one spelling, "" when it is not a key."""
    return QKeySequence(shortcut).toString(QKeySequence.PortableText) if shortcut else ""


class ActionRegistry(QObject):
    changed = Signal()  # commands were added or removed
    keys_changed = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.commands: dict[str, Command] = {}
        self.overrides: dict[str, str] = {}  # command id -> shortcut chosen by the person, "" for none

    def add(self, id: str, label: str, fn: Callable[[], object], shortcut: str = "", menu: str = "", group: str = "",
            enabled: Callable[[], bool] | None = None, checkable: bool = False, icon=None,
            visible: Callable[[], bool] | None = None, checked: Callable[[], bool] | None = None) -> QAction:
        """Add or replace a command.

        ``enabled``, ``visible`` and ``checked`` are asked again by ``refresh``: after each edit
        or change of selection, and whenever a menu opens. ``menu`` may name a submenu, as in
        "Clip/Speed".
        """
        a = QAction(label, self)
        a.setObjectName(id)
        a.setCheckable(checkable or checked is not None)
        a.setMenuRole(QAction.NoRole)
        if icon is not None:
            a.setIcon(icon)
        a.triggered.connect(lambda _checked=False: fn())
        old = self.commands.get(id)
        if old is not None:
            old.action.setShortcuts([])
            old.action.deleteLater()
        cmd = Command(id, label, menu, group, normal(shortcut), a, enabled, visible, checked)
        self.commands[id] = cmd
        self._bind(cmd)
        self._refresh_one(cmd, quiet=True)  # the panel may be half made; the window asks again soon
        self.changed.emit()
        return a

    def __getitem__(self, id: str) -> QAction:
        return self.commands[id].action

    def __contains__(self, id: str) -> bool:
        return id in self.commands

    def trigger(self, id: str) -> None:
        self.commands[id].action.trigger()

    # ---- state
    def refresh(self) -> None:
        for c in list(self.commands.values()):
            self._refresh_one(c)

    def _refresh_one(self, c: Command, quiet: bool = False) -> None:
        try:
            if c.enabled is not None:
                c.action.setEnabled(bool(c.enabled()))
            if c.visible is not None:
                c.action.setVisible(bool(c.visible()))
            if c.checked is not None:
                c.action.setChecked(bool(c.checked()))
        except Exception:
            if not quiet:
                log.exception("state of command %s", c.id)

    # ---- shortcuts
    def shortcut(self, id: str) -> str:
        return self.overrides.get(id, self.commands[id].default if id in self.commands else "")

    def _bind(self, c: Command) -> None:
        key = self.shortcut(c.id)
        other = self.owner(key, but=c.id)
        if other and c.id not in self.overrides:
            # Two defaults on one key would make both dead, so the first one keeps it.
            log.warning("shortcut %s of %s is already used by %s", key, c.id, other.id)
            key = ""
        c.action.setShortcuts([QKeySequence(key)] if key else [])

    def owner(self, shortcut: str, but: str = "") -> Command | None:
        """The command that has this shortcut now."""
        key = normal(shortcut)
        if not key:
            return None
        return next((c for c in self.commands.values()
                     if c.id != but and c.action.shortcut().toString(QKeySequence.PortableText) == key), None)

    def set_overrides(self, overrides: dict[str, str]) -> None:
        """Replace all chosen shortcuts at once."""
        self.overrides = {k: normal(v) for k, v in overrides.items() if isinstance(v, str)}
        for c in self.commands.values():
            c.action.setShortcuts([])
        # Chosen keys first, so they win over defaults.
        for c in sorted(self.commands.values(), key=lambda c: c.id not in self.overrides):
            self._bind(c)
        self.keys_changed.emit()
