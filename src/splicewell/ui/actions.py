"""Every command in the app, with its menu, shortcut and state, in one registry.

Panels add their commands in ``create``. The main window builds menus from it and the
shortcut editor rebinds it, so nothing else sets a QShortcut.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QAction, QKeySequence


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


class ActionRegistry(QObject):
    changed = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.commands: dict[str, Command] = {}

    def add(self, id: str, label: str, fn: Callable[[], object], shortcut: str = "", menu: str = "", group: str = "",
            enabled: Callable[[], bool] | None = None, checkable: bool = False, icon=None) -> QAction:
        """Add or replace a command. ``enabled`` is asked again by ``refresh``."""
        a = QAction(label, self)
        a.setCheckable(checkable)
        if icon is not None:
            a.setIcon(icon)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(lambda _checked=False: fn())
        self.commands[id] = Command(id, label, menu, group, shortcut, a, enabled)
        self.changed.emit()
        return a

    def __getitem__(self, id: str) -> QAction:
        return self.commands[id].action

    def trigger(self, id: str) -> None:
        self.commands[id].action.trigger()

    def refresh(self) -> None:
        for c in self.commands.values():
            if c.enabled is not None:
                c.action.setEnabled(bool(c.enabled()))
