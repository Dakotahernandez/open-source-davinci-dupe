"""Builds the menu bar from the command registry."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QMenuBar

from .actions import ActionRegistry, Command

MENUS = ("File", "Edit", "Clip", "Timeline", "Mark", "View", "Playback", "Grade", "Sound", "Help")
# Groups that must come first or last in a menu. The rest follow in the order they were added.
FIRST = {"File": ("new", "open", "save", "import"), "Edit": ("undo", "clipboard"), "View": ("pages",)}
LAST = {"Mark": ("trade",), "File": ("project", "close", "quit"), "Edit": ("find", "settings"), "View": ("layout",),
        "Help": ("diagnostics", "about")}
# Groups shown as a submenu, so that no menu is taller than a small laptop screen.
FOLDED = {("Timeline", "tools"): "Tools", ("Timeline", "tracks"): "Tracks", ("Clip", "nudge"): "Nudge and swap",
          ("Clip", "keys"): "Keyframes", ("Clip", "attributes"): "Attributes",
          ("View", "timeline follow"): "Timeline while playing"}
ROLES = {"file.quit": QAction.QuitRole, "edit.settings": QAction.PreferencesRole, "help.about": QAction.AboutRole}


def _order(menu: str, groups: list[str]) -> list[str]:
    first = [g for g in FIRST.get(menu, ()) if g in groups]
    last = [g for g in LAST.get(menu, ()) if g in groups]
    return first + [g for g in groups if g not in first and g not in last] + last


def _with_letter(name: str, taken: set[str]) -> str:
    """``name`` with the first free letter marked for Alt. Takes that letter."""
    for i, ch in enumerate(name):
        if ch.isalpha() and ch.upper() not in taken:
            taken.add(ch.upper())
            return f"{name[:i]}&{name[i:]}"
    return name


class MenuBuilder(QObject):
    """Keeps ``bar`` in step with the registry. ``dynamic`` fills submenus just before they open."""

    def __init__(self, bar: QMenuBar, registry: ActionRegistry, parent: QObject | None = None):
        super().__init__(parent)
        self.bar, self.registry = bar, registry
        self.menus: dict[str, QMenu] = {}
        self.dynamic: dict[str, tuple[str, str, Callable[[QMenu], None]]] = {}  # after id -> menu, title, fill
        self._later = QTimer(self, singleShot=True, interval=0)
        self._later.timeout.connect(self.build)
        registry.changed.connect(self._later.start)
        registry.keys_changed.connect(self._later.start)

    def add_submenu(self, menu: str, after: str, title: str, fill: Callable[[QMenu], None]) -> None:
        self.dynamic[after] = (menu, title, fill)

    def build(self) -> None:
        self._later.stop()
        self.bar.clear()
        for m in self.menus.values():
            m.deleteLater()
        self.menus.clear()
        by_menu: dict[str, list[Command]] = {}
        for c in self.registry.commands.values():
            if c.menu:
                by_menu.setdefault(c.menu, []).append(c)
        tops = [m for m in MENUS if any(k.split("/")[0] == m for k in by_menu)]
        tops += [m for m in dict.fromkeys(k.split("/")[0] for k in by_menu) if m not in MENUS]
        # A menu that claims Alt and a letter which is also a shortcut makes both stop working.
        keys = (k.toString() for c in self.registry.commands.values() for k in c.action.shortcuts())
        taken = {k[4:].upper() for k in keys if k.startswith("Alt+") and len(k) == 5}
        for top in tops:
            menu = self.menus[top] = QMenu(_with_letter(top, taken), self.bar)
            self._fill(menu, top, by_menu)
            menu.aboutToShow.connect(self.registry.refresh)
            self.bar.addMenu(menu)

    def _fill(self, menu: QMenu, name: str, by_menu: dict[str, list[Command]]) -> None:
        cmds = by_menu.get(name, [])
        subs = [k for k in by_menu if k.startswith(name + "/")]
        was_folded = False
        for i, g in enumerate(_order(name, list(dict.fromkeys(c.group for c in cmds)))):
            folded = FOLDED.get((name, g))
            if i and not (folded and was_folded):
                menu.addSeparator()
            was_folded = bool(folded)
            if folded:
                sub = menu.addMenu(folded)
                sub.addActions([c.action for c in cmds if c.group == g])
                sub.aboutToShow.connect(self.registry.refresh)
                continue
            for c in cmds:
                if c.group != g:
                    continue
                c.action.setMenuRole(ROLES.get(c.id, QAction.NoRole))
                menu.addAction(c.action)
                extra = self.dynamic.get(c.id)
                if extra and extra[0] == name:
                    sub = menu.addMenu(extra[1])
                    sub.aboutToShow.connect(lambda s=sub, fill=extra[2]: fill(s))
                    extra[2](sub)
        if subs:
            menu.addSeparator()
        for k in subs:
            sub = menu.addMenu(k.split("/")[-1])
            self._fill(sub, k, by_menu)
            sub.aboutToShow.connect(self.registry.refresh)
