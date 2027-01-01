"""The shortcut editor: search, change, spot a clash, reset, and share a set of keys as a file."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...config import write_atomic
from ..actions import ActionRegistry, normal
from ..dialogs.base import dim
from ..icons import icon
from ..menus import MENUS
from ..services import Services

FILTER = "Splicewell shortcuts (*.splicekeys)"
MODIFIERS = (Qt.Key_Control, Qt.Key_Shift, Qt.Key_Alt, Qt.Key_Meta, Qt.Key_AltGr)


class KeyCapture(QLineEdit):
    """Shows the next key press as a shortcut. Escape stops, Backspace clears."""

    captured = Signal(str)
    stopped = Signal()

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setPlaceholderText("Press the new keys")
        self.setReadOnly(True)
        self.setAccessibleName("New shortcut")

    def event(self, e: QEvent) -> bool:
        if e.type() == QEvent.ShortcutOverride:  # so that the app's own shortcuts do not fire
            e.accept()
            return True
        if e.type() == QEvent.KeyPress and e.key() in (Qt.Key_Tab, Qt.Key_Backtab):
            self.keyPressEvent(e)
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        k = e.key()
        if k in MODIFIERS or k == Qt.Key_unknown:
            return
        if k == Qt.Key_Escape and e.modifiers() == Qt.NoModifier:
            self.stopped.emit()
        elif k in (Qt.Key_Backspace, Qt.Key_Delete) and e.modifiers() == Qt.NoModifier:
            self.captured.emit("")
        else:
            # The keypad flag would make "+" on the keypad another key than on a laptop.
            seq = QKeySequence(e.keyCombination().toCombined() & ~Qt.KeypadModifier.value)
            self.captured.emit(seq.toString(QKeySequence.PortableText))

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        self.stopped.emit()


def export_keys(actions: ActionRegistry, path: str | Path) -> None:
    """Every command with its shortcut now, so the file also works if a later version has other defaults."""
    keys = {c.id: actions.shortcut(c.id) for c in sorted(actions.commands.values(), key=lambda c: c.id)}
    write_atomic(Path(path), json.dumps({"app": "splicewell", "kind": "shortcuts", "keys": keys}, indent=1).encode())


def import_keys(actions: ActionRegistry, path: str | Path) -> dict[str, str]:
    """The overrides a key file asks for. Raises ValueError with a readable reason."""
    try:
        d = json.loads(Path(path).read_text("utf-8"))
        keys = d["keys"]
        if d.get("kind") != "shortcuts" or not all(isinstance(k, str) and isinstance(v, str) for k, v in keys.items()):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise ValueError(f"{Path(path).name} is not a file with shortcuts.") from None
    return {k: normal(v) for k, v in keys.items() if k not in actions.commands or normal(v) != actions.commands[k].default}


class KeyboardPage(QWidget):
    def __init__(self, services: Services):
        super().__init__()
        self.services, self.actions_ = services, services.actions
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search commands or keys")
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icon("search"), QLineEdit.LeadingPosition)
        self.search.textChanged.connect(self._filter)
        col.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Command", "Shortcut"])
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.Fixed)
        self.tree.header().resizeSection(1, 200)
        self.tree.header().setStretchLastSection(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setAccessibleName("Commands and their shortcuts")
        self.tree.itemActivated.connect(lambda i, _c: self._edit(i))
        self.tree.itemClicked.connect(lambda i, c: self._edit(i) if c == 1 else None)
        self.tree.currentItemChanged.connect(lambda *_a: self._buttons())
        col.addWidget(self.tree, 1)
        self.message = dim("Click a shortcut to change it. Backspace takes it away.")
        self.message.setMinimumHeight(18)
        col.addWidget(self.message)
        row = QHBoxLayout()
        self.reset_one = self._button("Reset", self._reset_one)
        row.addWidget(self.reset_one)
        row.addWidget(self._button("Reset all", self._reset_all))
        row.addStretch(1)
        row.addWidget(self._button("Import...", self._import))
        row.addWidget(self._button("Export...", self._export))
        col.addLayout(row)
        self.items: dict[str, QTreeWidgetItem] = {}
        self._capture: KeyCapture | None = None
        self._fill()

    def _button(self, text: str, fn) -> QPushButton:
        b = QPushButton(text)
        b.setAutoDefault(False)
        b.clicked.connect(lambda _=False: fn())
        return b

    # ---- list
    def _fill(self) -> None:
        self.tree.clear()
        self.items.clear()
        groups: dict[str, list] = {}
        for c in self.actions_.commands.values():
            groups.setdefault(c.menu.split("/")[0] or "Other", []).append(c)
        for name in [*MENUS, *(g for g in groups if g not in MENUS)]:
            if name not in groups:
                continue
            top = QTreeWidgetItem([name])
            top.setFlags(Qt.ItemIsEnabled)
            self.tree.addTopLevelItem(top)
            for c in groups[name]:
                it = QTreeWidgetItem([c.text, ""])
                it.setData(0, Qt.UserRole, c.id)
                top.addChild(it)
                self.items[c.id] = it
            top.setExpanded(True)
        self._show_keys()

    def _show_keys(self) -> None:
        for cid, it in self.items.items():
            it.setText(1, self.actions_[cid].shortcut().toString(QKeySequence.NativeText))
            f = it.font(1)
            f.setBold(cid in self.actions_.overrides)
            it.setFont(1, f)
        self._buttons()

    def _buttons(self) -> None:
        self.reset_one.setEnabled(self._current() in self.actions_.overrides)

    def _current(self) -> str:
        it = self.tree.currentItem()
        return (it.data(0, Qt.UserRole) or "") if it else ""

    def _filter(self, text: str) -> None:
        words = text.lower().split()
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            some = False
            for k in range(top.childCount()):
                it = top.child(k)
                # On a Mac the list shows symbols. Let people type the names of the keys too.
                keys = self.actions_[it.data(0, Qt.UserRole)].shortcut().toString(QKeySequence.PortableText)
                hay = f"{top.text(0)} {it.text(0)} {it.text(1)} {keys} {keys.replace('Ctrl', 'Cmd')}".lower()
                hit = all(w in hay for w in words)
                it.setHidden(not hit)
                some |= hit
            top.setHidden(not some)

    # ---- change one
    def _edit(self, it: QTreeWidgetItem) -> None:
        cid = it.data(0, Qt.UserRole)
        if not cid:
            return
        self._stop()
        cap = self._capture = KeyCapture()
        cap.captured.connect(lambda key: self._chosen(cid, key))
        cap.stopped.connect(self._stop)
        self.tree.setItemWidget(it, 1, cap)
        cap.setFocus()
        self.message.setText("Press the new keys. Escape keeps the old ones.")

    def _stop(self) -> None:
        cap, self._capture = self._capture, None
        if cap is None:
            return
        for it in self.items.values():
            if self.tree.itemWidget(it, 1) is cap:
                cap.blockSignals(True)
                self.tree.removeItemWidget(it, 1)
                break
        self.tree.setFocus()

    def _chosen(self, cid: str, key: str) -> None:
        self._stop()
        self.assign(cid, key)

    def assign(self, cid: str, key: str) -> None:
        """Give ``key`` to a command. The command that had it loses it, and the message says so."""
        key = normal(key)
        other = self.actions_.owner(key, but=cid)
        new = dict(self.actions_.overrides)
        if other:
            new[other.id] = ""
        new[cid] = key
        self._store(new)
        name, native = self.actions_.commands[cid].text, QKeySequence(key).toString(QKeySequence.NativeText)
        if other:
            self.message.setText(f"{native} is now {name}. It was {other.text}, which has no shortcut any more.")
        else:
            self.message.setText(f"{native} is now {name}." if key else f"{name} has no shortcut now.")

    def _store(self, overrides: dict[str, str]) -> None:
        cmds = self.actions_.commands
        overrides = {k: v for k, v in overrides.items() if k not in cmds or v != cmds[k].default}
        self.actions_.set_overrides(overrides)
        self.services.settings.set("keys", self.actions_.overrides)
        self._show_keys()

    def _reset_one(self) -> None:
        cid = self._current()
        if cid:
            self.assign(cid, self.actions_.commands[cid].default)

    def _reset_all(self) -> None:
        self._store({})
        self.message.setText("All shortcuts are back to how they came.")

    # ---- files
    def _export(self) -> None:
        s = self.services.settings
        path, _ = QFileDialog.getSaveFileName(self, "Export shortcuts", f"{s.folder('keys')}/My shortcuts.splicekeys", FILTER)
        if path:
            try:
                export_keys(self.actions_, path)
                s.remember_folder("keys", path)
                self.message.setText(f"Saved {Path(path).name}.")
            except OSError as e:
                self.message.setText(f"Could not save there: {e.strerror or e}.")

    def _import(self) -> None:
        s = self.services.settings
        path, _ = QFileDialog.getOpenFileName(self, "Import shortcuts", s.folder("keys"), FILTER)
        if path:
            try:
                self._store(import_keys(self.actions_, path))
                s.remember_folder("keys", path)
                self.message.setText(f"Shortcuts are now those of {Path(path).name}.")
            except ValueError as e:
                self.message.setText(str(e))
