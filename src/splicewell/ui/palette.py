"""Command search: type a few letters of any command and press Enter."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QKeySequence, QPainter
from PySide6.QtWidgets import (
    QFrame,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from .actions import ActionRegistry, Command
from .theme import C, color

ROW = 30
SHOWN = 12


def score(query: str, label: str, where: str = "") -> float:
    """How well ``query`` fits, 0 for not at all. Whole words and word starts beat scattered letters."""
    q, text = query.lower().strip(), label.lower()
    if not q:
        return 1.0
    if text.startswith(q):
        return 100.0 - len(text) * 0.1
    words = q.split()
    parts = text.replace("/", " ").split()
    if all(any(p.startswith(w) for p in parts) for w in words):
        return 80.0 - len(text) * 0.1
    if q in text:
        return 60.0 - len(text) * 0.1
    if all(w in f"{text} {where.lower()}" for w in words):
        return 40.0 - len(text) * 0.1
    i, first = 0, True
    letters, run, best = q.replace(" ", ""), 0, 0
    for k, ch in enumerate(text):
        if i < len(letters) and ch == letters[i]:
            if first and k and text[k - 1] not in " /":
                return 0.0  # a loose match has to begin at a word
            first = False
            i, run = i + 1, run + 1
            best = max(best, run)
        else:
            run = 0
    return 10.0 + best - len(text) * 0.05 if i == len(letters) else 0.0


class _Row(QStyledItemDelegate):
    def sizeHint(self, _o, _i) -> QSize:
        return QSize(100, ROW)

    def paint(self, p: QPainter, o, i) -> None:
        cmd: Command = i.data(Qt.UserRole)
        on = cmd.action.isEnabled()
        p.save()
        if o.state & QStyle.State_Selected:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(color("accent_dim" if on else "line"))
            p.drawRoundedRect(o.rect.adjusted(4, 1, -4, -1), 4, 4)
        r = o.rect.adjusted(14, 0, -14, 0)
        keys = cmd.action.shortcut().toString(QKeySequence.NativeText)
        fm = o.fontMetrics
        kw = fm.horizontalAdvance(keys) + 8 if keys else 0
        p.setPen(color("text_dim"))
        p.drawText(r, Qt.AlignVCenter | Qt.AlignRight, keys)
        where = cmd.menu.replace("/", ", ")
        p.setPen(color("text" if on else "text_faint"))
        name = cmd.action.text().rstrip(".…").replace("&", "")
        p.drawText(r, Qt.AlignVCenter | Qt.AlignLeft, name)
        w = fm.horizontalAdvance(name) + 12
        p.setPen(color("text_dim" if on else "text_faint"))
        p.drawText(QRect(r.left() + w, r.top(), max(0, r.width() - w - kw), r.height()), Qt.AlignVCenter | Qt.AlignLeft, where)
        p.restore()


class Palette(QFrame):
    def __init__(self, window: QWidget, actions: ActionRegistry, settings=None):
        super().__init__(window, Qt.Popup | Qt.FramelessWindowHint)
        self.registry, self.settings = actions, settings
        self.setObjectName("palette")
        self.setStyleSheet(f"#palette {{ background: {C['raised']}; border: 1px solid {C['line']}; }}"
                           "QLineEdit { border: none; background: transparent; padding: 10px 12px; font-size: 14px; }"
                           f"QListWidget {{ background: {C['raised']}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 4)
        lay.setSpacing(0)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("Search commands")
        self.edit.setAccessibleName("Search commands")
        self.edit.installEventFilter(self)
        self.edit.textChanged.connect(self._fill)
        self.list = QListWidget()
        self.list.setItemDelegate(_Row(self.list))
        self.list.setFocusPolicy(Qt.NoFocus)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.itemClicked.connect(self._run)
        lay.addWidget(self.edit)
        lay.addWidget(self.list, 1)

    def open(self) -> None:
        self.registry.refresh()
        self.edit.clear()
        self._fill()
        win = self.parentWidget()
        w = min(560, win.width() - 40)
        self.resize(w, 46 + ROW * SHOWN + 8)
        self.move(win.mapToGlobal(QPoint((win.width() - w) // 2, 64)))
        self.show()
        self.edit.setFocus()

    def matches(self, query: str) -> list[Command]:
        recent = self.settings["palette.recent"] if self.settings else []
        found = []
        for c in self.registry.commands.values():
            if not c.action.isVisible() or c.id == "edit.search_commands":
                continue
            s = score(query, c.action.text().rstrip(".…").replace("&", ""), c.menu)
            if s <= 0:
                continue
            if c.id in recent:
                s += 8 - recent.index(c.id) * 0.5
            if not c.action.isEnabled():
                s -= 30 if query.strip() else 5
            found.append((s, c))
        found.sort(key=lambda x: -x[0])
        return [c for _s, c in found]

    def _fill(self, *_a) -> None:
        self.list.clear()
        for c in self.matches(self.edit.text())[:80]:
            it = QListWidgetItem()
            it.setData(Qt.UserRole, c)
            it.setData(Qt.AccessibleTextRole, c.text)
            self.list.addItem(it)
        self.list.setCurrentRow(0)

    def _run(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        cmd: Command = item.data(Qt.UserRole)
        if not cmd.action.isEnabled():
            return
        self.hide()
        if self.settings:
            rest = [x for x in self.settings["palette.recent"] if x != cmd.id]
            self.settings.set("palette.recent", [cmd.id, *rest][:12])
        cmd.action.trigger()

    def eventFilter(self, _o, e: QEvent) -> bool:
        if e.type() == QEvent.KeyPress:
            k = e.key()
            if k in (Qt.Key_Down, Qt.Key_Up, Qt.Key_PageDown, Qt.Key_PageUp):
                n = self.list.count()
                step = {Qt.Key_Down: 1, Qt.Key_Up: -1, Qt.Key_PageDown: 10, Qt.Key_PageUp: -10}[k]
                if n:
                    row = self.list.currentRow() + step
                    self.list.setCurrentRow(row % n if abs(step) == 1 else min(max(row, 0), n - 1))
                return True
            if k in (Qt.Key_Return, Qt.Key_Enter):
                self._run(self.list.currentItem())
                return True
        return False
