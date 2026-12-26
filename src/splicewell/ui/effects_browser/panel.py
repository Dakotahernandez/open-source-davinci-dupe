"""The effects browser: categories, search, favourites and a grid of live previews."""

from __future__ import annotations

import json
from dataclasses import dataclass

from PySide6.QtCore import (
    QAbstractListModel,
    QByteArray,
    QCoreApplication,
    QEvent,
    QMimeData,
    QModelIndex,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QDrag, QFontMetrics, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ...effects import registry
from ...effects.presets import presets_of, split_id
from ..icons import icon, pixmap
from ..theme import C, color
from .apply import MIME, apply_effect
from .previews import FPS, FRAMES, Previews, animates

NAMES = {
    "title": "Titles", "generator": "Generators", "transition": "Transitions", "audio": "Sound effects", "audio_generator": "Sounds",
    "blur": "Blur", "sharpen": "Sharpen", "color": "Colour", "key": "Keying", "stylize": "Stylise", "distort": "Distort",
    "light": "Light", "repair": "Repair", "utility": "Utility",
}
FIRST = ("title", "generator", "transition")
SOUND = ("audio", "audio_generator")
ICONS = {"title": "title", "generator": "image", "transition": "transition", "audio": "audio", "picture": "effects", "fav": "star", "recent": "history",
         "all": "grid"}
RECENTS = 16


@dataclass(frozen=True, slots=True)
class Item:
    id: str  # an effect id or a look's id
    name: str
    category: str
    about: str
    words: str  # everything the search looks through, in lower case


def catalogue() -> list[Item]:
    """Every effect that can be put on the timeline, each followed by its ready-made looks."""
    order = {c: i for i, c in enumerate((*FIRST, *(k for k in NAMES if k not in FIRST and k not in SOUND), *SOUND))}
    out = []
    for d in sorted(registry.all_effects(), key=lambda d: (order.get(d.category, 99), _rank(d), d.name.lower())):
        if d.category == "matte":  # these belong to grade nodes
            continue
        about = d.description
        words = " ".join((d.name, about, d.id.replace(".", " ").replace("_", " "), NAMES.get(d.category, d.category), *d.tags)).lower()
        category = "audio" if d.category == "audio_generator" else d.category
        out.append(Item(d.id, d.name, category, about, words))
        out += [Item(p.id, p.name, category, about, f"{p.name.lower()} {words}") for p in presets_of(d.id)]
    return out


def _rank(d) -> int:
    """The plain, most used ones come first in their category."""
    return {"title.text": 0, "title.lower_third": 1, "generator.solid": 0, "generator.gradient": 1, "transition.dissolve": 0}.get(d.id, 5)


class ItemModel(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[Item] = []

    def set_items(self, items: list[Item]) -> None:
        self.beginResetModel()
        self.items = items
        self.endResetModel()

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.items)

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self.items):
            return None
        it = self.items[index.row()]
        if role == Qt.DisplayRole:
            return it.name
        if role == Qt.ToolTipRole:
            return f"{it.name}\n{it.about}" if it.about else it.name
        if role == Qt.AccessibleDescriptionRole:
            return f"{NAMES.get(it.category, it.category)}. {it.about}"
        return it if role == Qt.UserRole else None

    def flags(self, index: QModelIndex):
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled if index.isValid() else Qt.NoItemFlags

    def mimeTypes(self) -> list[str]:
        return [MIME]

    def mimeData(self, indexes) -> QMimeData:
        m = QMimeData()
        if indexes:
            it = self.items[indexes[0].row()]
            kind, params = split_id(it.id)
            m.setData(MIME, QByteArray(json.dumps({"type": kind, "category": it.category, "look": it.id, "name": it.name, "params": params}).encode()))
            m.setText(it.name)
        return m


NAME_H = 24
PAD = 5


class CardDelegate(QStyledItemDelegate):
    def __init__(self, panel: EffectsPanel):
        super().__init__(panel)
        self.panel = panel

    def sizeHint(self, _opt, _index) -> QSize:
        return self.panel.grid.gridSize()

    @staticmethod
    def picture_rect(cell: QRect) -> QRect:
        w = cell.width() - 2 * PAD
        return QRect(cell.x() + PAD, cell.y() + PAD, w, round(w * 9 / 16))

    def star_rect(self, cell: QRect) -> QRect:
        r = self.picture_rect(cell)
        return QRect(r.right() - 23, r.y() + 3, 21, 21)

    def paint(self, q: QPainter, opt, index) -> None:
        it: Item = index.data(Qt.UserRole)
        p = self.panel
        r = self.picture_rect(opt.rect)
        chosen, hot = bool(opt.state & QStyle.State_Selected), p.grid.hot == it.id
        q.save()
        q.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(r), 4, 4)
        img = p.previews.frame(it.id, p.tick) if hot else None
        img = img or p.previews.still(it.id)
        q.fillPath(shape, color("field"))
        if img is not None:
            q.setClipPath(shape)
            q.drawImage(QRectF(r), img)
            q.setClipping(False)
        elif p.previews.has_no_picture(it.id):
            name = "audio" if it.category.startswith("audio") or it.category == "transition" else "curve" if it.category == "color" else "effects"
            pm = pixmap(name, 28, C["text_dim"])
            q.drawPixmap(QPoint(r.center().x() - 13, r.center().y() - 13), pm)
        if chosen or hot:
            q.setPen(QPen(color("accent" if chosen else "text_faint"), 2 if chosen else 1))
            q.setBrush(Qt.NoBrush)
            q.drawRoundedRect(QRectF(r).adjusted(0, 0, 0, 0), 4, 4)
        fav = it.id in p.favourites
        if fav or hot:
            s = self.star_rect(opt.rect)
            q.setPen(Qt.NoPen)
            q.setBrush(color("bg", 190))
            q.drawEllipse(s)
            q.drawPixmap(s.x() + 3, s.y() + 3, pixmap("star_filled" if fav else "star", 15, C["accent"] if fav else C["text"]))
        q.setPen(color("text" if chosen or hot else "text_dim"))
        box = QRect(r.x() + 1, r.bottom() + 3, r.width() - 2, NAME_H - 5)
        q.setFont(p.font())
        q.drawText(box, Qt.AlignLeft | Qt.AlignVCenter, QFontMetrics(p.font()).elidedText(it.name, Qt.ElideRight, box.width()))
        q.restore()


class Grid(QListView):
    hovered = Signal(str)
    star_clicked = Signal(str)
    chosen = Signal(str)  # Enter or a double click

    def __init__(self, panel: EffectsPanel):
        super().__init__(panel)
        self.panel = panel
        self.hot = ""
        self.setViewMode(QListView.IconMode)
        self.setResizeMode(QListView.Adjust)
        self.setMovement(QListView.Static)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QListView.SingleSelection)
        self.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)  # one that comes and goes would change the columns
        self.setDragEnabled(True)
        self.setDragDropMode(QListView.DragOnly)
        self.setMouseTracking(True)
        self.setAccessibleName("Effects")
        self.verticalScrollBar().setSingleStep(24)
        self._fit(400)

    def _fit(self, width: int) -> None:
        cols = max(1, round(width / 146))
        w = max(width // cols, 60)
        size = QSize(w, round((w - 2 * PAD) * 9 / 16) + PAD + NAME_H)
        if size != self.gridSize():
            self.setGridSize(size)

    def resizeEvent(self, e) -> None:
        self._fit(self.viewport().width() - 1)
        super().resizeEvent(e)

    def item_at(self, pos: QPoint) -> Item | None:
        i = self.indexAt(pos)
        return i.data(Qt.UserRole) if i.isValid() else None

    def _heat(self, id: str) -> None:
        if id != self.hot:
            self.hot = id
            self.hovered.emit(id)
            self.viewport().update()

    def mouseMoveEvent(self, e) -> None:
        it = self.item_at(e.position().toPoint())
        self._heat(it.id if it else "")
        super().mouseMoveEvent(e)

    def leaveEvent(self, e) -> None:
        self._heat("")
        super().leaveEvent(e)

    def mousePressEvent(self, e) -> None:
        i = self.indexAt(e.position().toPoint())
        if e.button() == Qt.LeftButton and i.isValid() and self.itemDelegate().star_rect(self.visualRect(i)).contains(e.position().toPoint()):
            self.star_clicked.emit(i.data(Qt.UserRole).id)
            return
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e) -> None:
        i = self.indexAt(e.position().toPoint())
        if e.button() == Qt.LeftButton and i.isValid():
            if self.itemDelegate().star_rect(self.visualRect(i)).contains(e.position().toPoint()):
                self.star_clicked.emit(i.data(Qt.UserRole).id)
            else:
                self.chosen.emit(i.data(Qt.UserRole).id)

    def keyPressEvent(self, e) -> None:
        i = self.currentIndex()
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and i.isValid():
            self.chosen.emit(i.data(Qt.UserRole).id)
        elif e.key() == Qt.Key_F and not e.modifiers() and i.isValid():
            self.star_clicked.emit(i.data(Qt.UserRole).id)
        elif e.key() == Qt.Key_Up and (not i.isValid() or i.row() < max(1, self.viewport().width() // self.gridSize().width())):
            self.panel.search.setFocus()
        else:
            super().keyPressEvent(e)

    def startDrag(self, _actions) -> None:
        i = self.currentIndex()
        if not i.isValid():
            return
        it: Item = i.data(Qt.UserRole)
        drag = QDrag(self)
        drag.setMimeData(self.model().mimeData([i]))
        img = self.panel.previews.still(it.id)
        pm = QPixmap(128, 72) if img is None else QPixmap.fromImage(img.scaled(128, 72, Qt.IgnoreAspectRatio, Qt.SmoothTransformation))
        if img is None:
            pm.fill(color("raised"))
        q = QPainter(pm)
        q.setPen(QPen(color("accent"), 2))
        q.drawRect(pm.rect().adjusted(1, 1, -1, -1))
        q.end()
        drag.setPixmap(pm)
        drag.setHotSpot(QPoint(24, 40))
        drag.exec(Qt.CopyAction)


class EffectsPanel(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        self.settings = services.settings
        self.previews = Previews(self)
        self.previews.ready.connect(lambda _id: self.grid.viewport().update())
        self.items = catalogue()
        known = {i.id for i in self.items}
        self.favourites = [i for i in self.settings["effects.favourites"] if i in known]
        self.recent = [i for i in self.settings["effects.recent"] if i in known]
        self.tick = 0

        self.search = QLineEdit(placeholderText="Search effects")
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icon("search", 16), QLineEdit.LeadingPosition)
        self.search.setAccessibleName("Search effects")
        self.search.textChanged.connect(self._refill)
        self.search.installEventFilter(self)

        self.tree = QTreeWidget(headerHidden=True, indentation=22, rootIsDecorated=False)
        self.tree.setAccessibleName("Effect categories")
        self.tree.setMinimumWidth(96)
        self.tree.setIconSize(QSize(16, 16))
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tree.setStyleSheet("QTreeWidget::item { height: 26px; }")
        self._fill_tree()
        self.tree.currentItemChanged.connect(lambda *_: self._category_picked())

        self.model = ItemModel(self)
        self.grid = Grid(self)
        self.grid.setModel(self.model)
        self.grid.setItemDelegate(CardDelegate(self))
        self.grid.hovered.connect(self._hover)
        self.grid.star_clicked.connect(self.toggle_favourite)
        self.grid.chosen.connect(self.apply)
        self.grid.setContextMenuPolicy(Qt.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self._menu)
        self.grid.verticalScrollBar().valueChanged.connect(self.previews.forget_waiting)
        self.grid.selectionModel().currentChanged.connect(lambda *_: self._describe())

        self.empty = QLabel(alignment=Qt.AlignCenter, wordWrap=True)
        self.empty.setProperty("role", "dim")
        self.empty.setContentsMargins(24, 24, 24, 24)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(4, 0, 4, 0)
        rl.setSpacing(0)
        rl.addWidget(self.grid, 1)
        rl.addWidget(self.empty, 1)

        self.split = QSplitter(Qt.Horizontal)
        self.split.addWidget(self.tree)
        self.split.addWidget(right)
        self.split.setStretchFactor(1, 1)
        self.split.setCollapsible(1, False)
        self.split.setSizes([124, 300])

        foot = QFrame()
        foot.setFixedHeight(44)
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(10, 4, 8, 4)
        self.about = QLabel()
        self.about.setProperty("role", "dim")
        self.about.setWordWrap(True)
        self.about.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.use = QPushButton("Apply")
        self.use.setToolTip("Add this effect to the selection, or at the playhead (Enter)")
        self.use.clicked.connect(lambda: self.apply(self.current()))
        fl.addWidget(self.about, 1)
        fl.addWidget(self.use)

        top = QHBoxLayout()
        top.setContentsMargins(8, 8, 8, 6)
        top.addWidget(self.search)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addLayout(top)
        lay.addWidget(self.split, 1)
        lay.addWidget(foot)

        self._timer = QTimer(self, interval=1000 // FPS)
        self._timer.timeout.connect(self._step)
        QCoreApplication.instance().aboutToQuit.connect(self.previews.close)
        self._refill()
        self._commands()

    def _commands(self) -> None:
        a = self.services.actions
        a.add("effects.find", "Find an effect", self.focus_search, "Ctrl+Shift+F", "View", "panels")
        a.add("effects.add_title", "Add a title", self._add_title, "Ctrl+Shift+T", "Clip", "add", icon=icon("title"))

    def _add_title(self) -> None:
        if self.apply("title.text"):
            self.services.edit_title(next(iter(self.session.selection)))

    def focus_search(self) -> None:
        w = self.parentWidget()
        while w is not None:  # bring our tab to the front, wherever we are
            p = w.parentWidget()
            tabs = p.parentWidget() if p is not None else None
            if tabs is not None and hasattr(tabs, "setCurrentWidget") and hasattr(tabs, "indexOf") and tabs.indexOf(w) >= 0:
                tabs.setCurrentWidget(w)
                break
            w = p
        if not self.isVisible():
            self.session.page_requested.emit("edit")
        self.search.setFocus()
        self.search.selectAll()

    # ---- categories
    def _fill_tree(self) -> None:
        def row(parent, text: str, key: str, ic: str = "") -> QTreeWidgetItem:
            it = QTreeWidgetItem(parent, [text])
            it.setData(0, Qt.UserRole, key)
            if ic:
                it.setIcon(0, icon(ic, 16))
            return it

        have = {i.category for i in self.items}
        first = row(self.tree, "All", "all", ICONS["all"])
        row(self.tree, "Favourites", "fav", ICONS["fav"])
        row(self.tree, "Recent", "recent", ICONS["recent"])
        for c in FIRST:
            if c in have:
                row(self.tree, NAMES[c], c, ICONS[c])
        kinds = [c for c in (*NAMES, *sorted(have - set(NAMES))) if c in have and c not in FIRST and c not in SOUND]
        if kinds:
            top = row(self.tree, "Picture", "picture", ICONS["picture"])
            for c in kinds:
                row(top, NAMES.get(c, c.capitalize()), c)
            top.setExpanded(True)
        for c, ic in zip(SOUND, ("audio", "note"), strict=True):
            if c in have:
                row(self.tree, NAMES[c], c, ic)
        self.tree.setCurrentItem(first)

    def category(self) -> str:
        it = self.tree.currentItem()
        return it.data(0, Qt.UserRole) if it else "all"

    def show_category(self, key: str) -> None:
        for it in self.tree.findItems("*", Qt.MatchWildcard | Qt.MatchRecursive):
            if it.data(0, Qt.UserRole) == key:
                self.tree.setCurrentItem(it)

    def _category_picked(self) -> None:
        if self.search.text():
            self.search.clear()
        else:
            self._refill()

    # ---- the grid
    def _refill(self) -> None:
        was = self.current()
        words = self.search.text().lower().split()
        if words and self.category() != "all":  # a search looks everywhere
            self.tree.blockSignals(True)
            self.show_category("all")
            self.tree.blockSignals(False)
        key = self.category()
        by = {i.id: i for i in self.items}
        if words:
            found = [i for i in self.items if all(w in i.words for w in words)]
            found.sort(key=lambda i: (not i.name.lower().startswith(words[0]), not all(w in i.name.lower() for w in words)))
        elif key == "fav":
            found = [by[i] for i in self.favourites]
        elif key == "recent":
            found = [by[i] for i in self.recent]
        elif key == "picture":
            found = [i for i in self.items if i.category not in (*FIRST, *SOUND)]
        else:
            found = [i for i in self.items if key in ("all", i.category)]
        self.previews.forget_waiting()
        self.model.set_items(found)
        self.grid.setVisible(bool(found))
        self.empty.setVisible(not found)
        self.empty.setText(f"Nothing matches \u201c{self.search.text().strip()}\u201d" if words else
                           "Point at an effect and click its star to keep it here" if key == "fav" else "Effects you use show up here")
        at = next((r for r, i in enumerate(found) if i.id == was), 0 if words and found else -1)
        if at >= 0:
            self.grid.setCurrentIndex(self.model.index(at))
        self._describe()

    def current(self) -> str:
        i = self.grid.currentIndex() if hasattr(self, "grid") else QModelIndex()
        return i.data(Qt.UserRole).id if i.isValid() else ""

    def _describe(self) -> None:
        i = self.grid.currentIndex()
        it: Item | None = i.data(Qt.UserRole) if i.isValid() else None
        self.use.setEnabled(it is not None)
        self.about.setText((it.about or it.name) if it else "Drag an effect to the timeline, or double click it")

    def _hover(self, id: str) -> None:
        self.tick = 0
        self.previews.hover(id)
        self._timer.start() if id and animates(id) else self._timer.stop()

    def _step(self) -> None:
        film = self.previews.films.get(self.grid.hot, ())
        if film and (self.tick + 1 < len(film) or len(film) == FRAMES):
            self.tick += 1
            self.grid.viewport().update()

    # ---- doing things
    def apply(self, id: str) -> bool:
        if not id or not apply_effect(self.session, id, transition_seconds=self.settings["timeline.transition_seconds"]):
            return False
        self.recent = [id, *(i for i in self.recent if i != id)][:RECENTS]
        self.settings.set("effects.recent", self.recent)
        return True

    def toggle_favourite(self, id: str) -> None:
        self.favourites = [i for i in self.favourites if i != id] if id in self.favourites else [*self.favourites, id]
        self.settings.set("effects.favourites", self.favourites)
        if self.category() == "fav" and not self.search.text():
            self._refill()
        self.grid.viewport().update()

    def _menu(self, pos: QPoint) -> None:
        it = self.grid.item_at(pos)
        if it is None:
            return
        m = QMenu(self)
        m.addAction("Apply").triggered.connect(lambda: self.apply(it.id))
        m.addAction("Remove from favourites" if it.id in self.favourites else "Add to favourites").triggered.connect(lambda: self.toggle_favourite(it.id))
        if it.category == "transition":
            a = m.addAction("Use as the default transition")
            a.setEnabled(self.settings["timeline.transition"] != it.id)
            a.triggered.connect(lambda: self.settings.set("timeline.transition", it.id))
        m.exec(self.grid.viewport().mapToGlobal(pos))

    def eventFilter(self, obj, e) -> bool:
        if obj is self.search and e.type() == QEvent.KeyPress:
            if e.key() in (Qt.Key_Down, Qt.Key_Return, Qt.Key_Enter) and self.model.rowCount():
                if e.key() != Qt.Key_Down:
                    self.apply(self.current())
                    return True
                self.grid.setFocus()
                if not self.grid.currentIndex().isValid():
                    self.grid.setCurrentIndex(self.model.index(0))
                return True
            if e.key() == Qt.Key_Escape and self.search.text():
                self.search.clear()
                return True
        return super().eventFilter(obj, e)

    def hideEvent(self, e) -> None:
        self._timer.stop()
        super().hideEvent(e)

    def closeEvent(self, e) -> None:
        self.previews.close()
        super().closeEvent(e)


def create(session, services) -> QWidget:
    return EffectsPanel(session, services)
