"""The library panel: bins on the left, clips and timelines on the right, details at the foot."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from fractions import Fraction

from PySide6.QtCore import (
    QItemSelection,
    QItemSelectionModel,
    QItemSelectionRange,
    QPoint,
    QProcess,
    QSize,
    Qt,
    QTimer,
    QUrl,
)
from PySide6.QtGui import QActionGroup, QDesktopServices, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...media.probe import MEDIA_SUFFIXES
from ...media.proxies import SCALES, can_proxy, set_proxy
from ...model.types import MediaItem, new_id
from .. import icons
from ..theme import SPACE, TAGS, C, color
from . import edits
from .cards import CardPainter
from .importer import import_files
from .model import LibraryModel
from .rows import (
    ALL,
    KINDS,
    ROOT,
    SORTS,
    TIMELINES,
    Filter,
    Order,
    Row,
    build,
    details,
    rate_text,
)
from .views import BinTree, GridView, TableView
from .watch import FileWatch

SEQUENCE_RATES = [Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30), Fraction(50), Fraction(60)]


def tool(icon: str, tip: str, checkable: bool = False) -> QToolButton:
    b = QToolButton()
    b.setIcon(icons.icon(icon, 16))
    b.setIconSize(QSize(16, 16))
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.setCheckable(checkable)
    b.setAutoRaise(True)
    b.setFocusPolicy(Qt.TabFocus)
    return b


def swatch(name: str) -> QPixmap:
    pm = QPixmap(12, 12)
    pm.fill(color(name))
    return pm


class Elided(QLabel):
    """Cuts long text short with dots instead of in the middle of a letter."""

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setPen(color("text_dim"))
        q.drawText(self.rect(), Qt.AlignVCenter | Qt.AlignLeft, q.fontMetrics().elidedText(self.text(), Qt.ElideRight, self.width()))


class LibraryPanel(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        self.filter, self.order = Filter(), Order()
        self.place = ROOT
        self.uses = edits.usage(session.project)
        self._syncing = False
        self.setObjectName("library")
        self.setMinimumWidth(200)

        self.cards = CardPainter(services)
        self.cards.active_timeline = session.timeline_id
        self.model = LibraryModel(self._rename, self)
        self.grid = GridView(self.cards, self._dropped)
        self.list = TableView(self.cards, self._dropped)
        for v in (self.grid, self.list):
            v.setModel(self.model)
            v.setAccessibleName("Clips and timelines")
            v.doubleClicked.connect(lambda i: self.open(self.model.row(i)))
            v.customContextMenuRequested.connect(lambda pos, v=v: self._menu(v, pos))
        self.list.setSelectionModel(self.grid.selectionModel())
        self.grid.selectionModel().selectionChanged.connect(self._picked)
        self.list.sort_asked.connect(self._sort_column)

        self.tree = BinTree(self._dropped)
        self.tree.currentItemChanged.connect(lambda *_a: self._tree_moved())
        self.tree.renamed.connect(self._rename_bin)
        self.tree.customContextMenuRequested.connect(self._tree_menu)

        self.views = QStackedWidget()
        self.views.addWidget(self.grid)
        self.views.addWidget(self.list)
        self.empty = self._make_empty()
        self.views.addWidget(self.empty)

        self.split = QSplitter(Qt.Horizontal)
        self.split.addWidget(self.tree)
        self.split.addWidget(self.views)
        self.split.setStretchFactor(0, 0)
        self.split.setStretchFactor(1, 1)
        self.split.setCollapsible(1, False)
        self.split.setSizes([112, 300])
        self.tree.setMinimumWidth(72)

        self.up = tool("chevron_left", "Up one bin")
        self.up.clicked.connect(self._go_up)
        self.title = QLabel()
        self.title.setProperty("role", "dim")
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.foot = Elided()
        self.foot.setProperty("role", "dim")
        self.zoom = QSlider(Qt.Horizontal)
        self.zoom.setRange(84, 260)
        self.zoom.setValue(132)
        self.zoom.setFixedWidth(72)
        self.zoom.setToolTip("Picture size")
        self.zoom.setAccessibleName("Picture size")
        self.zoom.valueChanged.connect(self.grid.set_card_width)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addLayout(self._make_bar())
        path = QHBoxLayout()
        path.setContentsMargins(4, 0, SPACE, 4)
        path.setSpacing(2)
        path.addWidget(self.up)
        path.addWidget(self.title, 1)
        self.path_bar = QWidget()
        self.path_bar.setLayout(path)
        lay.addWidget(self.path_bar)
        lay.addWidget(self.split, 1)
        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background: {C['line']};")
        lay.addWidget(line)
        foot = QHBoxLayout()
        foot.setContentsMargins(SPACE, 3, SPACE, 3)
        foot.addWidget(self.foot, 1)
        foot.addWidget(self.zoom)
        lay.addLayout(foot)

        self.watch = FileWatch(services, self)
        self.watch.changed.connect(self._missing_changed)
        self._paint = QTimer(self, singleShot=True, interval=30)
        self._paint.timeout.connect(self._repaint)
        for signal in (services.thumbs.ready, services.waves.ready, services.proxies.changed):
            signal.connect(self._paint_soon)
        # Timeline edits come many times a second during a drag. Uses are counted when things settle.
        self._count = QTimer(self, singleShot=True, interval=250)
        self._count.timeout.connect(self._recount)

        session.project_changed.connect(self._changed)
        session.project_opened.connect(self._opened)
        session.timeline_changed.connect(self._timeline_changed)
        session.media_selection_changed.connect(self._follow_selection)
        self._add_commands()
        self.refresh()

    # ---- pieces
    def _make_bar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setContentsMargins(SPACE, 6, 6, 6)
        bar.setSpacing(2)
        self.import_button = tool("import", "Import media")
        self.import_button.clicked.connect(self.import_dialog)
        self.bin_button = tool("folder_add", "New bin")
        self.bin_button.clicked.connect(self.new_bin)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search")
        self.search.setAccessibleName("Search the library")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(60)
        self.search.textChanged.connect(lambda t: self.set_filter(text=t))
        self.filter_button = tool("filter", "Filter")
        self.filter_button.clicked.connect(lambda: self._filter_menu().popup(self.filter_button.mapToGlobal(QPoint(0, self.filter_button.height()))))
        self.sort_button = tool("arrow_down", "Sort")
        self.sort_button.clicked.connect(lambda: self._sort_menu().popup(self.sort_button.mapToGlobal(QPoint(0, self.sort_button.height()))))
        self.grid_button = tool("library", "Show as pictures", True)
        self.list_button = tool("list", "Show as a list", True)
        self.grid_button.setChecked(True)
        self.grid_button.clicked.connect(lambda: self.set_list(False))
        self.list_button.clicked.connect(lambda: self.set_list(True))
        bar.addWidget(self.import_button)
        bar.addWidget(self.bin_button)
        bar.addSpacing(4)
        bar.addWidget(self.search, 1)
        bar.addSpacing(4)
        for b in (self.filter_button, self.sort_button, self.grid_button, self.list_button):
            bar.addWidget(b)
        return bar

    def _make_empty(self) -> QWidget:
        from .views import DropMixin

        class Empty(DropMixin, QWidget):
            def dragMoveEvent(self, e) -> None:
                e.acceptProposedAction()

            def dragLeaveEvent(self, e) -> None:
                e.accept()

        w = Empty()
        w.init_drops(self._dropped)
        w.setContextMenuPolicy(Qt.CustomContextMenu)
        w.customContextMenuRequested.connect(lambda pos: self._place_menu().popup(w.mapToGlobal(pos)))
        lay = QVBoxLayout(w)
        lay.addStretch(1)
        self.empty_text = QLabel(alignment=Qt.AlignCenter, wordWrap=True)
        self.empty_text.setProperty("role", "dim")
        self.empty_button = QPushButton()
        self.empty_button.clicked.connect(self._empty_pressed)
        lay.addWidget(self.empty_text)
        lay.addSpacing(6)
        lay.addWidget(self.empty_button, 0, Qt.AlignCenter)
        lay.addStretch(1)
        return w

    def _add_commands(self) -> None:
        a = self.services.actions
        some = lambda: any(r.kind == "media" for r in self.selected())  # noqa: E731
        a.add("file.import", "Import media...", self.import_dialog, "Ctrl+I", "File", "import")
        a.add("file.import_folder", "Import folder...", self.import_folder, "", "File", "import")
        a.add("file.new_bin", "New bin", self.new_bin, "", "File", "import")
        a.add("timeline.from_clips", "New timeline from library selection", self.new_timeline, "", "Timeline", "new", enabled=some)
        a.refresh()

    # ---- contents
    def refresh(self) -> None:
        p = self.session.project
        if self.place not in (ALL, TIMELINES, ROOT) and not any(b.id == self.place for b in p.bins):
            self.place = ROOT
        keep = {(r.kind, r.id) for r in self.selected()}
        self.tree.fill(p, self.place)
        rows = build(p, self.place, self.filter, self.order, self.uses, self.watch.missing)
        if self.model.set_rows(rows):
            self.select({i for _k, i in keep}, scroll=False)
        self.watch.follow([m.path for m in p.media] + [m.proxy_path for m in p.media if m.proxy_path])
        self._show_place(rows)
        self._show_details()
        self.list.setColumnHidden(5, self.place == TIMELINES)

    def _show_place(self, rows: list[Row]) -> None:
        names = {ALL: "All media", TIMELINES: "Timelines", ROOT: ""}
        text = names[self.place] if self.place in names else edits.bin_path(self.session.project, self.place)
        inside = self.place not in names
        self.up.setVisible(inside)
        self.title.setText(text if not self.filter.active else f"Found {len(rows)}" + (f" in {text}" if text else ""))
        self.path_bar.setVisible(inside or self.filter.active)
        n = self.filter.count
        self.filter_button.setIcon(icons.icon("filter", 16) if not n else icons.QIcon(icons.pixmap("filter", 16, C["accent"])))
        self.filter_button.setToolTip(f"Filter, {n} on" if n else "Filter")
        self.sort_button.setIcon(icons.icon("arrow_down" if self.order.down else "arrow_up", 16))
        self.sort_button.setToolTip(f"Sorted by {SORTS[self.order.key].lower()}")
        columns = {"name": 0, "length": 1, "size": 2, "uses": 5, "date": 6}
        h = self.list.header()
        h.setSortIndicator(columns.get(self.order.key, -1), Qt.DescendingOrder if self.order.down else Qt.AscendingOrder)
        self.grid.hint = "" if self.session.project.media or self.filter.active or self.place not in (ROOT, ALL) else \
            "Drop files or folders here"
        if rows:
            self.views.setCurrentWidget(self.list if self.list_button.isChecked() else self.grid)
        else:
            if self.filter.active:
                self.empty_text.setText("Nothing matches the search and filters.")
                self.empty_button.setText("Clear search and filters")
            elif self.place == TIMELINES:
                self.empty_text.setText("This project has no timelines.")
                self.empty_button.setText("New timeline")
            else:
                self.empty_text.setText("Drop files or folders here.")
                self.empty_button.setText("Import media")
            self.views.setCurrentWidget(self.empty)
        self.zoom.setVisible(self.views.currentWidget() is self.grid)

    def _empty_pressed(self) -> None:
        if self.filter.active:
            self.clear_filter()
        elif self.place == TIMELINES:
            self.empty_timeline()
        else:
            self.import_dialog()

    def _show_details(self) -> None:
        rows = self.selected()
        if rows:
            self.foot.setText(details(rows))
        else:
            n = len(self.model.rows)
            self.foot.setText(f"{n} item{'s' * (n != 1)}" if n else "")
        self.foot.setToolTip("\n".join([rows[0].name, self.foot.text()]) if len(rows) == 1 else "")

    def _changed(self, old, new) -> None:
        if old.timelines is not new.timelines:
            self._count.start()
        if old.media is not new.media or old.bins is not new.bins or \
                [(t.id, t.name) for t in old.timelines] != [(t.id, t.name) for t in new.timelines]:
            self.refresh()

    def _timeline_changed(self, tid: str) -> None:
        self.cards.active_timeline = tid
        self._repaint()

    def _recount(self) -> None:
        p = self.session.project
        uses = edits.usage(p)
        if uses != self.uses:
            self.uses = uses
            self.refresh()
        else:  # only the drawings of the timelines may have changed
            self.model.set_rows([replace(r, obj=p.timeline(r.id) or r.obj) if r.kind == "timeline" else r for r in self.model.rows])
            self._show_details()

    def _opened(self) -> None:
        self.place = ROOT
        self.uses = edits.usage(self.session.project)
        self.refresh()

    def _missing_changed(self) -> None:
        lost = [m.id for m in self.session.project.media if m.proxy_path and m.proxy_path in self.watch.missing]
        if lost:  # someone cleared the proxy folder: go back to the originals rather than show black
            self.session.apply("Drop missing proxies", lambda p: edits.change_media(p, lost, proxy_path=""))
            self.session.status.emit(f"{len(lost)} prox{'ies are' if len(lost) != 1 else 'y is'} gone, so the original{'s are' if len(lost) != 1 else ' is'} used")
        self.refresh()
        self._repaint()

    def _paint_soon(self, _which: str = "") -> None:
        if not self._paint.isActive():
            self._paint.start()

    def _repaint(self) -> None:
        w = self.views.currentWidget()
        if w is not self.empty:
            w.viewport().update()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.watch.active(True)

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        self.watch.active(False)

    # ---- place, filter, order
    def go(self, place: str) -> None:
        if place != self.place:
            self.place = place
            self.grid.clearSelection()
            self.refresh()
            for v in (self.grid, self.list):
                v.scrollToTop()

    def _tree_moved(self) -> None:
        if not self.tree._filling:
            QTimer.singleShot(0, self, lambda: self.go(self.tree.place()))

    def _go_up(self) -> None:
        b = next((b for b in self.session.project.bins if b.id == self.place), None)
        self.go(b.parent_id if b else ROOT)

    def set_filter(self, **changes) -> None:
        f = Filter(**({k: getattr(self.filter, k) for k in Filter.__slots__} | changes))
        if f != self.filter:
            self.filter = f
            self.refresh()

    def clear_filter(self) -> None:
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.filter = Filter()
        self.refresh()

    def set_order(self, key: str, down: bool) -> None:
        self.order = Order(key, down)
        self.refresh()

    def _sort_column(self, column: str) -> None:
        key = {"rate": "size", "format": "kind"}.get(column, column)
        self.set_order(key, not self.order.down if key == self.order.key else False)

    def set_list(self, on: bool) -> None:
        self.list_button.setChecked(on)
        self.grid_button.setChecked(not on)
        self.refresh()
        self.select({r.id for r in self.selected()})  # the grid selects names only, the list whole rows

    def _filter_menu(self) -> QMenu:
        m = QMenu(self)
        f = self.filter

        def flip(field: str, value: str):
            have = getattr(self.filter, field)
            self.set_filter(**{field: have - {value} if value in have else have | {value}})

        for k, label in KINDS.items():
            a = m.addAction(label, lambda k=k: flip("kinds", k))
            a.setCheckable(True)
            a.setChecked(k in f.kinds)
        m.addSeparator()
        rating = m.addMenu("Rating")
        group = QActionGroup(rating)
        for n in range(6):
            a = rating.addAction("Any" if not n else f"{n} star{'s' * (n != 1)}" + (" or more" if n < 5 else ""),
                                 lambda n=n: self.set_filter(rating=n))
            a.setCheckable(True)
            a.setChecked(n == f.rating)
            group.addAction(a)
        tags = m.addMenu("Colour tag")
        for t in TAGS:
            a = tags.addAction(t.capitalize(), lambda t=t: flip("tags", t))
            a.setIcon(icons.QIcon(swatch(t)))
            a.setCheckable(True)
            a.setChecked(t in f.tags)
        m.addSeparator()
        for value, label in ((True, "Used on a timeline"), (False, "Not used yet")):
            a = m.addAction(label, lambda v=value: self.set_filter(used=None if self.filter.used == v else v))
            a.setCheckable(True)
            a.setChecked(f.used is value)
        a = m.addAction("File missing", lambda: self.set_filter(missing=not self.filter.missing))
        a.setCheckable(True)
        a.setChecked(f.missing)
        m.addSeparator()
        m.addAction("Clear filters", self.clear_filter).setEnabled(f.active)
        m.setAttribute(Qt.WA_DeleteOnClose)
        return m

    def _sort_menu(self) -> QMenu:
        m = QMenu(self)
        keys = QActionGroup(m)
        for k, label in SORTS.items():
            a = m.addAction(label, lambda k=k: self.set_order(k, self.order.down))
            a.setCheckable(True)
            a.setChecked(k == self.order.key)
            keys.addAction(a)
        m.addSeparator()
        ways = QActionGroup(m)
        for down, label in ((False, "Ascending"), (True, "Descending")):
            a = m.addAction(label, lambda d=down: self.set_order(self.order.key, d))
            a.setCheckable(True)
            a.setChecked(down == self.order.down)
            ways.addAction(a)
        m.setAttribute(Qt.WA_DeleteOnClose)
        return m

    # ---- selection
    def selected(self) -> list[Row]:
        # Ranges, not indexes: a selection of thousands is one range.
        rows = {i for r in self.grid.selectionModel().selection() for i in range(r.top(), r.bottom() + 1)}
        return [self.model.rows[i] for i in sorted(rows) if i < len(self.model.rows)]

    def select(self, ids, scroll: bool = True) -> None:
        ids = set(ids)
        s = QItemSelection()
        first = begin = None
        last_column = self.model.columnCount() - 1
        for i, r in enumerate([*self.model.rows, None]):
            if r is not None and r.id in ids:
                begin = i if begin is None else begin
            elif begin is not None:
                s.append(QItemSelectionRange(self.model.index(begin, 0), self.model.index(i - 1, last_column)))
                first = first if first is not None else self.model.index(begin, 0)
                begin = None
        self._syncing = True
        self.grid.selectionModel().select(s, QItemSelectionModel.ClearAndSelect)
        self._syncing = False
        if first is not None:
            self.grid.selectionModel().setCurrentIndex(first, QItemSelectionModel.NoUpdate)
            if scroll:
                self.grid.scrollTo(first)
                self.list.scrollTo(first)
        self._picked()

    def _picked(self, *_a) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.session.set_media_selection(r.id for r in self.selected() if r.kind == "media")
        self._syncing = False
        self._show_details()
        self.services.actions.refresh()

    def _follow_selection(self) -> None:
        """Someone else chose media, for example an import or "find in library"."""
        if self._syncing:
            return
        ids = set(self.session.media_selection)
        if ids and ids != {r.id for r in self.selected() if r.kind == "media"}:
            items = [m for m in self.session.project.media if m.id in ids]
            if items and not ids <= {r.id for r in self.model.rows}:
                if self.filter.active:
                    self.clear_filter()
                bins = {m.bin_id for m in items}
                if self.place != ALL and self.place not in bins:
                    # Several bins came in together: show the bin that holds them.
                    self.go(bins.pop() if len(bins) == 1 else ROOT)
            self.select(ids)

    # ---- commands
    def import_dialog(self) -> None:
        kinds = " ".join(f"*{s}" for s in sorted(MEDIA_SUFFIXES))
        start = self.services.settings.folder("media")
        files, _f = QFileDialog.getOpenFileNames(self.window(), "Import media", start, f"Media ({kinds});;All files (*)")
        if files:
            self.services.settings.remember_folder("media", files[0])
            self.import_paths(files)

    def import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self.window(), "Import folder", self.services.settings.folder("media"))
        if folder:
            self.services.settings.remember_folder("media", folder)
            self.import_paths([folder])

    def import_paths(self, paths: list[str], bin_id: str | None = None):
        if bin_id is None:
            bin_id = "" if self.place in (ALL, TIMELINES) else self.place
        return import_files(self.session, self.services, paths, bin_id)

    def new_bin(self) -> None:
        parent = "" if self.place in (ALL, TIMELINES) else self.place
        bid = new_id()
        p = self.session.project
        self.session.apply("New bin", lambda x: edits.add_bin(x, edits.free_name(p, parent), parent, bid))
        if self.tree.isVisible():
            self.tree.rename(bid)

    def _dropped(self, place: str | None, media: list[str], bins: list[str], files: list[str]) -> None:
        target = place if place is not None else ("" if self.place in (ALL, TIMELINES) else self.place)
        if files and not media and not bins:
            self.import_paths(files, target)
            return

        def go(p):
            p = edits.change_media(p, media, bin_id=target)
            for b in bins:
                p = edits.move_bin(p, b, target)
            return p

        self.session.apply("Move to bin", go)

    def open(self, row: Row | None) -> None:
        if row is None:
            return
        if row.kind == "bin":
            self.go(row.id)
        elif row.kind == "timeline":
            self.session.set_timeline(row.id)
        elif row.missing:
            self._find_missing()
        else:
            self.session.preview_media_requested.emit(row.id)

    def _find_missing(self) -> None:
        if "file.relink" in self.services.actions.commands:
            self.services.actions.trigger("file.relink")
        else:
            self.services.notify("The file is missing. Put it back in its folder and it appears again.", "warn")

    def _rename(self, row: Row, name: str) -> None:
        if row.kind == "bin":
            self._rename_bin(row.id, name)
        elif row.kind == "timeline":
            self.session.apply("Rename timeline", lambda p: edits.rename_timeline(p, row.id, name))
        else:
            self.session.apply("Rename clip", lambda p: edits.change_media(p, [row.id], name=name))

    def _rename_bin(self, bin_id: str, name: str) -> None:
        if not self.session.apply("Rename bin", lambda p: edits.rename_bin(p, bin_id, name)):
            QTimer.singleShot(0, self, self.refresh)

    def _view(self):
        return self.list if self.views.currentWidget() is self.list else self.grid

    def rename_current(self) -> None:
        i = self.grid.selectionModel().currentIndex()
        if i.isValid():
            self._view().edit(i.siblingAtColumn(0))

    def new_timeline(self) -> None:
        """One timeline with the selected clips on it, in the order shown, sized like the first."""
        items = [r.obj for r in self.selected() if r.kind == "media"]
        if items:
            tid = new_id()
            self.session.apply("New timeline", lambda p: edits.timeline_from(p, items, tid))
            self.session.set_timeline(tid)

    def empty_timeline(self) -> None:
        from ...model.types import new_timeline
        from ..formats import timeline_format

        new = new_timeline(edits.timeline_name(self.session.project, "Timeline 1"), **timeline_format(self.session.project))
        self.session.apply("New timeline", lambda p: replace(p, timelines=p.timelines + (new,)))
        self.session.set_timeline(new.id)

    def remove(self, rows: list[Row] | None = None) -> None:
        from ..dialogs.ask import ask

        rows = rows if rows is not None else self.selected()
        p = self.session.project
        media = [r for r in rows if r.kind == "media"]
        lines = [r for r in rows if r.kind == "timeline"]
        if lines and len(lines) >= len(p.timelines):
            self.services.notify("A project keeps at least one timeline.", "info")
            lines = lines[1:]
        uses = edits.usage(p)  # counted now, not when it last settled
        used = [r for r in media if uses[r.id]]
        said = []
        if used:
            n = sum(uses[r.id] for r in used)
            clips = f"{n} clip{'s' * (n != 1)}"
            said.append(f"{used[0].name if len(used) == 1 else f'{len(used)} of these items'} {'is' if len(used) == 1 else 'are'} used by "
                        f"{clips} on your timelines. {'That clip goes' if n == 1 else 'Those clips go'} too.")
        inner = sum(edits.timeline_users(p, r.id) for r in lines)
        if inner:
            said.append(f"{inner} compound clip{'s' * (inner != 1)} on other timelines {'shows' if inner == 1 else 'show'} "
                        f"{'this timeline' if len(lines) == 1 else 'these timelines'} and {'goes' if inner == 1 else 'go'} too.")
        if any(r.obj.duration for r in lines) and not inner:
            said.append(f"{lines[0].name} has clips on it." if len(lines) == 1 else "Some of these timelines have clips on them.")
        if said:
            said.append("Your files on disk are not touched, and you can undo this.")
            if ask(self.window(), "Remove from the project?", " ".join(said), [("remove", "Remove"), ("cancel", "Cancel")]) != "remove":
                return
        gone, bins, tls = {r.id for r in media}, [r.id for r in rows if r.kind == "bin"], [r.id for r in lines]
        for i in gone:
            self.services.proxies.cancel(i)

        def go(p):
            p = edits.remove_media(p, gone)
            for t in tls:
                p = edits.remove_timeline(p, t)
            for b in bins:
                p = edits.remove_bin(p, b)
            return p

        self.session.apply("Remove from library", go)

    def rate(self, n: int) -> None:
        self.session.apply("Rate clips", lambda p: edits.change_media(p, self._media_ids(), rating=n))

    def tag(self, name: str) -> None:
        self.session.apply("Colour tag", lambda p: edits.change_media(p, self._media_ids(), color_tag=name))

    def _media_ids(self) -> list[str]:
        return [r.id for r in self.selected() if r.kind == "media"]

    def make_proxies(self, scale: Fraction) -> None:
        self.services.proxies.make([r.obj for r in self.selected() if r.kind == "media" and not r.missing], scale)

    def remove_proxies(self) -> None:
        def go(p):
            for i in self._media_ids():
                p = set_proxy(p, i, "")
            return p

        self.session.apply("Stop using proxies", go)

    def set_sequence_rate(self, fps: Fraction) -> None:
        ids = set(self._media_ids())

        def one(m: MediaItem) -> MediaItem:
            if m.id not in ids or m.kind != "sequence":
                return m
            return replace(m, video=replace(m.video, fps=fps), duration=m.video.nb_frames / fps, proxy_path="")

        self.session.apply("Sequence rate", lambda p: replace(p, media=tuple(map(one, p.media))))

    def show_in_folder(self, path: str) -> None:
        folder = os.path.dirname(path)
        if sys.platform == "win32" and os.path.exists(path):
            QProcess.startDetached("explorer.exe", ["/select,", os.path.normpath(path)])
        elif sys.platform == "darwin" and os.path.exists(path):
            QProcess.startDetached("open", ["-R", path])
        elif os.path.isdir(folder):
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
        else:
            self.services.notify(f"The folder {folder} is not there.", "warn")

    # ---- menus
    def _menu(self, view, pos: QPoint) -> None:
        if not view.indexAt(pos).isValid():
            view.clearSelection()
        m = self.item_menu() if self.selected() else self._place_menu()
        m.popup(view.viewport().mapToGlobal(pos))

    def _place_menu(self) -> QMenu:
        m = QMenu(self)
        m.setAttribute(Qt.WA_DeleteOnClose)
        m.addAction(icons.icon("import"), "Import media...", self.import_dialog)
        m.addAction("Import folder...", self.import_folder)
        m.addSeparator()
        m.addAction(icons.icon("folder_add"), "New bin", self.new_bin)
        m.addAction(icons.icon("timeline"), "New timeline", self.empty_timeline)
        return m

    def item_menu(self) -> QMenu:
        rows = self.selected()
        media = [r for r in rows if r.kind == "media"]
        one = rows[0] if len(rows) == 1 else None
        m = QMenu(self)
        m.setAttribute(Qt.WA_DeleteOnClose)
        if one is not None:
            if one.missing:
                m.addAction(icons.icon("search"), "Find missing file...", self._find_missing)
            else:
                m.addAction({"media": "Open in source viewer", "bin": "Open", "timeline": "Open timeline"}[one.kind], lambda: self.open(one))
            m.addAction("Rename", self.rename_current)
        if one is not None and one.kind == "timeline":
            m.addAction("Duplicate", lambda: self.session.apply("Duplicate timeline", lambda p: edits.copy_timeline(p, one.id, new_id())))
        if media:
            m.addAction(icons.icon("timeline"), "New timeline from " + ("clip" if len(media) == 1 else "clips"), self.new_timeline)
            m.addSeparator()
            tags = m.addMenu("Colour tag")
            for t in ("", *TAGS):
                a = tags.addAction(t.capitalize() or "None", lambda t=t: self.tag(t))
                if t:
                    a.setIcon(icons.QIcon(swatch(t)))
                a.setCheckable(True)
                a.setChecked(all(r.obj.color_tag == t for r in media))
            stars = m.addMenu("Rating")
            for n in range(6):
                a = stars.addAction(f"{n} star{'s' * (n != 1)}" if n else "None", lambda n=n: self.rate(n))
                a.setShortcut(QKeySequence(str(n)))  # shown here, handled in keyPressEvent
                a.setCheckable(True)
                a.setChecked(all(r.obj.rating == n for r in media))
            if any(r.obj.kind == "sequence" for r in media):
                rates = m.addMenu("Sequence rate")
                for fps in SEQUENCE_RATES:
                    a = rates.addAction(f"{rate_text(fps)} fps", lambda f=fps: self.set_sequence_rate(f))
                    a.setCheckable(True)
                    a.setChecked(all(r.obj.video.fps == fps for r in media if r.obj.kind == "sequence"))
            m.addSeparator()
            busy = [r for r in media if self.services.proxies.state(r.id) is not None]
            if any(can_proxy(r.obj) and not r.missing for r in media):
                prox = m.addMenu(icons.icon("proxy"), "Make proxies")
                for label, scale in SCALES.items():
                    prox.addAction(label, lambda s=scale: self.make_proxies(s))
            if busy:
                m.addAction("Stop making proxies", lambda: [self.services.proxies.cancel(r.id) for r in busy])
            if any(r.obj.proxy_path for r in media):
                m.addAction("Remove proxies from clips" if len(media) > 1 else "Remove proxy from clip", self.remove_proxies)
        if one is not None and one.kind == "media":
            m.addAction(icons.icon("folder_open"), "Show in folder", lambda: self.show_in_folder(one.obj.path))
        m.addSeparator()
        what = "Remove bin, keep its clips" if one is not None and one.kind == "bin" else "Remove from project"
        m.addAction(icons.icon("trash"), what, self.remove)
        return m

    def _tree_menu(self, pos: QPoint) -> None:
        it = self.tree.itemAt(pos)
        key = it.data(0, Qt.UserRole) if it else ROOT
        self.go(key)
        m = self._place_menu()
        if key not in (ALL, TIMELINES, ROOT):
            m.addSeparator()
            m.addAction("Rename", lambda: self.tree.rename(key))
            m.addAction(icons.icon("trash"), "Remove bin, keep its clips",
                        lambda: self.session.apply("Remove bin", lambda p: edits.remove_bin(p, key)))
        m.popup(self.tree.viewport().mapToGlobal(pos))

    def keyPressEvent(self, e) -> None:
        plain = e.modifiers() in (Qt.NoModifier, Qt.KeypadModifier)
        rows = self.selected()
        if plain and rows and self._view().hasFocus():
            if e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
                self.remove()
                return
            if e.key() in (Qt.Key_Return, Qt.Key_Enter):
                self.open(rows[0])
                return
            if Qt.Key_0 <= e.key() <= Qt.Key_5 and any(r.kind == "media" for r in rows):
                self.rate(e.key() - Qt.Key_0)
                return
        super().keyPressEvent(e)


def create(session, services) -> QWidget:
    return LibraryPanel(session, services)
