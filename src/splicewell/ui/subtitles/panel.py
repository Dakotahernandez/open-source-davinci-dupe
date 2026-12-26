"""The subtitle panel: every line of a track with its times, its words and how easy it is to read."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...effects import registry
from ...model import ops
from ...model.timecode import can_drop, format_tc, parse_tc
from ...model.types import Clip, Timeline, Track
from ..dialogs.ask import tell
from ..icons import icon
from ..theme import color
from ..widgets import BoolField, ChoiceField, NumberField, ParamRow, Section
from . import edits

LEVELS = ("text_dim", "accent", "danger")
COLUMNS = ("Start", "End", "Speed", "Text")


class CueModel(QAbstractTableModel):
    """The clips of one subtitle track."""

    retimed = Signal(str, int, bool)  # clip id, frame, True for its end

    def __init__(self, parent=None):
        super().__init__(parent)
        self.clips: tuple[Clip, ...] = ()
        self.tl: Timeline | None = None
        self.locked = False
        self.offset = 0

    def show(self, tl: Timeline | None, track: Track | None) -> None:
        clips = track.clips if track else ()
        same = [c.id for c in clips] == [c.id for c in self.clips]
        self.tl, self.locked = tl, bool(track and track.locked)
        self.offset = _zero(tl) if tl else 0
        if same:
            old, self.clips = self.clips, clips
            for i, (a, b) in enumerate(zip(old, clips, strict=True)):
                if a is not b:
                    self.dataChanged.emit(self.index(i, 0), self.index(i, 3))
            return
        self.beginResetModel()
        self.clips = clips
        self.endResetModel()

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.clips)

    def columnCount(self, _parent: QModelIndex | None = None) -> int:
        return len(COLUMNS)

    def headerData(self, i: int, way, role: int = Qt.DisplayRole):
        if role == Qt.DisplayRole and way == Qt.Horizontal:
            return COLUMNS[i]
        if role == Qt.ToolTipRole and way == Qt.Horizontal and i == 2:
            return f"Characters a second. Up to {edits.READ_FAST} is easy to read"
        return Qt.AlignLeft | Qt.AlignVCenter if role == Qt.TextAlignmentRole and way == Qt.Horizontal else None

    def time(self, frame: int) -> str:
        return format_tc(frame + self.offset, self.tl.fps, self.tl.drop_frame)

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        if not index.isValid() or self.tl is None:
            return None
        c = self.clips[index.row()]
        col = index.column()
        if role in (Qt.DisplayRole, Qt.EditRole):
            if col < 2:
                return self.time(c.start if col == 0 else c.end)
            if col == 2:
                return f"{edits.reading(c, self.tl.fps).speed:.0f}"
            return c.text
        if role == Qt.ToolTipRole:
            return edits.reading(c, self.tl.fps).why or None
        if role == Qt.UserRole:
            return c
        if role == Qt.TextAlignmentRole:
            return Qt.AlignLeft | Qt.AlignVCenter
        return None

    def setData(self, index: QModelIndex, value: Any, role: int = Qt.EditRole) -> bool:
        if role != Qt.EditRole or index.column() > 1 or self.tl is None:
            return False
        try:
            f = parse_tc(str(value), self.tl.fps, self.tl.drop_frame) - self.offset
        except ValueError:
            return False
        self.retimed.emit(self.clips[index.row()].id, f, index.column() == 1)
        return True

    def flags(self, index: QModelIndex):
        f = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        return f | Qt.ItemIsEditable if index.isValid() and index.column() < 2 and not self.locked else f

    def row_of(self, clip_id: str) -> int:
        return next((i for i, c in enumerate(self.clips) if c.id == clip_id), -1)

    def row_at(self, frame: int) -> int:
        return next((i for i, c in enumerate(self.clips) if c.start <= frame < c.end), -1)


def _zero(tl: Timeline) -> int:
    try:
        return parse_tc(tl.start_timecode, tl.fps, tl.drop_frame and can_drop(tl.fps))
    except ValueError:
        return 0


class CueDelegate(QStyledItemDelegate):
    def __init__(self, view: CueTable):
        super().__init__(view)
        self.view = view

    def sizeHint(self, _o, _i) -> QSize:
        return QSize(60, 38)

    def createEditor(self, parent, opt, index) -> QWidget:
        e = super().createEditor(parent, opt, index)
        if isinstance(e, QLineEdit):
            e.setStyleSheet("padding: 0 2px;")
        return e

    def paint(self, q: QPainter, opt, index) -> None:
        c: Clip = index.data(Qt.UserRole)
        chosen, now = bool(opt.state & QStyle.State_Selected), index.row() == self.view.now
        q.save()
        q.fillRect(opt.rect, color("accent_dim") if chosen else color("raised") if now else color("panel"))
        if now and index.column() == 0:  # the one on screen
            q.fillRect(QRect(opt.rect.x(), opt.rect.y() + 1, 3, opt.rect.height() - 2), color("playhead"))
        q.setPen(color("line_soft"))
        q.drawLine(opt.rect.bottomLeft(), opt.rect.bottomRight())
        r = opt.rect.adjusted(8, 2, -4, -3)
        fm = QFontMetrics(opt.font)
        level = edits.reading(c, index.model().tl.fps).level
        dim = "text" if chosen else "text_dim"
        if index.column() < 2:
            q.setPen(color(dim))
            q.drawText(r, Qt.AlignLeft | Qt.AlignVCenter, index.data())
        elif index.column() == 2:
            if level and not chosen:
                q.setPen(Qt.NoPen)
                q.setRenderHint(QPainter.Antialiasing)
                q.setBrush(color(LEVELS[level], 46))
                w = fm.horizontalAdvance(index.data()) + 12
                q.drawRoundedRect(QRect(r.x() - 4, r.center().y() - 8, w, 18), 9, 9)
            q.setPen(color("text" if chosen else LEVELS[level]))
            q.drawText(r.adjusted(2, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, index.data())
        else:
            q.setPen(color("text") if c.enabled and c.text.strip() else color("text_faint"))
            lines = [x for x in c.text.split("\n") if x.strip()] or ["Empty"]
            shown = lines[:2]
            if len(lines) > 2:
                shown[1] += " \u2026"
            h = fm.height()
            y = r.y() + (r.height() - h * len(shown)) // 2
            for x in shown:
                q.drawText(QRect(r.x(), y, r.width(), h), Qt.AlignLeft | Qt.AlignVCenter, fm.elidedText(x, Qt.ElideRight, r.width()))
                y += h
        q.restore()


class CueTable(QTableView):
    opened = Signal(int)  # row, on Enter or a double click on the words

    def __init__(self):
        super().__init__()
        self.now = -1
        self.setItemDelegate(CueDelegate(self))
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setShowGrid(False)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(38)
        self.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.setAccessibleName("Subtitles")
        self.setTabKeyNavigation(False)

    def setModel(self, m) -> None:
        super().setModel(m)
        h = self.horizontalHeader()
        h.setHighlightSections(False)
        h.setMinimumSectionSize(40)
        h.setSectionResizeMode(QHeaderView.Fixed)
        h.setSectionResizeMode(3, QHeaderView.Stretch)
        w = QFontMetrics(self.font()).horizontalAdvance("00:00:00:00") + 18
        for i, n in enumerate((w, w, 52)):
            self.setColumnWidth(i, n)

    def resizeEvent(self, e) -> None:
        self.setColumnHidden(1, self.viewport().width() < 345)  # leave room for the words
        super().resizeEvent(e)

    def mouseDoubleClickEvent(self, e) -> None:
        i = self.indexAt(e.position().toPoint())
        if i.isValid() and i.column() < 2:
            self.edit(i)
        elif i.isValid():
            self.opened.emit(i.row())

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and self.state() != QAbstractItemView.EditingState and self.currentIndex().isValid():
            self.opened.emit(self.currentIndex().row())
        else:
            super().keyPressEvent(e)

    def show_now(self, row: int) -> None:
        if row != self.now:
            self.now = row
            self.viewport().update()


class ShiftDialog(QDialog):
    """Move many subtitles at once."""

    def __init__(self, fps, parent: QWidget | None = None):
        super().__init__(parent)
        self.fps = fps
        self.setWindowTitle("Shift subtitles")
        lay = QVBoxLayout(self)
        lay.setSpacing(12)
        row = QHBoxLayout()
        row.addWidget(QLabel("Move by"))
        self.seconds = NumberField(0.0, -86400, 86400, 0.1, unit="s", decimals=3)
        self.seconds.setMinimumWidth(110)
        row.addWidget(self.seconds)
        row.addWidget(QLabel("Less than 0 moves them earlier"), 1)
        lay.addLayout(row)
        self.rest = QCheckBox("Only from the playhead on")
        lay.addWidget(self.rest)
        b = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok = b.button(QDialogButtonBox.Ok)
        ok.setText("Shift")
        ok.setProperty("role", "primary")
        b.accepted.connect(self.accept)
        b.rejected.connect(self.reject)
        lay.addWidget(b)

    def frames(self) -> int:
        return round(float(self.seconds.value()) * float(self.fps))


class SubtitlePanel(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        self.track_id = ""
        self._quiet = False  # while we change the widgets ourselves
        self.setAcceptDrops(True)
        self.stack = QStackedWidget()
        self.stack.addWidget(self._empty())
        self.stack.addWidget(self._main())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.stack)
        self._commands()
        session.project_changed.connect(lambda *_: self.refresh())
        session.project_opened.connect(self.refresh)
        session.timeline_changed.connect(lambda _i: self.refresh())
        session.selection_changed.connect(self._from_session)
        session.playhead_changed.connect(self._playhead)
        self.refresh()

    def minimumSizeHint(self) -> QSize:
        return QSize(220, 200)  # a low window may cut the style rows off, it must not push the timeline down

    # ---- building
    def _empty(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(24, 24, 24, 24)
        lay.setSpacing(10)
        lay.addStretch(1)
        t = QLabel("No subtitles yet", alignment=Qt.AlignCenter)
        t.setProperty("role", "heading")
        d = QLabel("Import an SRT or VTT file, or write them here.", alignment=Qt.AlignCenter, wordWrap=True)
        d.setProperty("role", "dim")
        self.first_import = QPushButton("Import subtitles...")
        self.first_import.setProperty("role", "primary")
        self.first_import.clicked.connect(self.import_dialog)
        self.first_new = QPushButton("Write subtitles")
        self.first_new.clicked.connect(self.add)
        lay.addWidget(t)
        lay.addWidget(d)
        for b in (self.first_import, self.first_new):
            b.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
            lay.addWidget(b, 0, Qt.AlignHCenter)
        lay.addStretch(2)
        return w

    def _button(self, ic: str, tip: str, fn) -> QToolButton:
        b = QToolButton()
        b.setIcon(icon(ic, 18))
        b.setIconSize(QSize(18, 18))
        b.setToolTip(tip)
        b.setAccessibleName(tip)
        b.clicked.connect(lambda: fn())
        return b

    def _main(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(8, 8, 6, 6)
        top.setSpacing(4)
        self.pick = ChoiceField()
        self.pick.setAccessibleName("Subtitle track")
        self.pick.edited.connect(lambda v, _d: self.show_track(v))
        self.burn = BoolField(True)
        self.burn.setToolTip("Draw this track on the picture, in the viewer and in exports")
        self.burn.edited.connect(lambda v, _d: self._meta("Show subtitles on the picture", burn_in=bool(v)))
        lab = QLabel("On picture")
        lab.setProperty("role", "dim")
        self.more = self._button("more", "More", lambda: None)
        self.more.setPopupMode(QToolButton.InstantPopup)
        self.more.setStyleSheet("QToolButton::menu-indicator { image: none; }")
        menu = QMenu(self.more)
        menu.addAction("Import subtitles...", self.import_dialog)
        menu.addAction("Export as SRT...", lambda: self.export_dialog("srt"))
        menu.addAction("Export as VTT...", lambda: self.export_dialog("vtt"))
        menu.addSeparator()
        menu.addAction("Shift all...", self.shift_dialog)
        menu.addAction("New subtitle track", self.new_track)
        self.more.setMenu(menu)
        top.addWidget(self.pick, 1)
        top.addSpacing(6)
        top.addWidget(lab)
        top.addWidget(self.burn)
        top.addWidget(self.more)
        lay.addLayout(top)

        self.model = CueModel(self)
        self.model.retimed.connect(self._retime)
        self.table = CueTable()
        self.table.setModel(self.model)
        self.table.opened.connect(self._open)
        self.table.selectionModel().selectionChanged.connect(lambda *_: self._picked())
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._menu)
        self.table.installEventFilter(self)

        low = QWidget()
        low.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        ll = QVBoxLayout(low)
        ll.setContentsMargins(8, 6, 8, 6)
        ll.setSpacing(6)
        bar = QHBoxLayout()
        bar.setSpacing(2)
        self.b_add = self._button("add", "Add a subtitle at the playhead", self.add)
        self.b_split = self._button("split", "Split at the text cursor, or at the playhead", self.split)
        self.b_merge = self._button("link", "Merge the selected ones, or this one with the next", self.merge)
        self.b_del = self._button("trash", "Delete", self.delete)
        self.info = QLabel()
        self.info.setProperty("role", "dim")
        self.info.setWordWrap(True)
        self.info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.info.setMinimumHeight(2 * QFontMetrics(self.font()).height())
        self.info.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        for b in (self.b_add, self.b_split, self.b_merge, self.b_del):
            bar.addWidget(b)
        bar.addStretch(1)
        self.words = QPlainTextEdit(placeholderText="Select a subtitle to change its words")
        self.words.setTabChangesFocus(True)
        self.words.setAccessibleName("Subtitle text")
        self.words.setFixedHeight(3 * QFontMetrics(self.font()).height() + 14)
        self.words.textChanged.connect(self._typed)
        self.words.installEventFilter(self)
        ll.addLayout(bar)
        ll.addWidget(self.words)
        ll.addWidget(self.info)

        self.style_box = Section("Style", key="subtitle_style", reset=True, open_=False)
        self.style_box.reset_requested.connect(lambda: self._meta("Reset subtitle style", style=None))
        d = registry.get("title.subtitle")
        self.rows = []
        for p in d.params:
            if p.id == "text":
                continue
            row = ParamRow(self.session, p, lambda p=p: self._style().get(p.id, p.default), lambda v, merge=None, p=p: self._set_style(p, v, merge), keyable=False)
            self.rows.append(self.style_box.add(row))
        area = QScrollArea(widgetResizable=True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        holder = QWidget()
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(self.style_box)
        hl.addStretch(1)
        area.setWidget(holder)
        area.setMinimumHeight(32)
        under = QWidget()
        ul = QVBoxLayout(under)
        ul.setContentsMargins(0, 0, 0, 0)
        ul.setSpacing(0)
        ul.addWidget(low)
        ul.addWidget(area, 1)

        split = QSplitter(Qt.Vertical)
        split.addWidget(self.table)
        split.addWidget(under)
        split.setStretchFactor(0, 1)
        split.setCollapsible(0, False)
        split.setSizes([320, 190])
        self.table.setMinimumHeight(76)
        self.style_box.opened.connect(lambda on: on and self.isVisible() and split.setSizes([split.height() * 2 // 5, split.height() * 3 // 5]))
        lay.addWidget(split, 1)
        return w

    def _commands(self) -> None:
        a = self.services.actions
        has = lambda: bool(self.track() and self.track().clips)  # noqa: E731
        a.add("subtitles.import", "Import subtitles...", self.import_dialog, "", "File", "import", icon=icon("subtitle"))
        a.add("subtitles.export_srt", "Export subtitles as SRT...", lambda: self.export_dialog("srt"), "", "File", "import", has)
        a.add("subtitles.export_vtt", "Export subtitles as VTT...", lambda: self.export_dialog("vtt"), "", "File", "import", has)
        a.add("subtitles.shift", "Shift subtitles...", self.shift_dialog, "", "Timeline", "subtitles", has)

    # ---- what is shown
    def track(self) -> Track | None:
        tl = self.session.timeline
        t = tl.track(self.track_id) if tl and self.track_id else None
        if t is None or t.kind != "subtitle":
            t = next(iter(edits.subtitle_tracks(tl)), None)
            self.track_id = t.id if t else ""
        return t

    def show_track(self, track_id: str) -> None:
        self.track_id = track_id
        self.refresh()

    def refresh(self) -> None:
        tl, t = self.session.timeline, self.track()
        self.stack.setCurrentIndex(1 if t else 0)
        self.first_new.setEnabled(tl is not None)
        self.first_import.setEnabled(tl is not None)
        if t is None:
            self.model.show(None, None)
            return
        self._quiet = True
        tracks = edits.subtitle_tracks(tl)
        self.pick.set_choices((x.id, x.name + (", locked" if x.locked else "")) for x in tracks)
        self.pick.set_value(t.id)
        self.burn.set_value(bool(t.meta.get("burn_in", True)))
        self.model.show(tl, t)
        self._quiet = False
        self.table.show_now(self.model.row_at(self.session.playhead))
        self._from_session()
        self._show_words()

    def _style(self) -> dict[str, Any]:
        t = self.track()
        return t.meta.get("style", {}) if t else {}

    def _set_style(self, p, v, merge) -> None:
        style = {**self._style(), p.id: v}
        if v == p.default:
            del style[p.id]
        self._meta("Change subtitle style", merge, style=style or None)

    def _meta(self, name: str, merge: str | None = None, **values) -> None:
        if not self._quiet and self.track_id:
            self.session.edit_timeline(name, lambda tl: edits.set_meta(tl, self.track_id, **values), merge)

    def chosen(self) -> list[Clip]:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [self.model.clips[r] for r in rows if r < len(self.model.clips)]

    def _picked(self) -> None:
        if self._quiet:
            return
        self.session.end_merge()
        ids = {c.id for c in self.chosen()}
        others = self.session.selection if not ids else frozenset()
        mine = {c.id for c in self.model.clips}
        self.session.set_selection(ids or {i for i in others if i not in mine})
        self._show_words()

    def _from_session(self) -> None:
        """Show the timeline's selection in the list."""
        if self._quiet:
            return
        tl = self.session.timeline
        found = next((t for t in edits.subtitle_tracks(tl) for c in t.clips if c.id in self.session.selection), None)
        if found and found.id != self.track_id:
            self.show_track(found.id)
            return
        want = {i for i, c in enumerate(self.model.clips) if c.id in self.session.selection}
        have = {i.row() for i in self.table.selectionModel().selectedRows()}
        if want != have:
            self._quiet = True
            sm = self.table.selectionModel()
            sm.clearSelection()
            for r in sorted(want):
                sm.select(self.model.index(r, 0), sm.SelectionFlag.Select | sm.SelectionFlag.Rows)
            if want:
                sm.setCurrentIndex(self.model.index(min(want), 3), sm.SelectionFlag.NoUpdate)
                self.table.scrollTo(self.model.index(min(want), 0))
            self._quiet = False
        self._show_words()

    def _playhead(self, f: int) -> None:
        row = self.model.row_at(f)
        if row != self.table.now:
            self.table.show_now(row)
            if row >= 0 and not self.table.hasFocus() and not self.words.hasFocus():
                self.table.scrollTo(self.model.index(row, 0))

    def _show_words(self) -> None:
        got = self.chosen()
        t = self.track()
        free = bool(t) and not t.locked
        one = got[0] if len(got) == 1 else None
        self.words.setReadOnly(one is None or not free)
        text = one.text if one else ""
        if self.words.toPlainText() != text:
            self._quiet = True
            self.words.setPlainText(text)
            self._quiet = False
        self.words.setPlaceholderText("Type the words here" if one else f"{len(got)} subtitles selected" if got else "Select a subtitle to change its words")
        self.b_add.setEnabled(free)
        self.b_split.setEnabled(free and one is not None)
        self.b_merge.setEnabled(free and bool(got) and (len(got) > 1 or self.model.row_of(got[0].id) + 1 < len(self.model.clips)))
        self.b_del.setEnabled(free and bool(got))
        level = 0
        if one:
            r = edits.reading(one, self.session.timeline.fps)
            level = r.level
            note = r.why or f"{r.speed:.0f} characters a second, {r.lines} line{'s' if r.lines != 1 else ''} of up to {r.longest}"
        else:
            slow = sum(1 for c in self.model.clips if edits.reading(c, self.session.timeline.fps).level == 2) if self.model.clips else 0
            n = len(self.model.clips)
            note = f"{n} subtitle{'s' if n != 1 else ''}" + (f", {slow} hard to read in time" if slow else "")
            note = "This track is locked" if t and t.locked else note
        self.info.setText(note)
        self.info.setStyleSheet(f"color: {color(LEVELS[level]).name()};")

    # ---- edits
    def _typed(self) -> None:
        got = self.chosen()
        if self._quiet or len(got) != 1:
            return
        cid, text = got[0].id, self.words.toPlainText()
        self.session.edit_timeline("Edit subtitle", lambda tl: edits.set_text(tl, cid, text), merge=f"subtitle-{cid}")

    def _retime(self, cid: str, frame: int, end: bool) -> None:
        name = "Move subtitle end" if end else "Move subtitle start"
        # Later, since the view is still closing its editor.
        QTimer.singleShot(0, lambda: self.session.edit_timeline(name, lambda tl: edits.set_times(tl, cid, **{"end" if end else "start": frame})))

    def _open(self, row: int) -> None:
        self.session.set_playhead(self.model.clips[row].start)
        self.words.setFocus()
        self.words.selectAll()

    def new_track(self) -> str:
        made = []

        def go(tl: Timeline) -> Timeline:
            new = ops.add_track(tl, "subtitle")
            made.extend(t.id for t in new.tracks if tl.track(t.id) is None)
            return new

        if self.session.edit_timeline("Add subtitle track", go):
            self.show_track(made[0])
        return self.track_id

    def add(self) -> None:
        if self.session.timeline is None:
            return
        made = [""]

        def go(tl: Timeline) -> Timeline:
            tid = self.track_id
            if not edits.subtitle_tracks(tl):
                new = ops.add_track(tl, "subtitle")
                tid = next(t.id for t in new.tracks if tl.track(t.id) is None)
                tl = new
            tl, made[0] = edits.add_cue(tl, tid, self.session.playhead)
            return tl

        self.session.edit_timeline("Add subtitle", go)
        if made[0]:
            self.session.set_selection({made[0]})
            self.words.setFocus()
        else:
            self.session.status.emit("There is no room for a subtitle here")

    def split(self) -> None:
        got = self.chosen()
        if len(got) != 1:
            return
        c, at, frame = got[0], self.words.textCursor().position(), self.session.playhead
        inside = c.start < frame < c.end
        by_text = 0 < at < len(c.text)
        ok = self.session.edit_timeline("Split subtitle", lambda tl: edits.split_cue(
            tl, c.id, frame if inside and not by_text else None, len(c.text[:at]) if by_text else None))
        if not ok:
            self.session.status.emit("This subtitle is too short to split")

    def merge(self) -> None:
        got = self.chosen()
        ids = [c.id for c in got]
        if len(got) == 1:
            i = self.model.row_of(ids[0]) + 1
            if i < len(self.model.clips):
                ids.append(self.model.clips[i].id)
        if len(ids) > 1:
            self.session.edit_timeline("Merge subtitles", lambda tl: edits.merge_cues(tl, ids))
            self.session.set_selection({ids[0]})

    def delete(self) -> None:
        got = self.chosen()
        if not got:
            return
        row = self.model.row_of(got[0].id)
        ids = {c.id for c in got}
        if self.session.edit_timeline("Delete subtitles" if len(ids) > 1 else "Delete subtitle", lambda tl: ops.delete(tl, ids)) and self.model.clips:
            self.session.set_selection({self.model.clips[min(row, len(self.model.clips) - 1)].id})

    def shift_dialog(self) -> None:
        t = self.track()
        if t is None or not t.clips:
            return
        if t.locked:
            self.session.status.emit("The track is locked. Unlock it first")
            return
        d = ShiftDialog(self.session.timeline.fps, self)
        if d.exec() and d.frames():
            self.shift(d.frames(), d.rest.isChecked())

    def shift(self, frames: int, from_playhead: bool = False) -> None:
        after = self.session.playhead if from_playhead else 0
        old = self.track()
        if not self.session.edit_timeline("Shift subtitles", lambda tl: edits.shift(tl, self.track_id, frames, after)):
            self.session.status.emit("There is nothing to shift, or no room to move it")
            return
        moved = next(b.start - a.start for a, b in zip(old.clips, self.track().clips, strict=True) if a.start != b.start)
        n = float(moved / self.session.timeline.fps)
        self.session.status.emit(f"Moved subtitles by {n:+.2f} s" + ("" if moved == frames else ", as far as there was room"))

    # ---- files
    def import_dialog(self) -> None:
        if self.session.timeline is None:
            self.session.status.emit("Open or create a timeline first")
            return
        path, _ = QFileDialog.getOpenFileName(self, "Import subtitles", self.services.settings.folder("subtitles"), "Subtitles (*.srt *.vtt)")
        if path:
            self.services.settings.remember_folder("subtitles", path)
            self.import_file(path)

    def import_file(self, path: str) -> bool:
        from ...projectio.interchange.subtitles import add_subtitles, read_subtitle_file

        try:
            cues = read_subtitle_file(path)
        except Exception as e:  # InterchangeError says what is wrong in plain words
            tell(self, "The subtitles were not imported", str(e))
            return False
        before = {t.id for t in self.session.timeline.tracks}
        if not self.session.edit_timeline("Import subtitles", lambda tl: add_subtitles(tl, cues)):
            return False
        new = [t for t in self.session.timeline.tracks if t.id not in before]
        self.show_track(new[0].id)
        extra = f" on {len(new)} tracks, since some are shown at the same time" if len(new) > 1 else ""
        self.session.status.emit(f"Imported {len(cues)} subtitles{extra}")
        return True

    def export_dialog(self, kind: str) -> None:
        t = self.track()
        if t is None or not t.clips:
            return
        start = Path(self.services.settings.folder("subtitles")) / f"{self.session.timeline.name}.{kind}"
        path, _ = QFileDialog.getSaveFileName(self, "Export subtitles", str(start), "SubRip (*.srt)" if kind == "srt" else "WebVTT (*.vtt)")
        if path:
            self.services.settings.remember_folder("subtitles", path)
            self.export_file(path if path.lower().endswith(f".{kind}") else f"{path}.{kind}")

    def export_file(self, path: str) -> bool:
        from ...config import write_atomic
        from ...projectio.interchange.subtitles import cues_from_track, write_srt, write_vtt

        cues = cues_from_track(self.session.timeline, self.track())
        try:
            write_atomic(Path(path), (write_vtt if path.lower().endswith(".vtt") else write_srt)(cues).encode())
        except OSError as e:
            tell(self, "The subtitles were not saved", f"{e.strerror or e}. Choose another folder and try again.")
            return False
        self.session.status.emit(f"Saved {len(cues)} subtitles to {Path(path).name}")
        return True

    # ---- events
    def _menu(self, pos) -> None:
        got = self.chosen()
        if not got:
            return
        m = QMenu(self)
        m.addAction("Go to it", lambda: self.session.set_playhead(got[0].start))
        m.addAction("Split", self.split).setEnabled(self.b_split.isEnabled())
        m.addAction("Merge" if len(got) > 1 else "Merge with the next", self.merge).setEnabled(self.b_merge.isEnabled())
        m.addSeparator()
        m.addAction("Delete", self.delete).setEnabled(self.b_del.isEnabled())
        m.exec(self.table.viewport().mapToGlobal(pos))

    def eventFilter(self, obj, e) -> bool:
        if obj is self.words and e.type() == QEvent.FocusOut:
            self.session.end_merge()
        if obj is self.words and e.type() == QEvent.KeyPress and e.modifiers() & Qt.ControlModifier and e.key() in (Qt.Key_Return, Qt.Key_Enter):
            rows = [self.model.row_of(c.id) for c in self.chosen()]  # on to the next one
            if rows and rows[0] + 1 < len(self.model.clips):
                self.session.set_selection({self.model.clips[rows[0] + 1].id})
                self.words.selectAll()
            return True
        if obj is self.table and e.type() == QEvent.ShortcutOverride and e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            e.accept()
            return True
        if obj is self.table and e.type() == QEvent.KeyPress and e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete()
            return True
        return super().eventFilter(obj, e)

    @staticmethod
    def _dropped(e) -> str:
        urls = [u.toLocalFile() for u in e.mimeData().urls()] if e.mimeData().hasUrls() else []
        return next((u for u in urls if u.lower().endswith((".srt", ".vtt"))), "")

    def dragEnterEvent(self, e) -> None:
        if self._dropped(e) and self.session.timeline is not None:
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        path = self._dropped(e)
        if path:
            e.acceptProposedAction()
            QTimer.singleShot(0, lambda: self.import_file(path))


def create(session, services) -> QWidget:
    return SubtitlePanel(session, services)
