"""The render queue panel: what runs, what waits and what is finished."""

from __future__ import annotations

import os
import time

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...export import encoders as enc
from ...export.plan import duration_text, size_text
from ...export.queue import OVER, QueueItem
from ..icons import icon, pixmap
from ..theme import C, color
from .service import open_file, show_in_folder


class Elided(QLabel):
    """One line that ends in dots when it does not fit, with the whole text as its tip."""

    def __init__(self, text: str = "", mode=Qt.ElideRight):
        super().__init__(text)
        self._mode = mode
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def setText(self, t: str) -> None:
        super().setText(t)
        self.setToolTip(t)

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setPen(self.palette().windowText().color())
        q.setFont(self.font())
        q.drawText(self.contentsRect(), int(self.alignment() | Qt.AlignVCenter), self.fontMetrics().elidedText(self.text(), self._mode, self.width()))


class Picture(QWidget):
    """The newest frame of a running export, or an icon."""

    def __init__(self, w: int = 80, h: int = 45):
        super().__init__()
        self.setFixedSize(w, h)
        self.image: QImage | None = None
        self.icon = "film"

    def show_pixels(self, arr) -> None:
        self.image = None if arr is None else QImage(arr.tobytes(), arr.shape[1], arr.shape[0], arr.shape[1] * 4, QImage.Format_RGBA8888)
        self.update()

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 3, 3)
        q.fillPath(path, color("field"))
        if self.image is None:
            q.drawPixmap((self.width() - 20) // 2, (self.height() - 20) // 2, pixmap(self.icon, 20, C["text_faint"]))
            return
        q.setClipPath(path)
        s = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        q.drawImage(QRectF((self.width() - s.width()) / 2, (self.height() - s.height()) / 2, s.width(), s.height()), self.image)


def _when(t: float) -> str:
    now, then = time.localtime(), time.localtime(t)
    return time.strftime("%H:%M", then) if now[:3] == then[:3] else time.strftime("%Y-%m-%d %H:%M", then)


class ItemRow(QFrame):
    dragged = Signal(QPoint)
    dropped = Signal()

    def __init__(self, panel: QueuePanel, it: QueueItem):
        super().__init__()
        self.panel, self.id = panel, it.id
        self._press: QPoint | None = None
        self._moving = False
        self.setObjectName("queueRow")
        self.setFocusPolicy(Qt.StrongFocus)
        self.setStyleSheet(f"#queueRow {{ border-bottom: 1px solid {C['line_soft']}; }} #queueRow:hover, #queueRow:focus {{ background: {C['raised']}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 7, 6, 7)
        lay.setSpacing(5)
        top = QHBoxLayout()
        top.setSpacing(8)
        lay.addLayout(top)
        self.picture = Picture()
        self.picture.setAttribute(Qt.WA_TransparentForMouseEvents)
        top.addWidget(self.picture)
        words = QVBoxLayout()
        words.setSpacing(2)
        self.name = Elided(mode=Qt.ElideMiddle)
        self.name.setProperty("role", "heading")
        self.state = Elided()
        self.more = Elided()
        self.more.setProperty("role", "dim")
        for w in (self.name, self.state, self.more):
            words.addWidget(w)
        top.addLayout(words, 1)
        self.buttons = QHBoxLayout()
        self.buttons.setSpacing(0)
        top.addLayout(self.buttons)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(5)
        self.bar.setStyleSheet(f"QProgressBar {{ border: none; border-radius: 2px; }} QProgressBar::chunk {{ background: {C['accent']}; border-radius: 2px; }}")
        lay.addWidget(self.bar)
        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.error.setStyleSheet(f"color: {C['danger']};")
        lay.addWidget(self.error)
        self._shape = ""
        self.show_item(it)

    def _button(self, name: str, tip: str, do) -> None:
        b = QToolButton()
        b.setIcon(icon(name, 16))
        b.setFixedSize(26, 26)
        b.setToolTip(tip)
        b.setAccessibleName(tip)
        b.clicked.connect(do)
        self.buttons.addWidget(b)

    def show_item(self, it: QueueItem) -> None:
        q = self.panel.queue
        shape = it.state + (" paused" if it.state == "running" and q.paused else "")
        self.name.setText(it.name)
        codec = enc.find(it.settings.video_codec)[0] if it.settings.video_codec else None
        self.picture.icon = "audio" if codec is None else "image" if codec.id in enc.PICTURES else "film"
        if it.thumb is not None or it.state != "running":
            self.picture.show_pixels(it.thumb)
        what = codec.label if codec else enc.find_sound(it.settings.audio_codec).label.split(",")[0]
        folder = os.path.dirname(it.settings.path)
        if it.state == "running":
            speed = f", {it.fps:.1f} fps" if it.fps and codec else ""
            if q.paused:
                text = f"Paused at {it.progress * 100:.0f}%"
            elif not it.total:
                text = "Starting"
            else:
                text = f"{it.progress * 100:.0f}%{speed}" + (f", {duration_text(it.left)} left" if it.left is not None else "")
            more = f"{what}" + (f", about {size_text(it.size)}" if it.size else "")
        elif it.state == "waiting":
            text, more = "Waiting", f"{what}, to {folder}"
        elif it.state == "done":
            text = f"{size_text(it.size)}, took {duration_text(it.took)}, {_when(it.ended)}"
            more = folder
            if not os.path.exists(it.path):
                text = f"Moved or deleted since {_when(it.ended)}"
        else:
            text, more = f"{'Failed' if it.state == 'failed' else 'Cancelled'}, {_when(it.ended)}", folder
        self.state.setText(text)
        self.more.setText(it.note or more)
        self.bar.setVisible(it.state == "running")
        self.bar.setValue(round(it.progress * 1000))
        self.error.setText(it.error)
        self.error.setVisible(bool(it.error))
        self.setCursor(Qt.OpenHandCursor if it.state == "waiting" else Qt.ArrowCursor)
        if shape != self._shape:
            self._shape = shape
            while self.buttons.count():
                self.buttons.takeAt(0).widget().deleteLater()
            if it.state == "running":
                if q.paused:
                    self._button("play", "Go on", q.resume)
                else:
                    self._button("pause", "Pause", q.pause)
            elif it.state == "done":
                self._button("folder_open", "Open folder", lambda: show_in_folder(it.path))
            elif it.state in OVER:
                self._button("redo", "Try again", lambda: q.retry(it.id))
            if it.state in ("running", "waiting"):
                self._button("close", "Cancel", lambda: q.cancel(it.id) if it.state == "running" else q.remove(it.id))
            else:
                self._button("close", "Remove from the list", lambda: q.remove(it.id))
            self.setAccessibleName(f"{it.name}, {text}")

    # ---- moving a waiting row
    def mousePressEvent(self, e) -> None:
        it = self.panel.queue.item(self.id)
        if e.button() == Qt.LeftButton and it is not None and it.state == "waiting":
            self._press = e.globalPosition().toPoint()

    def mouseMoveEvent(self, e) -> None:
        p = e.globalPosition().toPoint()
        if self._press is not None and (self._moving or abs(p.y() - self._press.y()) > 6):
            self._moving = True
            self.dragged.emit(p)

    def mouseReleaseEvent(self, _e) -> None:
        moving, self._moving, self._press = self._moving, False, None
        if moving:
            self.dropped.emit()

    def mouseDoubleClickEvent(self, _e) -> None:
        it = self.panel.queue.item(self.id)
        if it is not None and it.state == "done" and os.path.exists(it.path):
            open_file(it.path)

    def keyPressEvent(self, e) -> None:
        q = self.panel.queue
        if e.key() == Qt.Key_Delete:
            q.remove(self.id)
        elif e.key() in (Qt.Key_Up, Qt.Key_Down) and e.modifiers() & Qt.ControlModifier:
            self.panel.nudge(self.id, -1 if e.key() == Qt.Key_Up else 1)
        elif e.key() in (Qt.Key_Up, Qt.Key_Down):
            self.focusNextPrevChild(e.key() == Qt.Key_Down)
        else:
            super().keyPressEvent(e)

    def contextMenuEvent(self, e) -> None:
        self.panel.item_menu(self.id, e.globalPos())


class QueuePanel(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        self.queue = services.exports.queue
        self.rows: dict[str, ItemRow] = {}
        self._target = ""  # id of the row a dragged one goes in front of, "" for the end
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(10, 6, 6, 6)
        self.title = Elided()
        self.title.setProperty("role", "heading")
        head.addWidget(self.title, 1)
        self.run = QPushButton()
        self.run.clicked.connect(self._run)
        head.addWidget(self.run)
        more = QToolButton()
        more.setIcon(icon("more", 16))
        more.setToolTip("Queue options")
        more.setAccessibleName("Queue options")
        more.clicked.connect(lambda: self._menu(more.mapToGlobal(QPoint(0, more.height()))))
        head.addWidget(more)
        lay.addLayout(head)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.stack = QVBoxLayout(self.body)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.stack.setSpacing(0)
        self.stack.addStretch(1)
        self.area.setWidget(self.body)
        lay.addWidget(self.area, 1)
        self.line = QFrame(self.body)
        self.line.setStyleSheet(f"background: {C['accent']};")
        self.line.setFixedHeight(2)
        self.line.hide()
        self.empty = QLabel("Nothing to export yet.\nChoose settings and press Export now,\nor add several and run them in one go.")
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setProperty("role", "dim")
        self.empty.setWordWrap(True)
        lay.addWidget(self.empty, 1)
        self.queue.changed.connect(self.refresh)
        self.queue.updated.connect(self._updated)
        self.refresh()

    def order(self) -> list[QueueItem]:
        """Running, then waiting in order, then finished with the newest first."""
        items = self.queue.items
        return ([i for i in items if i.state == "running"] + [i for i in items if i.state == "waiting"]
                + sorted((i for i in items if i.state in OVER), key=lambda i: -i.ended))

    def refresh(self) -> None:
        items = self.order()
        ids = {i.id for i in items}
        for old in [k for k in self.rows if k not in ids]:
            self.rows.pop(old).deleteLater()
        for n, it in enumerate(items):
            row = self.rows.get(it.id)
            if row is None:
                row = self.rows[it.id] = ItemRow(self, it)
                row.dragged.connect(lambda p, i=it.id: self._drag(i, p))
                row.dropped.connect(lambda i=it.id: self._drop(i))
            else:
                row.show_item(it)
            if self.stack.indexOf(row) != n:
                self.stack.removeWidget(row)
                self.stack.insertWidget(n, row)
        self.area.setVisible(bool(items))
        self.empty.setVisible(not items)
        waiting = len(self.queue.waiting)
        on = self.queue.current is not None
        self.title.setText(f"{'Exporting' if on else 'Queue'}" + (f", {waiting} waiting" if waiting else ""))
        self.run.setText("Go on" if self.queue.paused else "Pause" if on else "Start")
        self.run.setVisible(on or waiting > 0)
        self.run.setProperty("role", "" if on and not self.queue.paused else "primary")
        self.run.style().unpolish(self.run)
        self.run.style().polish(self.run)

    def _updated(self, item_id: str) -> None:
        row, it = self.rows.get(item_id), self.queue.item(item_id)
        if row is not None and it is not None:
            row.show_item(it)

    def _run(self) -> None:
        q = self.queue
        if q.paused:
            q.resume()
        elif q.current is not None:
            q.pause()
        else:
            q.start()

    # ---- order
    def _drag(self, item_id: str, pos: QPoint) -> None:
        y = self.body.mapFromGlobal(pos).y()
        waiting = [self.rows[i.id] for i in self.queue.waiting]
        at = next((r for r in waiting if y < r.y() + r.height() // 2), None)
        self._target = at.id if at else ""
        edge = at.y() if at else waiting[-1].y() + waiting[-1].height()
        self.line.setGeometry(0, max(0, edge - 1), self.body.width(), 2)
        self.line.show()
        self.line.raise_()

    def _drop(self, item_id: str) -> None:
        self.line.hide()
        self.queue.move(item_id, self._target)

    def nudge(self, item_id: str, by: int) -> None:
        ids = [i.id for i in self.queue.waiting]
        if item_id not in ids:
            return
        k = ids.index(item_id)
        to = k + by
        if 0 <= to < len(ids):
            after = to + 1 if by > 0 else to
            self.queue.move(item_id, ids[after] if after < len(ids) else "")
            self.rows[item_id].setFocus()

    # ---- menus
    def item_menu(self, item_id: str, pos: QPoint) -> None:
        q, it = self.queue, self.queue.item(item_id)
        if it is None:
            return
        m = QMenu(self)
        if it.state == "done" and os.path.exists(it.path):
            m.addAction("Open", lambda: open_file(it.path))
            m.addAction("Open folder", lambda: show_in_folder(it.path))
        if it.state in OVER:
            m.addAction("Export again" if it.state == "done" else "Try again", lambda: q.retry(item_id))
        if it.state == "waiting":
            m.addAction("Move up", lambda: self.nudge(item_id, -1))
            m.addAction("Move down", lambda: self.nudge(item_id, 1))
        if it.state == "running":
            m.addAction("Go on" if q.paused else "Pause", self._run)
            m.addAction("Cancel", lambda: q.cancel(item_id))
        else:
            m.addSeparator()
            m.addAction("Remove from the list", lambda: q.remove(item_id))
        m.exec(pos)
        m.deleteLater()

    def _menu(self, pos: QPoint) -> None:
        q, settings = self.queue, self.services.settings
        m = QMenu(self)
        a = m.addAction("Clear finished", q.clear_finished)
        a.setEnabled(any(i.state in OVER for i in q.items))
        if q.current is not None and q.waiting:
            stop = m.addAction("Stop after this one")
            stop.setCheckable(True)
            stop.setChecked(not q.on)
            stop.triggered.connect(lambda on: q.stop() if on else q.start())
        m.addSeparator()
        tell = m.addAction("Tell me when it is finished")
        tell.setCheckable(True)
        tell.setChecked(settings["export.tell"])
        tell.triggered.connect(lambda on: settings.set("export.tell", on))
        m.exec(pos)
        m.deleteLater()

    def sizeHint(self) -> QSize:
        return QSize(360, 400)


def create(session, services) -> QWidget:
    return QueuePanel(session, services)
