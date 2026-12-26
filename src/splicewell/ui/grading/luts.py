"""Look files (LUTs): a folder shown as small pictures of the current frame, one click to use."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QStackedLayout,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from ...color import lut as luts
from ..theme import color
from .fields import ParamField
from .secondary import tool_button
from .target import GradeTarget

EFFECT = "color.lut"
SUFFIXES = (".cube", ".3dl")
LIMIT = 2000  # files listed from one folder
PIC = Qt.UserRole + 1


def scan(folder: str) -> list[Path]:
    """The look files in a folder and the folders below it, by name."""
    out: list[Path] = []
    for base, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        out += [Path(base) / f for f in sorted(files, key=str.lower) if f.lower().endswith(SUFFIXES) and not f.startswith(".")]
        if len(out) >= LIMIT:
            return out[:LIMIT]
    return out


class PictureTile(QStyledItemDelegate):
    """A picture with its name below, used by the LUT list and the looks."""

    def __init__(self, parent, size: QSize):
        super().__init__(parent)
        self.size = size

    def sizeHint(self, _o, _i) -> QSize:
        return QSize(self.size.width() + 10, self.size.height() + 28)

    def paint(self, q: QPainter, o, index) -> None:
        q.save()
        q.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        r = QRectF(o.rect).adjusted(4, 3, -4, -3)
        pic = QRectF(r.left(), r.top(), r.width(), r.height() - 20)
        on, over = bool(o.state & QStyle.State_Selected), bool(o.state & QStyle.State_MouseOver)
        path = QPainterPath()
        path.addRoundedRect(pic, 4, 4)
        q.fillPath(path, color("field"))
        pm = index.data(PIC)
        if isinstance(pm, QPixmap) and not pm.isNull():
            q.save()
            q.setClipPath(path)
            k = max(pic.width() / pm.width(), pic.height() / pm.height())
            s = QRectF(0, 0, pm.width() * k, pm.height() * k)
            s.moveCenter(pic.center())
            q.drawPixmap(s, pm, QRectF(pm.rect()))
            q.restore()
        q.setPen(QPen(color("accent" if on else "text_faint" if over else "line"), 2 if on else 1))
        q.setBrush(Qt.NoBrush)
        q.drawPath(path)
        q.setPen(color("text" if on or over else "text_dim"))
        text = q.fontMetrics().elidedText(index.data(Qt.DisplayRole) or "", Qt.ElideRight, int(r.width()) - 4)
        q.drawText(QRectF(r.left() + 2, pic.bottom() + 2, r.width() - 4, 18), Qt.AlignLeft | Qt.AlignVCenter, text)
        q.restore()


class _Tiles(QListWidget):
    """Tiles that share the width between them, so there is never an empty strip at the side."""

    def __init__(self, size: QSize):
        super().__init__()
        self._least, self._shape = size.width(), size.height() / size.width()
        self._tile = PictureTile(self, QSize(size))
        self.setItemDelegate(self._tile)

    def resizeEvent(self, e) -> None:
        room = self.width() - self.verticalScrollBar().sizeHint().width() - 4
        columns = max(1, (room + 4) // (self._least + 10))
        w = room // columns - 10
        if w > 20 and w != self._tile.size.width():
            self._tile.size = QSize(w, round(w * self._shape))
            self.scheduleDelayedItemsLayout()
        super().resizeEvent(e)


def picture_list(size: QSize, name: str) -> QListWidget:
    """``size`` is the smallest picture; they grow to fill the width."""
    w = _Tiles(size)
    w.setViewMode(QListWidget.IconMode)
    w.setResizeMode(QListWidget.Adjust)
    w.setMovement(QListWidget.Static)
    w.setUniformItemSizes(True)
    w.setMouseTracking(True)
    w.setSpacing(0)
    w.setAccessibleName(name)
    w.setVerticalScrollMode(QListWidget.ScrollPerPixel)
    w.setContextMenuPolicy(Qt.CustomContextMenu)
    w.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    return w


class LutTool(QWidget):
    def __init__(self, target: GradeTarget):
        super().__init__()
        self.target = target
        self.settings = getattr(target.services, "settings", None)
        self.files: list[Path] = []
        self._pics: dict[str, QPixmap] = {}
        self._epoch = 0
        self.folder = ""
        self.pick = QPushButton("Choose folder")
        self.pick.setToolTip("Show the .cube and .3dl files of a folder")
        self.pick.clicked.connect(self.choose_folder)
        self.where = QLabel()
        self.where.setProperty("role", "dim")
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search")
        self.search.setClearButtonEnabled(True)
        self.search.setMaximumWidth(130)
        self.search.textChanged.connect(lambda _t: self._filter())
        self.again = tool_button("reset", "Read the folder again", self.reload)
        top = QHBoxLayout()
        top.setSpacing(4)
        top.addWidget(self.pick)
        top.addWidget(self.where, 1)
        top.addWidget(self.search)
        top.addWidget(self.again)
        self.list = picture_list(QSize(96, 54), "Look files")
        self.list.itemClicked.connect(lambda it: self.use(it.data(Qt.UserRole)))
        self.list.itemActivated.connect(lambda it: self.use(it.data(Qt.UserRole)))
        self.list.customContextMenuRequested.connect(self._menu)
        self.list.verticalScrollBar().valueChanged.connect(lambda _v: self._draw())
        self.hint = QLabel("Choose a folder of .cube or .3dl files to see each one on the current picture.")
        self.hint.setAlignment(Qt.AlignCenter)
        self.hint.setWordWrap(True)
        self.hint.setProperty("role", "dim")
        self.stack = QStackedLayout()
        self.stack.addWidget(self.hint)
        self.stack.addWidget(self.list)
        self.used = QLabel()
        self.used.setProperty("role", "dim")
        self.amount = ParamField(target, EFFECT, "intensity", "Intensity", factor=100.0, unit="%", decimals=0)
        self.amount.setMaximumWidth(130)
        self.off = tool_button("close", "Remove the LUT from this node", lambda: target.reset(EFFECT, None, "Remove LUT"))
        foot = QHBoxLayout()
        foot.setSpacing(4)
        foot.addWidget(self.used, 1)
        foot.addWidget(self.amount)
        foot.addWidget(self.off)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(4)
        lay.addLayout(top)
        lay.addLayout(self.stack, 1)
        lay.addLayout(foot)
        target.base_changed.connect(self._new_base)
        saved = self._saved_folder()
        if saved:
            self.set_folder(saved, keep=False)

    # ---- the folder
    def _saved_folder(self) -> str:
        f = self.settings["folders"].get("luts", "") if self.settings is not None else ""
        return f if f and Path(f).is_dir() else ""

    def choose_folder(self) -> None:
        f = QFileDialog.getExistingDirectory(self, "Folder with look files", self.folder or str(Path.home()))
        if f:
            self.set_folder(f)

    def set_folder(self, folder: str, keep: bool = True) -> None:
        self.folder = folder
        if keep and self.settings is not None:
            self.settings.remember_folder("luts", folder)
        self.reload()

    def reload(self) -> None:
        if self.folder:
            folder = self.folder
            self.target.worker.run("lut folder", lambda: (folder, scan(folder)), self._scanned)

    def _scanned(self, out) -> None:
        folder, files = out
        if folder != self.folder:
            return
        self.files = files
        self._pics.clear()
        self.list.clear()
        for f in files:
            it = QListWidgetItem(f.stem)
            it.setData(Qt.UserRole, str(f))
            it.setToolTip(str(f))
            self.list.addItem(it)
        self.where.setText(f"{Path(folder).name}, {len(files)}{'+' if len(files) >= LIMIT else ''}")
        self.where.setToolTip(folder)
        self.hint.setText("There are no .cube or .3dl files in this folder.")
        self.stack.setCurrentIndex(1 if files else 0)
        self._filter()
        self.refresh()

    def _filter(self) -> None:
        words = self.search.text().lower().split()
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setHidden(not all(w in it.text().lower() for w in words))
        self._draw()

    # ---- small pictures
    def _new_base(self) -> None:
        self._epoch += 1
        self._pics.clear()
        self._draw()

    def _draw(self) -> None:
        """Make the pictures that are in view, a few at a time."""
        base = self.target.base
        if base is None or not self.isVisible() or not self.files:
            return
        r = self.list.viewport().rect().adjusted(0, -40, 0, 120)
        todo = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            p = it.data(Qt.UserRole)
            if not it.isHidden() and p not in self._pics and self.list.visualItemRect(it).intersects(r):
                todo.append(p)
                if len(todo) == 6:
                    break
        if not todo:
            return
        small, epoch = base[::2, ::2], self._epoch

        def job():
            out = {}
            for p in todo:
                lut = luts.load(p)
                if lut is not None:
                    rgb = np.clip(lut.apply(small[..., :3]) * 255 + 0.5, 0, 255).astype(np.uint8)
                    out[p] = QImage(np.ascontiguousarray(rgb).tobytes(), rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format_RGB888).copy()
                else:
                    out[p] = QImage()
            return epoch, out

        self.target.worker.run("lut pictures", job, self._drawn)

    def _drawn(self, out) -> None:
        epoch, pics = out
        if epoch == self._epoch:
            for i in range(self.list.count()):
                it = self.list.item(i)
                p = it.data(Qt.UserRole)
                if p in pics:
                    self._pics[p] = QPixmap.fromImage(pics[p]) if not pics[p].isNull() else QPixmap()
                    it.setData(PIC, self._pics[p])
                    if pics[p].isNull():
                        it.setToolTip(f"{p}\nThis file can't be read as a LUT.")
        self._draw()

    # ---- use
    def use(self, path: str) -> None:
        if path == self.target.value(EFFECT, "file"):
            return
        if luts.load(path) is None:
            self.target.session.status.emit(f"{Path(path).name} can't be read as a LUT.")
            return
        self.target.set(EFFECT, {"file": path}, "Apply LUT")

    def _menu(self, pos) -> None:
        it = self.list.itemAt(pos)
        if it is None:
            return
        m = QMenu(self)
        m.addAction("Apply to this node", lambda: self.use(it.data(Qt.UserRole))).setEnabled(self.target.editable)
        m.addAction("Remove the LUT from this node", lambda: self.target.reset(EFFECT, None, "Remove LUT")).setEnabled(self.target.differs(EFFECT))
        m.exec(self.list.viewport().mapToGlobal(pos))

    def refresh(self) -> None:
        f = self.target.value(EFFECT, "file") or ""
        on = bool(f)
        missing = on and not Path(f).exists()
        self.used.setText((f"{Path(f).name} is missing" if missing else Path(f).stem) if on else "No LUT on this node")
        self.used.setToolTip(f)
        self.amount.setEnabled(on)
        self.amount.refresh()
        self.off.setEnabled(on)
        self.list.blockSignals(True)
        row = next((i for i in range(self.list.count()) if self.list.item(i).data(Qt.UserRole) == f), -1) if on else -1
        self.list.setCurrentRow(row)
        if row < 0:
            self.list.clearSelection()
        self.list.blockSignals(False)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.target.wake()
        self._draw()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._draw()
