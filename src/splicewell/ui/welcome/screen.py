"""Recent projects, a new project, and work that a crash left behind."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QFont, QImage, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ... import APP_NAME, __version__
from ..appicon import icon_image
from ..dialogs.base import dim, heading
from ..dialogs.new_project import NewProjectForm
from ..documents import Documents, poster_path, when_text
from ..icons import icon, pixmap
from ..theme import C, color

CARD = QSize(224, 186)
SHOT = 126


class ProjectCard(QAbstractButton):
    """A recent project: its picture, name, folder and date."""

    forget = Signal(str)

    def __init__(self, path: str):
        super().__init__()
        self.path = path
        self.name = Path(path).stem
        self.missing = not os.path.exists(path)
        self.when = "Not found" if self.missing else when_text(datetime.fromtimestamp(os.path.getmtime(path)))
        self.shot = QImage(str(poster_path(path)))
        self.setFixedSize(CARD)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(path)
        self.setAccessibleName(f"{self.name}, {self.when}")
        self.setFocusPolicy(Qt.StrongFocus)

    def contextMenuEvent(self, e) -> None:
        m = QMenu(self)
        m.addAction("Open", self.click)
        m.addAction("Remove from this list", lambda: self.forget.emit(self.path))
        m.exec(e.globalPos())

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        r = self.rect().adjusted(1, 1, -1, -1)
        clip = QPainterPath()
        clip.addRoundedRect(r, 6, 6)
        hot = self.underMouse() or self.hasFocus()
        p.fillPath(clip, color("raised" if hot else "panel"))
        p.save()
        p.setClipPath(clip)
        top = QRect(r.left(), r.top(), r.width(), SHOT)
        p.fillRect(top, color("field"))
        if self.shot.isNull():
            pm = pixmap("film", 40, C["text_faint"])
            p.drawPixmap(top.center().x() - 20, top.center().y() - 20, pm)
        else:
            s = self.shot.size().scaled(top.size(), Qt.KeepAspectRatio if self.shot.height() > self.shot.width()
                                        else Qt.KeepAspectRatioByExpanding)
            p.setOpacity(0.35 if self.missing else 1.0)
            p.setClipRect(top, Qt.IntersectClip)
            p.drawImage(QRect(top.center().x() - s.width() // 2, top.center().y() - s.height() // 2, s.width(), s.height()),
                        self.shot)
        p.restore()
        p.setPen(color("focus" if self.hasFocus() else "line"))
        p.drawPath(clip)
        text = QRect(r.left() + 10, r.top() + SHOT + 8, r.width() - 20, 18)
        f = QFont(self.font())
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        p.setPen(color("text_dim" if self.missing else "text"))
        p.drawText(text, Qt.AlignVCenter, p.fontMetrics().elidedText(self.name, Qt.ElideRight, text.width()))
        p.setFont(self.font())
        p.setPen(color("danger" if self.missing else "text_dim"))
        p.drawText(text.translated(0, 20), Qt.AlignVCenter, self.when)
        p.end()


class Grid(QWidget):
    """Cards in as many columns as fit."""

    GAP = 14

    def __init__(self):
        super().__init__()
        self.cards: list[QWidget] = []
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def set_cards(self, cards: list[QWidget]) -> None:
        for c in self.cards:
            c.hide()
            c.deleteLater()
        self.cards = cards
        for c in cards:
            c.setParent(self)
            c.show()
        self._place()
        self.updateGeometry()

    def _columns(self, width: int) -> int:
        return max(1, (width + self.GAP) // (CARD.width() + self.GAP))

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        rows = -(-len(self.cards) // self._columns(w))
        return rows * (CARD.height() + self.GAP)

    def sizeHint(self) -> QSize:
        return QSize(CARD.width() * 3, self.heightForWidth(self.width()))

    def resizeEvent(self, _e) -> None:
        self._place()

    def _place(self) -> None:
        n = self._columns(self.width())
        for i, c in enumerate(self.cards):
            c.move(i % n * (CARD.width() + self.GAP), i // n * (CARD.height() + self.GAP))
        self.setMinimumHeight(self.heightForWidth(self.width()))


class Welcome(QWidget):
    dismissed = Signal()  # back to the project that is open

    def __init__(self, documents: Documents):
        super().__init__()
        self.documents = documents
        self.setObjectName("welcome")
        self.setStyleSheet(f"#welcome, #recent {{ background: {C['bg']}; }}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._side())
        lay.addWidget(self._main(), 1)
        documents.recent_changed.connect(self.refresh)

    def _side(self) -> QWidget:
        side = QFrame()
        side.setObjectName("side")
        side.setStyleSheet(f"#side {{ background: {C['panel']}; border-right: 1px solid {C['line_soft']}; }}")
        side.setFixedWidth(320)
        col = QVBoxLayout(side)
        col.setContentsMargins(28, 28, 28, 20)
        col.setSpacing(12)
        head = QHBoxLayout()
        mark = QLabel()
        pm = QPixmap.fromImage(icon_image(88))
        pm.setDevicePixelRatio(2)
        mark.setPixmap(pm)
        names = QVBoxLayout()
        names.setSpacing(0)
        title = QLabel(APP_NAME)
        title.setStyleSheet("font-size: 20px; font-weight: 600;")
        names.addWidget(title)
        names.addWidget(dim(f"Version {__version__}"))
        head.addWidget(mark)
        head.addSpacing(6)
        head.addLayout(names, 1)
        col.addLayout(head)
        col.addSpacing(16)
        col.addWidget(heading("New project"))
        self.form = NewProjectForm(label_width=78, field_width=172)
        self.form.accepted.connect(self._create)
        col.addWidget(self.form)
        create = QPushButton("Create project")
        create.setProperty("role", "primary")
        create.setMinimumHeight(30)
        create.clicked.connect(self._create)
        col.addWidget(create)
        col.addSpacing(8)
        open_ = QPushButton(icon("folder_open"), "Open project...")
        open_.setMinimumHeight(30)
        open_.clicked.connect(self.documents.open_dialog)
        col.addWidget(open_)
        self.back = QPushButton("Back to the open project")
        self.back.clicked.connect(self.dismissed)
        col.addWidget(self.back)
        col.addStretch(1)
        self.at_start = QCheckBox("Show this screen at start")
        self.at_start.setChecked(self.documents.settings["general.show_welcome"])
        self.at_start.toggled.connect(lambda on: self.documents.settings.set("general.show_welcome", on))
        col.addWidget(self.at_start)
        return side

    def _main(self) -> QWidget:
        w = QWidget()
        w.setObjectName("recent")
        col = QVBoxLayout(w)
        col.setContentsMargins(32, 28, 20, 0)
        col.setSpacing(14)
        self.lost_box = QVBoxLayout()
        self.lost_box.setSpacing(8)
        col.addLayout(self.lost_box)
        self.title = QLabel("Recent projects")
        self.title.setStyleSheet("font-size: 15px; font-weight: 600;")
        col.addWidget(self.title)
        self.empty = dim("Projects you open or save show up here. You can also drop a project file anywhere on this window.")
        col.addWidget(self.empty)
        self.grid = Grid()
        self.grid.setObjectName("recent")
        area = QScrollArea()
        area.setObjectName("recent")
        area.setWidgetResizable(True)
        area.setWidget(self.grid)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        col.addWidget(area, 1)
        return w

    def _create(self) -> None:
        name, kw = self.form.values()
        self.documents.new(name, **kw)

    # ---- what changes
    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.refresh()

    def refresh(self) -> None:
        if not self.isVisible():
            return
        cards = []
        for p in self.documents.recent():
            c = ProjectCard(p)
            c.clicked.connect(lambda _=False, p=p: self.documents.open(p))
            c.forget.connect(self.documents.forget_recent)
            cards.append(c)
        self.grid.set_cards(cards)
        self.empty.setVisible(not cards)
        self.back.setVisible(bool(self.documents.session.path or self.documents.session.dirty))
        self.at_start.setChecked(self.documents.settings["general.show_welcome"])
        self._show_lost()

    def _show_lost(self) -> None:
        while self.lost_box.count():
            w = self.lost_box.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        for lost in self.documents.lost():
            box = QFrame()
            box.setObjectName("lost")
            box.setStyleSheet(f"#lost {{ background: {C['raised']}; border: 1px solid {C['line']}; "
                              f"border-left: 3px solid {C['accent']}; border-radius: 4px; }}")
            row = QHBoxLayout(box)
            row.setContentsMargins(14, 10, 10, 10)
            words = QVBoxLayout()
            words.setSpacing(2)
            words.addWidget(heading(f"Unsaved work on {lost.name}"))
            words.addWidget(dim(f"{APP_NAME} closed before it was saved. This copy is from {when_text(lost.when).lower()}."))
            row.addLayout(words, 1)
            get = QPushButton("Recover")
            get.setProperty("role", "primary")
            get.clicked.connect(lambda _=False, x=lost: self.documents.recover(x))
            drop = QPushButton("Discard")
            drop.clicked.connect(lambda _=False, x=lost: self._discard(x))
            row.addWidget(drop)
            row.addWidget(get)
            self.lost_box.addWidget(box)

    def _discard(self, lost) -> None:
        from ..dialogs import ask as asking

        if asking.ask(self, f"Discard the unsaved work on {lost.name}?", "It can not be brought back after this.",
                      [("yes", "Discard"), ("no", "Keep it")]) == "yes":
            self.documents.recovery.discard(lost)
            self.refresh()
