"""Live scopes: one, two or four panes that measure the picture on screen."""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...color import scopes as measure
from ..icons import icon
from ..theme import color
from . import glyphs  # noqa: F401  (adds the icons)
from .bits import tool_button
from .target import target_for
from .worker import Worker

KINDS = (
    ("waveform", "Waveform"), ("waveform_rgb", "Waveform, RGB"), ("parade", "Parade"), ("vectorscope", "Vectorscope"),
    ("vectorscope_2x", "Vectorscope 2x"), ("histogram", "Histogram"), ("histogram_rgb", "Histogram by channel"),
    ("chromaticity", "Chromaticity"),
)
NAMES = dict(KINDS)
SQUARE = ("vectorscope", "vectorscope_2x", "chromaticity")
FIRST = ("parade", "vectorscope", "waveform", "histogram")
INTERVAL = 0.06  # seconds between measurements while playing
SETTING = "grade.scopes"


def draw(kind: str, rgb: np.ndarray, w: int, h: int, gain: float) -> np.ndarray:
    """One scope as RGBA, ``w`` x ``h`` pixels (the square ones as large as fits)."""
    side = max(32, min(w, h))
    if kind == "waveform":
        return measure.waveform(rgb, w, h, "luma", gain)
    if kind == "waveform_rgb":
        return measure.waveform(rgb, w, h, "rgb", gain)
    if kind == "parade":
        return measure.parade(rgb, w, h, gain)
    if kind == "vectorscope":
        return measure.vectorscope(rgb, side, 1.0, True, gain)
    if kind == "vectorscope_2x":
        return measure.vectorscope(rgb, side, 2.0, True, gain)
    if kind == "histogram":
        return measure.histogram(rgb, w, h, "rgb")
    if kind == "histogram_rgb":
        return measure.histogram(rgb, w, h, "parade")
    return measure.chromaticity(rgb, side, gain=gain)


class ScopePane(QWidget):
    """Shows one scope with its scale. The name in the corner opens the list of kinds."""

    def __init__(self, kind: str, changed):
        super().__init__()
        self.kind = kind
        self._changed = changed
        self.image: QImage | None = None
        self._image_kind = ""
        self.setMinimumSize(110, 70)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.title = QToolButton(self)
        self.title.setCursor(Qt.PointingHandCursor)
        self.title.setToolTip("Choose a scope")
        self.title.setPopupMode(QToolButton.InstantPopup)
        self.title.setStyleSheet(
            f"QToolButton {{ color: {color('text_dim').name()}; font-size: 11px; padding: 2px 5px; border-radius: 3px; }}"
            f"QToolButton:hover {{ color: {color('text').name()}; }}"
            f"QToolButton:focus {{ border: 1px solid {color('focus').name()}; }}"
            "QToolButton::menu-indicator { image: none; }")
        menu = QMenu(self.title)
        self._acts = {}
        for k, name in KINDS:
            a = self._acts[k] = menu.addAction(name, lambda k=k: self.set_kind(k))
            a.setCheckable(True)
        self.title.setMenu(menu)
        self.set_kind(kind, False)

    def set_kind(self, kind: str, tell: bool = True) -> None:
        self.kind = kind
        self.title.setText(NAMES[kind])
        self.title.adjustSize()
        self.title.move(2, 2)
        self.setAccessibleName(f"{NAMES[kind]} scope")
        for k, a in self._acts.items():
            a.setChecked(k == kind)
        if tell:
            self._changed()
        self.update()

    def area(self) -> QRectF:
        """Where the scope is drawn: clear of its name above and its numbers on the left."""
        left = 30 if self.kind.startswith(("waveform", "parade")) else 6
        return QRectF(left, 24, max(32, self.width() - left - 6), max(32, self.height() - 24 - (18 if self.kind.startswith("histogram") else 12 if self.kind.startswith("vector") else 4)))

    def pixels(self) -> tuple[int, int]:
        r, k = self.area(), self.devicePixelRatioF()
        return int(min(r.width() * k, 1600)), int(min(r.height() * k, 1200))

    def set_image(self, a: np.ndarray | None, kind: str) -> None:
        if a is None:
            self.image = None
        elif kind == self.kind:
            self.image = QImage(np.ascontiguousarray(a).tobytes(), a.shape[1], a.shape[0], 4 * a.shape[1], QImage.Format_RGBX8888).copy()
            self._image_kind = kind
        self.update()

    def _box(self) -> QRectF:
        r = self.area()
        if self.kind in SQUARE:
            side = 14 if self.kind.startswith("vectorscope") else 0  # room for the letters beside the ring
            s = min(r.width() - 2 * side, r.height())
            return QRectF(r.center().x() - s / 2, r.center().y() - s / 2, s, s)
        return r

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        back = color("#{:02x}{:02x}{:02x}".format(*measure.BACK))
        q.fillRect(self.rect(), back)
        f = QFont(self.font())
        f.setPixelSize(10)
        q.setFont(f)
        r = self._box()
        if self.image is None or self._image_kind != self.kind:
            q.setPen(color("text_faint"))
            q.drawText(QRectF(self.rect()), Qt.AlignCenter, "" if self.image else "No picture")
        else:
            q.drawImage(r, self.image)
        q.setPen(QPen(color("text_dim")))
        if self.kind.startswith(("waveform", "parade")):
            for i in range(5):
                y = r.top() + (measure.level_y(i / 4, 1000) + 0.5) / 1000 * r.height()
                q.drawText(QRectF(0, y - 7, r.left() - 5, 14), Qt.AlignRight | Qt.AlignVCenter, str(i * 25))
        elif self.kind.startswith("histogram"):
            for i in range(5):
                x = r.left() + r.width() * i / 4
                w = 30
                left = min(max(x - w / 2, r.left()), r.right() - w)
                q.drawText(QRectF(left, r.bottom() + 1, w, 14), (Qt.AlignLeft if i == 0 else Qt.AlignRight if i == 4 else Qt.AlignHCenter) | Qt.AlignVCenter, str(i * 25))
        elif self.kind.startswith("vectorscope") and r.width() >= 140:
            zoom = 2.0 if self.kind.endswith("2x") else 1.0
            c = r.width() / 2
            for name, x, y in measure.vector_marks(round(r.width()), zoom, 1.0 if zoom == 1 else 0.42):
                dx, dy = x - c, y - c
                n = max(1.0, (dx * dx + dy * dy) ** 0.5)
                p = QPointF(r.left() + x + dx / n * 11, r.top() + y + dy / n * 11)
                q.drawText(QRectF(p.x() - 10, p.y() - 7, 20, 14), Qt.AlignCenter, name)


class ScopesPanel(QWidget):
    def __init__(self, session, services):
        super().__init__()
        self.session, self.services = session, services
        self.player = getattr(services, "player", None)
        self.target = target_for(session, services)
        self.worker = Worker(self)
        saved = self._load()
        self.gain = saved["gain"]
        self.panes = [ScopePane(k, self._kinds_changed) for k in saved["kinds"]]
        self.count = saved["count"]
        self._last: np.ndarray | None = None
        self._at = 0.0
        self._timer = QTimer(self, singleShot=True, interval=30)
        self._timer.timeout.connect(self._measure)
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 4)
        bar.setSpacing(2)
        group = QButtonGroup(self)
        self.counts: dict[int, QToolButton] = {}
        for n, text in ((1, "One scope"), (2, "Two scopes"), (4, "Four scopes")):
            b = self.counts[n] = tool_button(f"layout_{n}", text, lambda n=n: self.set_count(n), checkable=True)
            group.addButton(b)
            bar.addWidget(b)
        bar.addStretch(1)
        sun = QLabel()
        sun.setPixmap(icon("sun").pixmap(QSize(16, 16)))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(-20, 20)
        self.slider.setFixedWidth(90)
        self.slider.setAccessibleName("Scope brightness")
        self.slider.setToolTip("Brightness of the traces")
        self.slider.setValue(round(10 * np.log2(self.gain)))
        self.slider.valueChanged.connect(self._gain)
        bar.addWidget(sun)
        bar.addWidget(self.slider)
        self.grid = QGridLayout()
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(3)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addLayout(bar)
        lay.addLayout(self.grid, 1)
        self._shape = (0, False)
        self.set_count(self.count, False)
        if self.player is not None:
            self.player.frame_ready.connect(self._frame)
        else:
            self.target.watch(self)
        self.target.base_changed.connect(self._without_player)
        session.project_changed.connect(lambda _o, _n: self._without_player())

    # ---- settings
    def _load(self) -> dict:
        v = {}
        try:
            v = dict(self.services.settings[SETTING])
        except (AttributeError, KeyError, TypeError, ValueError):
            pass
        kinds = [k for k in v.get("kinds", ()) if k in NAMES]
        n = v.get("count", 2)
        return {"count": n if n in (1, 2, 4) else 2, "kinds": (kinds + list(FIRST[len(kinds):]))[:4],
                "gain": min(max(float(v.get("gain", 1.0)), 0.25), 4.0)}

    def _save(self) -> None:
        s = getattr(self.services, "settings", None)
        if s is not None:
            s.set(SETTING, {"count": self.count, "kinds": [p.kind for p in self.panes], "gain": self.gain})

    def set_count(self, n: int, save: bool = True) -> None:
        self.count = n
        self.counts[n].setChecked(True)
        self._arrange(True)
        if save:
            self._save()
        self.request()

    def _arrange(self, force: bool = False) -> None:
        side_by_side = self.width() >= self.height() * 1.25
        if not force and self._shape == (self.count, side_by_side):
            return
        self._shape = (self.count, side_by_side)
        for i, p in enumerate(self.panes):
            self.grid.removeWidget(p)
            p.setVisible(i < self.count)
            if i < self.count:
                row, col = divmod(i, 2) if self.count == 4 else (0, i) if side_by_side else (i, 0)
                self.grid.addWidget(p, row, col)
        # A single row keeps all the height, and the other way round.
        for i in range(2):
            self.grid.setRowStretch(i, 1 if i == 0 or self.count == 4 or (self.count == 2 and not side_by_side) else 0)
            self.grid.setColumnStretch(i, 1 if i == 0 or self.count == 4 or (self.count == 2 and side_by_side) else 0)

    def _gain(self, v: int) -> None:
        self.gain = float(2 ** (v / 10))
        self._save()
        self.request()

    def _kinds_changed(self) -> None:
        self._save()
        self.request()

    # ---- measuring
    def _frame(self, img, _frame: int) -> None:
        self._last = img
        self.request()

    def _without_player(self) -> None:
        """Before the player has shown anything, the small picture has to do."""
        if self.player is None or self.player.last_frame is None:
            job = self.target.graded(self.target.shown, self.target.frame) if self.target.grade.enabled else None
            if job is not None and self.isVisible():
                self.worker.run("small", lambda: (np.clip(job()[..., :3], 0, 1) * 255 + 0.5).astype(np.uint8), self._small)

    def _small(self, img) -> None:
        if self.player is None or self.player.last_frame is None:
            self._last = img
            self.request()

    def request(self) -> None:
        """Measure soon, at most every ``INTERVAL``, and never while hidden."""
        if self.isVisible() and not self._timer.isActive():
            self._timer.start(max(0, int((self._at + INTERVAL - time.monotonic()) * 1000)))

    def _measure(self) -> None:
        img = self._last
        self._at = time.monotonic()
        shown = self.panes[: self.count]
        if img is None:
            for p in shown:
                p.set_image(None, p.kind)
            return
        jobs = [(p, p.kind, *p.pixels()) for p in shown]
        gain = self.gain

        def work():
            return [(p, kind, draw(kind, img, w, h, gain)) for p, kind, w, h in jobs]

        self.worker.run("scopes", work, self._show)

    def _show(self, out) -> None:
        for p, kind, a in out:
            p.set_image(a, kind)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if self.player is not None and self.player.last_frame is not None:
            self._last = self.player.last_frame
        self.target.wake()
        self.request()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._arrange()
        self.request()


def create(session, services) -> QWidget:
    return ScopesPanel(session, services)
