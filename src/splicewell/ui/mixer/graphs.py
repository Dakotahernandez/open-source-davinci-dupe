"""Pictures of what an effect does: the equaliser's curve, and level in against level out."""

from __future__ import annotations

import time
from collections import deque

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ...effects.audio_fx import EQ_BANDS, compressor_curve, eq_response
from ..theme import TAGS, color

BAND_COLOURS = dict(zip([b for b, _l, _k in EQ_BANDS], (TAGS["sand"], TAGS["coral"], TAGS["amber"], TAGS["moss"], TAGS["teal"], TAGS["blue"], TAGS["plum"]), strict=True))
F_LO, F_HI = 20.0, 20000.0


def _px(q: QPainter, size: int) -> None:
    f = q.font()
    f.setPixelSize(size)
    q.setFont(f)


def _path(x: np.ndarray, y: np.ndarray) -> QPainterPath:
    p = QPainterPath()
    p.addPolygon(QPolygonF([QPointF(a, b) for a, b in zip(x.tolist(), y.tolist(), strict=True)]))
    return p


class EqGraph(QWidget):
    """Drag a numbered point to move a band, wheel to change its width, double click to turn it off or on."""

    moved = Signal(str, dict, bool)  # band, {param: value}, done
    chosen = Signal(str)

    def __init__(self, params, rate, tap):
        """``params()`` gives plain values, ``rate()`` the sample rate, ``tap()`` the last block of sound or None."""
        super().__init__()
        self.params, self.rate, self.tap = params, rate, tap
        self.band, self._drag, self._hover = "b2", None, ""
        self._spec: np.ndarray | None = None
        self.setMinimumSize(420, 200)
        self.setMouseTracking(True)
        self.setToolTip("Drag a point to shape the sound. The wheel changes how wide it is, double click resets it")
        self._timer = QTimer(self, interval=50)
        self._timer.timeout.connect(self._listen)

    def showEvent(self, _e) -> None:
        self._timer.start()

    def hideEvent(self, _e) -> None:
        self._timer.stop()

    # ---- places
    SPAN = 27.0
    LEFT, FOOT = 26, 16

    def _box(self) -> QRectF:
        return QRectF(self.LEFT, 4, self.width() - self.LEFT - 6, self.height() - self.FOOT - 6)

    def _x(self, f):
        b = self._box()
        return b.left() + b.width() * np.log(np.asarray(f) / F_LO) / np.log(F_HI / F_LO)

    def _y(self, db):
        b = self._box()
        return b.center().y() - np.asarray(db) / self.SPAN * b.height() / 2

    def _freq(self, x: float) -> float:
        b = self._box()
        return float(F_LO * (F_HI / F_LO) ** min(max((x - b.left()) / b.width(), 0), 1))

    def _point(self, band: str, p: dict) -> QPointF:
        g = 0.0 if band in ("lc", "hc") else p[f"{band}_gain"]
        return QPointF(float(self._x(min(max(p[f"{band}_freq"], F_LO), F_HI))), float(self._y(g)))

    def _at(self, pos: QPointF) -> str:
        p = self.params()
        best, near = "", 15.0
        for b, _l, _k in EQ_BANDS:
            d = (self._point(b, p) - pos).manhattanLength()
            if d < near - (3 if b != self.band else 0):
                best, near = b, d
        return best

    # ---- mouse
    def mousePressEvent(self, e) -> None:
        b = self._at(e.position())
        if e.button() == Qt.LeftButton and b:
            self.band, self._drag = b, e.position() - self._point(b, self.params())
            self.chosen.emit(b)
            self.update()

    def _values(self, e) -> dict:
        pos = e.position() - self._drag
        b = self._box()
        out = {f"{self.band}_freq": round(self._freq(pos.x()), 0 if self._freq(pos.x()) > 100 else 1)}
        if self.band in ("lc", "hc"):
            out[f"{self.band}_on"] = True
        else:
            db = (b.center().y() - pos.y()) / (b.height() / 2) * self.SPAN
            out[f"{self.band}_gain"] = 0.0 if abs(db) < 0.4 else round(min(max(db, -24.0), 24.0), 1)
        return out

    def mouseMoveEvent(self, e) -> None:
        if self._drag is not None:
            self.moved.emit(self.band, self._values(e), False)
        else:
            b = self._at(e.position())
            if b != self._hover:
                self._hover = b
                self.setCursor(Qt.PointingHandCursor if b else Qt.ArrowCursor)
                self.update()

    def mouseReleaseEvent(self, e) -> None:
        if self._drag is not None:
            v = self._values(e)
            self._drag = None
            self.moved.emit(self.band, v, True)

    def mouseDoubleClickEvent(self, e) -> None:
        b = self._at(e.position())
        if b:
            self._drag = None
            p = self.params()
            self.moved.emit(b, {f"{b}_on": not p[f"{b}_on"]} if b in ("lc", "hc") else {f"{b}_gain": 0.0}, True)

    def wheelEvent(self, e) -> None:
        b = self._at(e.position()) or self.band
        if b not in ("lc", "hc") and e.angleDelta().y():
            q = self.params()[f"{b}_q"] * (1.12 if e.angleDelta().y() > 0 else 1 / 1.12)
            self.moved.emit(b, {f"{b}_q": round(min(max(q, 0.1), 18.0), 2)}, True)
        e.accept()

    # ---- the sound going through
    def _listen(self) -> None:
        x = self.tap()
        if x is None or len(x) < 256:
            if self._spec is not None:
                self._spec = self._spec - 4
                if self._spec.max() < -100:
                    self._spec = None
                self.update()
            return
        n = len(x)
        s = np.abs(np.fft.rfft(x.mean(1) * np.hanning(n))) * 4 / n
        f = np.fft.rfftfreq(n, 1 / self.rate())
        want = np.geomspace(F_LO, F_HI, 110)
        edge = np.sqrt(want[1:] * want[:-1])
        lo, hi = np.searchsorted(f, np.concatenate([[F_LO * 0.97], edge])), np.searchsorted(f, np.concatenate([edge, [F_HI]]))
        at = np.interp(want, f, s)
        level = np.array([s[a:b].max() if b > a + 1 else v for a, b, v in zip(lo, hi, at, strict=True)])
        db = 20 * np.log10(level + 1e-7) + 4.5 * np.log2(want / 1000) * 0.67  # tilted, so that music looks level
        self._spec = db if self._spec is None else np.maximum(db, self._spec - 3)
        self.update()

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        b, p = self._box(), self.params()
        q.fillRect(b, color("field"))
        _px(q, 9)
        for db in (-24, -12, 0, 12, 24):
            y = float(self._y(db))
            q.setPen(QPen(color("line", 255 if db == 0 else 130), 1))
            q.drawLine(QPointF(b.left(), y), QPointF(b.right(), y))
            q.setPen(color("text_faint"))
            q.drawText(QRectF(0, y - 6, self.LEFT - 5, 12), Qt.AlignRight | Qt.AlignVCenter, f"{db:+d}" if db else "0")
        for f in (20, 30, 40, 50, 100, 200, 300, 400, 500, 1000, 2000, 3000, 4000, 5000, 10000, 20000):
            x = float(self._x(f))
            named = f in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
            q.setPen(QPen(color("line", 130 if named else 60), 1))
            q.drawLine(QPointF(x, b.top()), QPointF(x, b.bottom()))
            if named:
                q.setPen(color("text_faint"))
                text = f"{f // 1000}k" if f >= 1000 else str(f)
                box = QRectF(x - 16, b.bottom() + 2, 32, 12)
                box.moveRight(min(box.right(), self.width() - 1.0))
                q.drawText(box, Qt.AlignCenter if f < 20000 else Qt.AlignRight, text)
        q.setClipRect(b)
        if self._spec is not None:
            x = self._x(np.geomspace(F_LO, F_HI, len(self._spec)))
            y = np.clip(b.bottom() - (self._spec + 84) / 84 * b.height(), b.top(), b.bottom())
            area = _path(np.concatenate([[b.left()], x, [b.right()]]), np.concatenate([[b.bottom()], y, [b.bottom()]]))
            q.fillPath(area, color("info", 38))
        freqs = np.geomspace(F_LO, F_HI, 320)
        xs, rate = self._x(freqs), self.rate()
        mid = float(self._y(0))
        c = eq_response(p, freqs, rate, self.band)
        if np.abs(c).max() > 0.01:
            y = np.clip(self._y(c), b.top() - 5, b.bottom() + 5)
            area = _path(np.concatenate([[xs[0]], xs, [xs[-1]]]), np.concatenate([[mid], y, [mid]]))
            col = color(BAND_COLOURS[self.band], 46)
            q.fillPath(area, col)
        y = np.clip(self._y(eq_response(p, freqs, rate)), b.top() - 5, b.bottom() + 5)
        q.setPen(QPen(color("text"), 1.8))
        q.setBrush(Qt.NoBrush)
        q.drawPath(_path(xs, y))
        q.setClipping(False)
        _px(q, 10)
        for n, (band, _l, kind) in enumerate(EQ_BANDS, 1):
            pt = self._point(band, p)
            on = p[f"{band}_on"] if kind in ("low_cut", "high_cut") else abs(p[f"{band}_gain"]) > 0.005
            col = color(BAND_COLOURS[band])
            r = 9 if band == self.band else 8 if band == self._hover else 7.5
            q.setPen(QPen(color("text") if band == self.band else col, 1.4))
            q.setBrush(col if on else color("panel"))
            q.drawEllipse(pt, r, r)
            q.setPen(color("accent_text") if on else col)
            q.drawText(QRectF(pt.x() - 8, pt.y() - 8, 16, 16), Qt.AlignCenter, str(n))


class LevelGraph(QWidget):
    """Level in against level out for a compressor or gate, with how much it is turning down now and lately."""

    SECONDS = 6.0

    def __init__(self, kind: str, params, proc):
        super().__init__()
        self.kind, self.params, self.proc = kind, params, proc
        self.past: deque[tuple[float, float]] = deque(maxlen=400)
        self.setMinimumSize(420, 180)
        self._timer = QTimer(self, interval=40)
        self._timer.timeout.connect(self._listen)

    def showEvent(self, _e) -> None:
        self._timer.start()

    def hideEvent(self, _e) -> None:
        self._timer.stop()

    def _listen(self) -> None:
        p = self.proc()
        if p is not None:
            self.past.append((time.monotonic(), float(p.reduction)))
            self.update()
        elif self.past and time.monotonic() - self.past[-1][0] < self.SECONDS:
            self.update()

    def curve(self, level: np.ndarray) -> np.ndarray:
        p = self.params()
        if self.kind == "audio.gate":
            return level - np.clip((p["threshold"] - level) * (p["ratio"] - 1), 0, p["range"])
        return level - compressor_curve(level, p["threshold"], p["ratio"], p["knee"]) + p["makeup"]

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        _px(q, 9)
        side = self.height() - 18.0
        has_curve = self.kind in ("audio.compressor", "audio.gate")
        left = 26.0
        if has_curve:
            box = QRectF(left, 2, side, side)
            q.fillRect(box, color("field"))
            lo, hi = -66.0, 6.0

            def at(i, o) -> QPointF:
                return QPointF(box.left() + (i - lo) / (hi - lo) * side, box.bottom() - (o - lo) / (hi - lo) * side)

            for db in (-60, -48, -36, -24, -12, 0):
                q.setPen(QPen(color("line", 255 if db == 0 else 130), 1))
                q.drawLine(at(lo, db), at(hi, db))
                q.drawLine(at(db, lo), at(db, hi))
                q.setPen(color("text_faint"))
                y = at(lo, db).y()
                q.drawText(QRectF(0, y - 6, left - 5, 12), Qt.AlignRight | Qt.AlignVCenter, str(db))
                if db != -48:
                    q.drawText(QRectF(at(db, lo).x() - 14, box.bottom() + 3, 28, 12), Qt.AlignCenter, str(db))
            q.setClipRect(box)
            q.setPen(QPen(color("text_faint"), 1, Qt.DashLine))
            q.drawLine(at(lo, lo), at(hi, hi))
            x = np.linspace(lo, hi, 145)
            o = np.maximum(self.curve(x), lo - 5)
            q.setPen(QPen(color("accent"), 1.8))
            q.drawPath(_path(*np.array([(at(a, b).x(), at(a, b).y()) for a, b in zip(x, o, strict=True)]).T))
            p = self.proc()
            if p is not None and p.level > lo:
                lv = min(p.level, hi)
                q.setPen(QPen(color("text"), 1.2))
                q.setBrush(color("accent"))
                q.drawEllipse(at(lv, float(self.curve(np.array([lv]))[0])), 4.5, 4.5)
            q.setClipping(False)
            left = box.right() + 34
        wide = QRectF(left, 2, self.width() - left - 4, side)
        q.fillRect(wide, color("field"))
        top = 40.0 if self.kind == "audio.gate" else 24.0
        for db in range(0, int(top) + 1, 10 if top > 30 else 6):
            y = wide.top() + db / top * wide.height()
            q.setPen(QPen(color("line", 255 if db == 0 else 130), 1))
            q.drawLine(QPointF(wide.left(), y), QPointF(wide.right(), y))
            q.setPen(color("text_faint"))
            q.drawText(QRectF(wide.left() - 26, y - (0 if db == 0 else 6), 21, 12), Qt.AlignRight | Qt.AlignVCenter, str(-db) if db else "0")
        now = time.monotonic()
        pts = [(wide.right() - (now - t) / self.SECONDS * wide.width(), wide.top() + min(r / top, 1.0) * wide.height())
               for t, r in self.past if now - t < self.SECONDS]
        if len(pts) > 1:
            x, y = np.array(pts).T
            q.setClipRect(wide)
            q.fillPath(_path(np.concatenate([[x[0]], x, [x[-1]]]), np.concatenate([[wide.top()], y, [wide.top()]])), color("danger", 70))
            q.setPen(QPen(color("danger"), 1.4))
            q.setBrush(Qt.NoBrush)
            q.drawPath(_path(x, y))
            q.setClipping(False)
        q.setPen(color("text_dim"))
        _px(q, 10)
        r = self.past[-1][1] if self.past and now - self.past[-1][0] < 0.5 else 0.0
        q.drawText(wide.adjusted(6, 0, -6, -5), Qt.AlignBottom | Qt.AlignLeft, "Turned down by")
        q.setPen(color("text"))
        q.drawText(wide.adjusted(6, 0, -6, -5), Qt.AlignBottom | Qt.AlignRight, f"{r:.1f} dB")
