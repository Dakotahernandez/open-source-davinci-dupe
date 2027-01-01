"""Drawn generators: a test chart and a countdown leader, both our own designs."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPen, QPolygonF

from ..text.layout import REF, layout
from ..text.stage import Stage, fill_rect, line, paint_block, qcolor
from .registry import ParamDef
from .titles import CORAL, INK, MARIGOLD, PAPER, TEAL, Phase, choice, clamp, colour, size, text, title


@title("generator.chart", "Test chart", (
    text("label", "Label", "Splicewell", "Look"),
    colour("back", "Background", (0.5, 0.5, 0.5, 1.0)),
    colour("accent", "Accent", MARIGOLD),
), "Focus, framing, colour and grey steps on one card", ("focus", "calibration", "resolution"), category="generator")
def draw_chart(st: Stage, p, ph: Phase) -> None:
    w, h, u = st.tw, st.th, st.u
    dark, light = (0.09, 0.09, 0.1, 1.0), (0.94, 0.94, 0.93, 1.0)
    cx, cy = w / 2, h / 2
    st.rect(0, 0, w, h, p["back"])
    cell = 120 * u
    with st.layer() as q:
        for i in range(-int(cx / cell) - 1, int(cx / cell) + 2):
            line(q, cx + i * cell, 0, cx + i * cell, h, 1.5 * u, (1, 1, 1, 0.28))
        for i in range(-int(cy / cell) - 1, int(cy / cell) + 2):
            line(q, 0, cy + i * cell, w, cy + i * cell, 1.5 * u, (1, 1, 1, 0.28))
        # Safe areas: 90% for action, 80% for words. Ticks mark the middle of each side.
        for share, a in ((0.9, 0.95), (0.8, 0.6)):
            q.setBrush(Qt.NoBrush)
            q.setPen(QPen(qcolor((1, 1, 1, a)), 2 * u))
            q.drawRect(QRectF(cx - w * share / 2, cy - h * share / 2, w * share, h * share))
        t = 26 * u
        for x, y, dx, dy in ((0, cy, 1, 0), (w, cy, -1, 0), (cx, 0, 0, 1), (cx, h, 0, -1)):
            q.setPen(Qt.NoPen)
            q.setBrush(qcolor(p["accent"]))
            q.drawPolygon(QPolygonF([QPointF(x, y), QPointF(x + dx * t * 1.5 - dy * t, y + dy * t * 1.5 - dx * t), QPointF(x + dx * t * 1.5 + dy * t, y + dy * t * 1.5 + dx * t)]))
        # Corner marks: if one is cut, the frame is cropped.
        arm, pen = 90 * u, 8 * u
        for sx in (1, -1):
            for sy in (1, -1):
                x, y = (0 if sx > 0 else w) + sx * pen / 2, (0 if sy > 0 else h) + sy * pen / 2
                q.setPen(QPen(qcolor(light), pen, Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin))
                q.setBrush(Qt.NoBrush)
                q.drawPolyline(QPolygonF([QPointF(x + sx * arm, y), QPointF(x, y), QPointF(x, y + sy * arm)]))
        r = 400 * u
        q.setPen(Qt.NoPen)
        q.setBrush(qcolor(dark))
        q.drawEllipse(QPointF(cx, cy), r, r)
        q.setBrush(Qt.NoBrush)
        q.setPen(QPen(qcolor(light), 5 * u))
        q.drawEllipse(QPointF(cx, cy), r, r)
        # Focus star: spokes blur into grey where the lens or the scaling gives up.
        rs, n = 132 * u, 36
        sy_ = cy - 172 * u
        q.setPen(Qt.NoPen)
        q.setBrush(qcolor(light))
        q.drawEllipse(QPointF(cx, sy_), rs, rs)
        q.setBrush(qcolor(dark))
        for i in range(n):
            a0, a1 = math.tau * i / n, math.tau * (i + 0.5) / n
            q.drawPolygon(QPolygonF([QPointF(cx, sy_), QPointF(cx + rs * math.cos(a0), sy_ + rs * math.sin(a0)), QPointF(cx + rs * math.cos(a1), sy_ + rs * math.sin(a1))]))
        q.setBrush(Qt.NoBrush)
        q.setPen(QPen(qcolor(light), 5 * u))
        q.drawEllipse(QPointF(cx, sy_), rs, rs)
        # Line groups, 1 to 4 pixels wide at timeline size.
        y0, gh = cy - 236 * u, 128 * u
        for side in (-1, 1):
            x = cx + side * (rs + 24 * u)
            for px_ in (4, 3, 2, 1):
                for i in range(4):
                    a = x + side * i * 2 * px_
                    l, rr = (a, a + px_) if side > 0 else (a - px_, a)
                    fill_rect(q, round(l), y0, round(l) + px_ if side > 0 else round(rr), y0 + gh * (0.45 + 0.55 * px_ / 4), light)
                x += side * (8 * px_ + 8 * u)
        # Eleven greys in even steps, then the six pure colours at three quarters.
        sw, sh = 612 * u / 11, 74 * u
        left, top = cx - 306 * u, cy + 98 * u
        for i in range(11):
            v = i / 10
            fill_rect(q, left + i * sw, top, left + (i + 1) * sw + 0.5, top + sh, (v, v, v, 1))
        cw = 612 * u / 6
        for i, c in enumerate(((1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 1))):
            fill_rect(q, left + i * cw, top + sh, left + (i + 1) * cw + 0.5, top + sh * 1.62, (*(0.75 * k for k in c), 1))
        name = layout(p["label"].strip(), "Sans", 700, tracking=-6)
        s1 = min(68 * u, 520 * u * REF / max(name.width, 1))
        paint_block(q, name, cx, cy + 50 * u, s1, light, "center")
        fps = ph.duration / ph.total if ph.total else 0
        info = layout(f"{round(w)} x {round(h)}   {fps:.3f}".rstrip("0").rstrip(".") + " fps", "Mono", 400)
        paint_block(q, info, cx, cy + 266 * u, 30 * u, light, "center")
        # Colours a camera should hold, down both sides.
        for i, c in enumerate((CORAL, MARIGOLD, TEAL, (0.86, 0.68, 0.58, 1), (0.48, 0.32, 0.25, 1), (0.25, 0.36, 0.56, 1))):
            side, row = (-1, i) if i < 3 else (1, i - 3)
            x, y, d = cx + side * (r + (cx - r) * 0.48), cy + (row - 1) * 205 * u, 74 * u
            if cx - r > 2.4 * d:
                fill_rect(q, x - d, y - d, x + d, y + d, c)
                q.setBrush(Qt.NoBrush)
                q.setPen(QPen(qcolor(light), 4 * u))
                q.drawRect(QRectF(x - d, y - d, 2 * d, 2 * d))


@title("generator.leader", "Countdown leader", (
    ParamDef("start", "Count from", "int", 5, 2, 60, 1, animatable=False),
    choice("style", "Style", "dusk", (("dusk", "Dusk"), ("paper", "Paper"))),
    text("reel", "Reel", "REEL 1", "Look"),
    size("size", "Number size", 430.0, "Look", 900),
    colour("accent", "Accent", MARIGOLD),
), "Seconds counting down before a programme. The last frame of 2 is followed by clear frames", ("sync", "head", "film"), always_moves=True, category="generator")
def draw_leader(st: Stage, p, ph: Phase) -> None:
    w, h, u = st.tw, st.th, st.u
    paper = p["style"] == "paper"
    back, ink = ((0.90, 0.87, 0.80, 1), (0.14, 0.12, 0.11, 1)) if paper else (INK, PAPER)
    acc = p["accent"]
    left = p["start"] - ph.seconds
    n = math.ceil(left - 1e-6)
    st.rect(0, 0, w, h, back)
    cx, cy = w / 2, h / 2
    fps = ph.duration / ph.total if ph.total else 24.0
    if n < 2:  # nothing to see for the last two seconds, so a cut can hide in it
        return
    part = clamp(n - left)
    reach = math.hypot(cx, cy)
    r1, r2 = 430 * u, 372 * u
    # A tide rises through the frame once each second, its edge leaning as it goes.
    ang = -math.pi / 2 + math.tau * part
    steps = max(int(48 * part), 1)
    fan = [QPointF(cx, cy)] + [QPointF(cx + reach * math.cos(a), cy + reach * math.sin(a)) for a in np.linspace(-math.pi / 2, ang, steps + 1)]
    with st.layer() as q:
        q.setPen(Qt.NoPen)
        q.setBrush(qcolor(acc, 0.16 if not paper else 0.34))
        q.drawPolygon(QPolygonF(fan))
        line(q, 0, cy, w, cy, 2 * u, (*ink[:3], 0.35))
        line(q, cx, 0, cx, h, 2 * u, (*ink[:3], 0.35))
        line(q, cx, cy, cx + reach * math.cos(ang), cy + reach * math.sin(ang), 4 * u, acc)
        q.setBrush(qcolor(back))
        q.setPen(QPen(qcolor(ink), 5 * u))
        q.drawEllipse(QPointF(cx, cy), r1, r1)
        # One tick for each frame of the second. The ones gone by are lit.
        ticks = max(round(fps), 1)
        now = int(part * ticks + 1e-3)
        for i in range(ticks):
            a = -math.pi / 2 + math.tau * i / ticks
            long_ = 30 * u if i % max(ticks // 4, 1) == 0 else 18 * u
            c, s = math.cos(a), math.sin(a)
            line(q, cx + (r2 + 34 * u) * c, cy + (r2 + 34 * u) * s, cx + (r2 + 34 * u - long_) * c, cy + (r2 + 34 * u - long_) * s, min(7 * u, 700 * u / ticks),
                 acc if i <= now else (*ink[:3], 0.28), Qt.RoundCap)
        num = layout(str(n), "Sans", 800, tracking=-30)
        px = p["size"] * u * (1 if n < 10 else 0.74)
        paint_block(q, num, cx, cy + num.cap * px / REF / 2, px, ink, "center")
        s = 30 * u
        m = 64 * u
        lab = layout(p["reel"].strip(), "Sans", 700, tracking=120)
        paint_block(q, lab, m, m + lab.cap * s / REF, s, ink, "left")
        cnt = layout(f"{n:02}:{int((1 - part) * ticks + 1e-3):02}", "Mono", 500)
        paint_block(q, cnt, w - m, m + cnt.cap * s / REF, s, ink, "right")
        start = layout("PICTURE START" if ph.seconds < 1 else f"{round(w)} x {round(h)}", "Sans", 700, tracking=120)
        paint_block(q, start, m, h - m, s, ink, "left")
        for i in range(p["start"] - 1 if p["start"] <= 12 else 0):  # what is left, as dots
            q.setPen(QPen(qcolor(ink), 3 * u))
            q.setBrush(qcolor(acc) if i < n - 1 else Qt.NoBrush)
            q.drawEllipse(QPointF(w - m - 9 * u - i * 34 * u, h - m - 9 * u), 9 * u, 9 * u)
