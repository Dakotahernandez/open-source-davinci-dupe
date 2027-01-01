"""Handles for the shapes that limit a grading node: ellipse, rectangle, gradient and free shapes."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPen

from ...effects.matte import outline as free_outline
from ...effects.matte import shape_matrix
from .. import theme
from ..grading.target import target_for
from .geometry import Placement, place, rotate, whole
from .handles import dot, near, outline, resize_cursor
from .overlays import Overlay, ViewTransform

SHAPE = "matte.shape"
FREE = ("polygon", "bezier")
SIDES = {"nw": (-0.5, -0.5), "ne": (0.5, -0.5), "se": (0.5, 0.5), "sw": (-0.5, 0.5), "n": (0, -0.5), "e": (0.5, 0), "s": (0, 0.5), "w": (-0.5, 0)}
SOFT_GAP = 16  # widget pixels between the edge and a softness handle at no softness
MERGE = "shape-handles"


class Frame:
    """One shape at one moment, with maps between its own box, the graded picture and the timeline."""

    def __init__(self, pl: Placement, values: dict):
        self.pl, self.p = pl, values
        self.kind = values["shape"]
        self.m, self.o = shape_matrix({**values, "width": max(abs(values["width"]), 1e-4), "height": max(abs(values["height"]), 1e-4)}, pl.width, pl.height)
        self.inv = np.linalg.inv(self.m)

    def out(self, bx: float, by: float, down: float = 0.0) -> tuple[float, float]:
        """Timeline pixels for a place in the shape's box. ``down`` adds picture pixels away along its own y."""
        q = self.m @ (bx, by) + self.o
        if down:
            q = q + np.array(rotate(0, down, self.p["rotation"]))
        return self.pl.to_canvas(q[0] / self.pl.width, q[1] / self.pl.height)

    def source(self, x: float, y: float) -> np.ndarray:
        u, v = self.pl.to_source(x, y)
        return np.array((u * self.pl.width, v * self.pl.height))

    def box(self, x: float, y: float) -> tuple[float, float]:
        b = self.inv @ (self.source(x, y) - self.o)
        return float(b[0]), float(b[1])

    def line(self, grow: float = 0.0) -> list[tuple[float, float]]:
        """The outline, moved out by ``grow`` picture pixels."""
        if self.kind in FREE:
            return [self.out(*q) for q in free_outline(self.kind, self.p["points"], 16)]
        rx, ry = self.p["width"] * self.pl.width / 2, self.p["height"] * self.pl.height / 2
        gx, gy = max(rx + grow, 0) / max(rx, 1e-6) / 2, max(ry + grow, 0) / max(ry, 1e-6) / 2
        if self.kind == "ellipse":
            return [self.out(math.cos(a) * gx, math.sin(a) * gy) for a in np.linspace(0, 2 * math.pi, 72, endpoint=False)]
        r = min(max(self.p["corner"], 0), 1) * min(rx, ry) + max(grow, 0)
        r = min(r, rx + grow, ry + grow)
        if r <= 0.5:
            return [self.out(x * gx * 2, y * gy * 2) for x, y in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
        out = []
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for a in np.linspace(i * math.pi / 2, (i + 1) * math.pi / 2, 10):
                x, y = sx * (rx + grow - r) + r * math.cos(a), sy * (ry + grow - r) + r * math.sin(a)
                out.append(self.out(x / (2 * rx), y / (2 * ry)))
        return out

    def inside(self, x: float, y: float) -> bool:
        bx, by = self.box(x, y)
        if self.kind == "ellipse":
            return bx * bx + by * by <= 0.25
        if self.kind == "gradient":
            return abs(by) <= 0.5
        if self.kind == "rectangle":
            return abs(bx) <= 0.5 and abs(by) <= 0.5
        q, hit = free_outline(self.kind, self.p["points"]), False
        for (ax, ay), (cx, cy) in zip(q, np.roll(q, -1, 0), strict=True):
            if (ay <= by) != (cy <= by) and bx < ax + (by - ay) * (cx - ax) / (cy - ay):
                hit = not hit
        return hit


class ShapeHandles(Overlay):
    z = 5

    def __init__(self, session, services, manager):
        self.session, self.manager = session, manager
        self.target = target_for(session, services)
        self.grip: tuple | None = None
        self.point = -1  # the chosen point of a free shape
        self.target.shape_changed.connect(self._chosen)
        self.target.changed.connect(manager.update)

    def _chosen(self, iid: str) -> None:
        self.point = -1
        if iid and self.manager.mode != "off":
            self.manager.set_mode("points")
        self.manager.update()

    # ---- where things are
    def placement(self) -> Placement | None:
        t, tl, at = self.target, self.session.timeline, self.session.playhead
        if tl is None or not t.editable:
            return None
        c = t.clip
        if c is None:
            return whole(tl)
        if not c.start <= at < c.end:
            return None
        return whole(tl, c, at - c.start) if c.kind == "adjustment" else place(self.session.project, tl, c, at)

    def _values(self, iid: str) -> dict:
        from ...effects import registry

        return registry.resolve(self.target.find(SHAPE, iid), self.target.frame)

    def frames(self) -> list[tuple[str, Frame]]:
        """Every shape on the node, the chosen one last."""
        here = self.target.shape
        pl = self.placement() if here else None
        if pl is None:
            return []
        rest = [e for e in self.target.shapes if e.enabled or e.id == here.id]
        rest.sort(key=lambda e: e.id == here.id)
        return [(e.id, Frame(pl, self._values(e.id))) for e in rest]

    def visible(self) -> bool:
        return self.manager.mode == "points" and self.target.shape is not None and self.placement() is not None

    def _knob(self, f: Frame, view: ViewTransform) -> QPointF:
        top, mid = view.to_widget(*f.out(0, -0.5)), view.to_widget(*f.out(0, 0))
        if f.kind == "gradient":  # on its middle line, off to the side
            side = view.to_widget(*f.out(0.5, 0)) - mid
            n = math.hypot(side.x(), side.y()) or 1.0
            return mid + side * (70 / n)
        d = top - mid
        n = math.hypot(d.x(), d.y()) or 1.0
        return top + d * (26 / n)

    def _soft(self, f: Frame, view: ViewTransform) -> dict[str, QPointF]:
        """Handles for softness, straight below the lower edge: outside it and inside it."""
        if f.kind == "gradient" or f.kind in FREE:
            return {}
        edge = view.to_widget(*f.out(0, 0.5))
        d = edge - view.to_widget(*f.out(0, -0.5))
        n = math.hypot(d.x(), d.y()) or 1.0
        far = view.to_widget(*f.out(0, 0.5, f.p["soft_out"] * f.pl.height))
        near_ = view.to_widget(*f.out(0, 0.5, -f.p["soft_in"] * f.pl.height))
        gap = d * (SOFT_GAP / n)
        return {"soft_out": far + gap, "soft_in": near_ - gap} if n > 4 * SOFT_GAP else {"soft_out": far + gap}

    # ---- drawing
    def paint(self, p, view) -> None:
        frames = self.frames()
        for i, (_iid, f) in enumerate(frames):
            mine = i == len(frames) - 1
            colour = theme.color("accent" if mine else "text_dim")
            if f.kind == "gradient":
                self._paint_gradient(p, view, f, colour, mine)
                continue
            if mine and f.kind not in FREE:
                h = f.pl.height
                for grow in (f.p["soft_out"] * h, -f.p["soft_in"] * h):
                    if abs(grow) * view.scale > 1:
                        p.setBrush(Qt.NoBrush)
                        p.setPen(QPen(theme.color("accent", 150), 1, Qt.DashLine))
                        p.drawPolygon([view.to_widget(*q) for q in f.line(grow)])
            line = [view.to_widget(*q) for q in f.line()]
            if len(line) > 1:
                outline(p, line, colour)
            if mine:
                self._paint_grips(p, view, f)

    def _paint_gradient(self, p, view, f, colour, mine) -> None:
        for y, dashed in ((-0.5, False), (0, True), (0.5, False)):
            a, b = view.to_widget(*f.out(-3, y)), view.to_widget(*f.out(3, y))
            outline(p, [a, b], colour if y < 0.5 else theme.color("text_dim"), closed=False, dashed=dashed)
        if mine:
            dot(p, self._knob(f, view), 4.5, theme.color("accent"), square=False)
            for k in ("n", "s"):
                dot(p, view.to_widget(*f.out(*SIDES[k])), 4)
            dot(p, view.to_widget(*f.out(0, 0)), 4.5, square=False)

    def _paint_grips(self, p, view, f) -> None:
        if f.kind in FREE:
            self._paint_points(p, view, f)
        knob, top = self._knob(f, view), view.to_widget(*f.out(0, -0.5))
        p.setPen(QPen(theme.color("accent"), 1.2))
        p.drawLine(top, knob)
        dot(p, knob, 4.5, theme.color("accent"), square=False)
        if f.kind not in FREE:
            for k, b in SIDES.items():
                dot(p, view.to_widget(*f.out(*b)), 4 if len(k) == 2 else 3)
        for at in self._soft(f, view).values():
            dot(p, at, 3.5, theme.color("info"), square=False)
        c = view.to_widget(*f.out(0, 0))
        for w, col in ((3, QColor(0, 0, 0, 140)), (1.2, theme.color("accent"))):
            p.setPen(QPen(col, w))
            p.drawLine(c - QPointF(5, 0), c + QPointF(5, 0))
            p.drawLine(c - QPointF(0, 5), c + QPointF(0, 5))

    def _paint_points(self, p, view, f) -> None:
        for i, pt in enumerate(f.p["points"]):
            at = view.to_widget(*f.out(pt[0], pt[1]))
            if i == self.point and f.kind == "bezier" and len(pt) >= 6:
                for dx, dy in (pt[2:4], pt[4:6]):
                    h = view.to_widget(*f.out(pt[0] + dx, pt[1] + dy))
                    p.setPen(QPen(theme.color("text"), 1))
                    p.drawLine(at, h)
                    dot(p, h, 3.5, theme.color("info"), square=False)
            dot(p, at, 4.5 if i == self.point else 4, theme.color("accent") if i == self.point else None)

    # ---- finding
    def _hit(self, x, y, view) -> tuple[str, tuple | None]:
        """(shape id, grip) under a point; the chosen shape first."""
        at = view.to_widget(x, y)
        frames = self.frames()
        if not frames:
            return "", None
        iid, f = frames[-1]
        if f.kind in FREE:
            pts = f.p["points"]
            if 0 <= self.point < len(pts) and f.kind == "bezier" and len(pts[self.point]) >= 6:
                pt = pts[self.point]
                for k in (2, 4):
                    if (pt[k] or pt[k + 1]) and near(at, view.to_widget(*f.out(pt[0] + pt[k], pt[1] + pt[k + 1])), 7):
                        return iid, ("bend", self.point, k)
            for i, pt in enumerate(pts):
                if near(at, view.to_widget(*f.out(pt[0], pt[1])), 7):
                    return iid, ("point", i)
        if near(at, self._knob(f, view)):
            return iid, ("turn",)
        for k, q in self._soft(f, view).items():
            if near(at, q, 7):
                return iid, (k,)
        if f.kind == "gradient":
            for k in ("n", "s"):
                a, b = view.to_widget(*f.out(-3, SIDES[k][1])), view.to_widget(*f.out(3, SIDES[k][1]))
                if _distance(at, a, b) < 6:
                    return iid, ("side", k)
        elif f.kind not in FREE:
            for k, b in SIDES.items():
                if near(at, view.to_widget(*f.out(*b))):
                    return iid, ("side", k)
        for jid, g in reversed(frames):
            if g.inside(x, y):
                return jid, ("move",)
        return "", None

    def cursor(self, x, y, view):
        _iid, g = self._hit(x, y, view)
        if g is None:
            return None
        if g[0] == "side":
            f = self.frames()[-1][1]
            a, b = f.out(0, 0), f.out(*SIDES[g[1]])
            return resize_cursor(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
        return {"turn": Qt.PointingHandCursor, "soft_in": Qt.SizeVerCursor, "soft_out": Qt.SizeVerCursor,
                "point": Qt.PointingHandCursor, "bend": Qt.PointingHandCursor}.get(g[0], Qt.SizeAllCursor)

    # ---- dragging
    def press(self, x, y, view, mods) -> bool:
        iid, g = self._hit(x, y, view)
        if g is None:
            return False
        if iid != self.target.shape.id:
            self.target.set_shape(iid)
        self.iid, self.grip, self.at = iid, g, (x, y)
        self.start = next(f for i, f in self.frames() if i == iid)
        self.point = g[1] if g[0] in ("point", "bend") else -1
        self.session.end_merge()
        return True

    def _set(self, label: str, **values) -> None:
        self.target.set(SHAPE, values, label, MERGE, self.iid)

    def move(self, x, y, view, mods) -> None:
        if self.grip is None:
            return
        f, g = self.start, self.grip
        a, b = f.source(*self.at), f.source(x, y)
        w, h = f.pl.width, f.pl.height
        if g[0] == "move":
            d = b - a
            if mods & Qt.ShiftModifier:
                d = d * ((1, 0) if abs(d[0]) >= abs(d[1]) else (0, 1))
            c = [f.p["center"][0] + d[0] / w, f.p["center"][1] + d[1] / h]
            if not mods & (Qt.ControlModifier | Qt.MetaModifier):
                k = view.scale * abs(np.linalg.det(f.pl.out[:2, :2])) ** 0.5
                c = [0.5 if abs(v - 0.5) * n * k < 6 else v for v, n in zip(c, (w, h), strict=True)]
            self._set("Move shape", center=(round(c[0], 5), round(c[1], 5)))
        elif g[0] == "turn":
            r = [math.degrees(math.atan2(*(q - f.o)[::-1])) for q in (a, b)]
            turn = f.p["rotation"] + (r[1] - r[0] + 180) % 360 - 180
            step = 15 if mods & Qt.ShiftModifier else 0
            turn = round(turn / step) * step if step else round(turn / 45) * 45 if abs(turn - round(turn / 45) * 45) < 2 else turn
            self._set("Turn shape", rotation=round(turn, 2))
        elif g[0] == "side":
            self._resize(f, g[1], x, y, mods)
        elif g[0] in ("soft_in", "soft_out"):
            down = np.array(rotate(*(b - a), -f.p["rotation"]))[1]
            v = f.p[g[0]] + (down if g[0] == "soft_out" else -down) / h
            self._set("Soften shape", **{g[0]: round(min(max(v, 0.0), 1.0), 4)})
        elif g[0] == "point":
            self._move_point(f, g[1], x, y)
        else:
            self._bend(f, g[1], g[2], x, y, mods)

    def _resize(self, f: Frame, side: str, x, y, mods) -> None:
        """About the middle. Corners change both sizes, and with Shift by the same share."""
        bx, by = f.box(x, y)
        ax, ay = f.box(*self.at)
        sx, sy = SIDES[side]
        bx, by = bx + sx - ax, by + sy - ay
        kx, ky = (bx / sx if sx else 1.0), (by / sy if sy else 1.0)
        if len(side) == 2 and mods & Qt.ShiftModifier:
            kx = ky = (bx * sx + by * sy) / (sx * sx + sy * sy)
        size = {"width": f.p["width"] * max(kx, 0), "height": f.p["height"] * max(ky, 0)}
        self._set("Resize shape", **{k: round(min(max(v, 0.002), 4.0), 5) for k, v in size.items() if v != f.p[k]})

    def _put_points(self, label: str, pts) -> None:
        self._set(label, points=tuple(tuple(round(float(v), 5) for v in q) for q in pts))

    def _move_point(self, f: Frame, i: int, x, y) -> None:
        pts = [list(q) for q in f.p["points"]]
        pts[i][0], pts[i][1] = f.box(x, y)
        self._put_points("Move point", pts)

    def _bend(self, f: Frame, i: int, k: int, x, y, mods) -> None:
        """Both handles stay in one line. Alt moves one alone."""
        pts = [list(q) for q in f.p["points"]]
        q, bx = pts[i], f.box(x, y)
        q[k], q[k + 1] = bx[0] - q[0], bx[1] - q[1]
        if not mods & Qt.AltModifier:
            o = 6 - k
            # Lengths and angles are judged in picture pixels, since the box may be squeezed.
            v, was = f.m @ (q[k], q[k + 1]), f.m @ (q[o], q[o + 1])
            n = np.linalg.norm(v)
            if n > 1e-6:
                q[o], q[o + 1] = f.inv @ (-v / n * np.linalg.norm(was))
        self._put_points("Bend shape", pts)

    def release(self) -> None:
        if self.grip and self.grip[0] == "point":
            self._fit_box()
        self.grip = None
        self.session.end_merge()

    def _fit_box(self) -> None:
        """Make the box of a free shape hug its points again, without moving the outline."""
        if any(self.target.animated(SHAPE, (pid,), self.iid) for pid in ("center", "width", "height", "points", "rotation")):
            return
        f = next((f for i, f in self.frames() if i == self.iid), None)
        if f is None or len(f.p["points"]) < 3:
            return
        q = free_outline(f.kind, f.p["points"])
        lo, hi = q.min(0), q.max(0)
        size = np.maximum(hi - lo, 1e-3)
        mid = f.m @ ((lo + hi) / 2) + f.o
        c = (lo + hi) / 2
        pts = [[(p[0] - c[0]) / size[0], (p[1] - c[1]) / size[1], *(v / size[j % 2] for j, v in enumerate(p[2:]))] for p in f.p["points"]]
        self.target.set(SHAPE, {
            "center": (round(float(mid[0] / f.pl.width), 5), round(float(mid[1] / f.pl.height), 5)),
            "width": round(float(f.p["width"] * size[0]), 5), "height": round(float(f.p["height"] * size[1]), 5),
            "points": tuple(tuple(round(float(v), 5) for v in p) for p in pts)}, "Move point", MERGE, self.iid)

    # ---- adding and removing points
    def double_click(self, x, y, view) -> bool:
        """On a point: remove it. On the line: add one there."""
        frames = self.frames()
        if not frames or frames[-1][1].kind not in FREE:
            return False
        iid, f = frames[-1]
        self.iid = iid
        at, pts = view.to_widget(x, y), [list(q) for q in f.p["points"]]
        for i, q in enumerate(pts):
            if near(at, view.to_widget(*f.out(q[0], q[1])), 7):
                self._remove(i)
                return True
        steps = 16 if f.kind == "bezier" else 1
        line = [view.to_widget(*f.out(*q)) for q in free_outline(f.kind, pts, steps)]
        best = min(range(len(line)), key=lambda i: _distance(at, line[i], line[(i + 1) % len(line)]), default=None)
        if best is None or _distance(at, line[best], line[(best + 1) % len(line)]) > 8:
            return False
        i, t = best // steps, (best % steps + 0.5) / steps
        self._put_points("Add point", _split(pts, i, t) if f.kind == "bezier" else [*pts[: i + 1], list(f.box(x, y)), *pts[i + 1 :]])
        self.session.end_merge()
        self.point = i + 1
        return True

    def _remove(self, i: int) -> None:
        pts = self._values(self.iid)["points"]
        if len(pts) > 3 and 0 <= i < len(pts):
            self._put_points("Remove point", pts[:i] + pts[i + 1 :])
            self.session.end_merge()
            self.point = -1

    def key(self, key) -> bool:
        if key in (Qt.Key_Delete, Qt.Key_Backspace) and self.point >= 0 and self.target.shape is not None:
            self.iid = self.target.shape.id
            self._remove(self.point)
            return True
        return False


def _distance(p: QPointF, a: QPointF, b: QPointF) -> float:
    d, e = b - a, p - a
    n = d.x() ** 2 + d.y() ** 2
    t = min(max((e.x() * d.x() + e.y() * d.y()) / n, 0), 1) if n else 0
    return math.hypot(e.x() - d.x() * t, e.y() - d.y() * t)


def _split(pts: list[list[float]], i: int, t: float) -> list[list[float]]:
    """A point on curve segment ``i``, leaving the curve as it was."""
    a, b = [*pts[i], 0, 0, 0, 0][:6], [*pts[(i + 1) % len(pts)], 0, 0, 0, 0][:6]
    p0, p3 = np.array(a[:2]), np.array(b[:2])
    p1, p2 = p0 + a[4:6], p3 + b[2:4]
    q0, q1, q2 = p0 + (p1 - p0) * t, p1 + (p2 - p1) * t, p2 + (p3 - p2) * t
    r0, r1 = q0 + (q1 - q0) * t, q1 + (q2 - q1) * t
    m = r0 + (r1 - r0) * t
    out = [list(q) for q in pts]
    out[i] = [*a[:4], *(q0 - p0)]
    out[(i + 1) % len(pts)] = [*b[:2], *(q2 - p3), *b[4:]]
    if i == (i + 1) % len(pts):
        return out
    return [*out[: i + 1], [*m, *(r0 - m), *(r1 - m)], *out[i + 1 :]]
