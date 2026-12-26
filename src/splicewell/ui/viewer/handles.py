"""The built-in handles on the program picture: move, scale, turn, crop, effect points and mattes."""

from __future__ import annotations

import math
from dataclasses import replace

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF

from ...effects import registry
from ...model.params import set_value
from .. import theme
from .geometry import Placement, Snap, place, rotate, snap_box, with_transform
from .overlays import Overlay, OverlayManager, ViewTransform

REACH = 9.0  # widget pixels around a handle that still count as on it
MODES = {"transform": "Move and scale", "crop": "Crop", "points": "Effect points and shapes", "off": "No handles"}


def dot(p: QPainter, at: QPointF, size: float = 4.0, fill: QColor | None = None, square: bool = True) -> None:
    p.setPen(QPen(QColor(0, 0, 0, 160), 1))
    p.setBrush(fill or theme.color("text"))
    r = QRectF(at.x() - size, at.y() - size, 2 * size, 2 * size)
    p.drawRect(r) if square else p.drawEllipse(r)


def outline(p: QPainter, points: list[QPointF], colour: QColor | None = None, closed: bool = True, dashed: bool = False) -> None:
    """A line that shows on light and dark pictures."""
    p.setBrush(Qt.NoBrush)
    poly = QPolygonF(points)
    draw = p.drawPolygon if closed else p.drawPolyline
    p.setPen(QPen(QColor(0, 0, 0, 120), 3))
    draw(poly)
    p.setPen(QPen(colour or theme.color("accent"), 1.2, Qt.DashLine if dashed else Qt.SolidLine))
    draw(poly)


def near(a: QPointF, b: QPointF, reach: float = REACH) -> bool:
    return abs(a.x() - b.x()) <= reach and abs(a.y() - b.y()) <= reach


class ClipOverlay(Overlay):
    """Shared by the handles that act on the selected clip's picture."""

    mode = ""
    label = "Change clip"

    def __init__(self, session, manager: OverlayManager):
        self.session, self.manager = session, manager
        self.grip = None
        self._now: tuple[tuple, Placement | None] | None = None

    def placement(self) -> Placement | None:
        s = self.session
        key = (s.project, s.timeline_id, s.playhead, s.selection)
        if self._now is None or any(a is not b and a != b for a, b in zip(self._now[0][1:], key[1:], strict=True)) or self._now[0][0] is not key[0]:
            self._now = (key, self._find())
        return self._now[1]

    def _find(self) -> Placement | None:
        tl = self.session.timeline
        if tl is None:
            return None
        for t in reversed(tl.video_tracks()):
            if t.muted or t.locked:
                continue
            for c in t.clips:
                if c.id in self.session.selection and c.start <= self.session.playhead < c.end and c.enabled:
                    return place(self.session.project, tl, c, self.session.playhead)
        return None

    def visible(self) -> bool:
        return (self.manager.mode == self.mode and self.placement() is not None) or self.grip is not None

    def edit(self, fn) -> None:
        self.session.update_clip(self.label, self.start.clip.id, fn, merge=f"handles:{self.mode}")

    def press(self, x, y, view, mods) -> bool:
        grip = self.hit(x, y, view)
        if grip is None:
            return False
        self.grip, self.start, self.at = grip, self.placement(), (x, y)
        self.session.end_merge()
        return True

    def release(self) -> None:
        self.grip = None
        self.session.end_merge()

    def hit(self, x: float, y: float, view: ViewTransform):
        raise NotImplementedError


def resize_cursor(angle: float) -> Qt.CursorShape:
    """The arrow that lies along ``angle`` degrees, 0 is to the right and 90 down."""
    a = angle % 180
    return (Qt.SizeHorCursor, Qt.SizeFDiagCursor, Qt.SizeVerCursor, Qt.SizeBDiagCursor)[int((a + 22.5) // 45) % 4]


class TransformHandles(ClipOverlay):
    mode, label = "transform", "Move clip"
    # name: (u, v) on the source picture
    GRIPS = {"nw": (0, 0), "n": (0.5, 0), "ne": (1, 0), "e": (1, 0.5), "se": (1, 1), "s": (0.5, 1), "sw": (0, 1), "w": (0, 0.5)}

    def __init__(self, session, manager):
        super().__init__(session, manager)
        self.snap = Snap()

    def _turn_point(self, pl: Placement, view: ViewTransform) -> QPointF:
        """The rotate knob: straight out from the top edge, inside the picture area when it can be."""
        top, mid = view.to_widget(*pl.to_canvas(0.5, 0)), view.to_widget(*pl.center)
        d = top - mid
        n = math.hypot(d.x(), d.y()) or 1.0
        out = top + d * (24 / n)
        r = view.rect().adjusted(8, 8, -8, -8)
        return out if r.contains(out) or n < 60 else top - d * (28 / n)

    def _box(self, pl: Placement, view: ViewTransform) -> dict[str, QPointF]:
        """Handle places. For a picture that reaches past the frame they sit where they really are."""
        return {k: view.to_widget(*pl.to_canvas(*uv)) for k, uv in self.GRIPS.items()}

    def paint(self, p, view) -> None:
        pl = self.placement()
        if pl is None:
            return
        for xs, line in ((self.snap.xs, True), (self.snap.ys, False)):
            for v in xs:
                a = view.to_widget(v, 0) if line else view.to_widget(0, v)
                b = view.to_widget(v, view.height) if line else view.to_widget(view.width, v)
                p.setPen(QPen(theme.color("info"), 1, Qt.DashLine))
                p.drawLine(a, b)
        box = self._box(pl, view)
        outline(p, [box[k] for k in ("nw", "ne", "se", "sw")])
        knob = self._turn_point(pl, view)
        p.setPen(QPen(theme.color("accent"), 1.2))
        p.drawLine(box["n"], knob)
        dot(p, knob, 4.5, theme.color("accent"), square=False)
        for k, at in box.items():
            dot(p, at, 4 if len(k) == 2 else 3)
        c = view.to_widget(*pl.pivot)
        for w, col in ((3, QColor(0, 0, 0, 140)), (1.2, theme.color("accent"))):
            p.setPen(QPen(col, w))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(c, 5, 5)
            p.drawLine(c - QPointF(9, 0), c + QPointF(9, 0))
            p.drawLine(c - QPointF(0, 9), c + QPointF(0, 9))

    def hit(self, x, y, view):
        pl = self.placement()
        if pl is None:
            return None
        at = view.to_widget(x, y)
        if near(at, self._turn_point(pl, view)):
            return "turn"
        box = self._box(pl, view)
        for k in ("nw", "ne", "se", "sw", "n", "e", "s", "w"):
            if near(at, box[k]):
                return k
        if near(at, view.to_widget(*pl.pivot), 7):
            return "anchor"
        return "move" if pl.contains(x, y) else None

    def cursor(self, x, y, view):
        k = self.hit(x, y, view)
        if k in self.GRIPS:
            pl = self.placement()
            a, b = pl.center, pl.to_canvas(*self.GRIPS[k])
            return resize_cursor(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
        return {"turn": Qt.PointingHandCursor, "anchor": Qt.CrossCursor, "move": Qt.SizeAllCursor}.get(k)

    def move(self, x, y, view, mods) -> None:
        k = self.grip
        free = bool(mods & (Qt.ControlModifier | Qt.MetaModifier))  # no snapping
        self.label = {"move": "Move clip", "turn": "Turn clip", "anchor": "Move anchor"}.get(k, "Scale clip")
        self.snap = Snap()
        if k == "move":
            self._move(x - self.at[0], y - self.at[1], view, mods, free)
        elif k == "turn":
            self._turn(x, y, mods, free)
        elif k == "anchor":
            self._anchor(x, y, view, free)
        else:
            self._scale(k, x, y, mods, view, free)

    def _set(self, **values) -> None:
        f = self.start.frame
        self.edit(lambda c: with_transform(c, f, **values))

    def _move(self, dx, dy, view, mods, free) -> None:
        if mods & Qt.ShiftModifier:
            dx, dy = (dx, 0.0) if abs(dx) >= abs(dy) else (0.0, dy)
        v = self.start.values
        if not free:
            s = self.snap = snap_box([(a + dx, b + dy) for a, b in self.start.cropped], self.start.canvas, REACH / view.scale)
            locked = bool(mods & Qt.ShiftModifier)
            dx += s.dx if not (locked and dx == 0) else 0
            dy += s.dy if not (locked and dy == 0) else 0
        self._set(x=round(v.x + dx, 2), y=round(v.y + dy, 2))

    def _turn(self, x, y, mods, free) -> None:
        cx, cy = self.start.pivot
        a0 = math.atan2(self.at[1] - cy, self.at[0] - cx)
        a = self.start.values.rotation + math.degrees(math.atan2(y - cy, x - cx) - a0)
        a = (a - self.start.values.rotation + 180) % 360 - 180 + self.start.values.rotation  # the short way round
        if mods & Qt.ShiftModifier:
            a = round(a / 15) * 15
        elif not free and abs(a - round(a / 45) * 45) < 2:
            a = round(a / 45) * 45
        self._set(rotation=round(a, 2))

    def _anchor(self, x, y, view, free) -> None:
        """Moves the point the clip turns about. The picture itself stays put."""
        pl, v = self.start, self.start.values
        cx, cy = pl.center
        if not free:
            for u in (0, 0.5, 1):
                for w in (0, 0.5, 1):
                    q = pl.to_canvas(u, w)
                    if math.hypot(q[0] - x, q[1] - y) * view.scale < REACH:
                        x, y = q
        ax, ay = rotate(x - cx, y - cy, -v.rotation)
        self._set(anchor_x=round(ax, 2), anchor_y=round(ay, 2), x=round(x - pl.canvas[0] / 2 - ax, 2), y=round(y - pl.canvas[1] / 2 - ay, 2))

    def _scale(self, k, x, y, mods, view, free) -> None:
        """Corners keep the shape unless Shift is held. Alt holds the far side still."""
        pl, v = self.start, self.start.values
        u = self.GRIPS[k]
        cx, cy = pl.center
        far = pl.to_canvas(1 - u[0], 1 - u[1])
        ox, oy = far if mods & Qt.AltModifier else (cx, cy)
        g = pl.to_canvas(*u)
        # The pointer keeps its small offset from the middle of the handle.
        x, y = x + g[0] - self.at[0], y + g[1] - self.at[1]
        if not free:
            x, y = self._snap_edges(k, x, y, view)
        a, b = rotate(x - ox, y - oy, -v.rotation), rotate(g[0] - ox, g[1] - oy, -v.rotation)
        kx = a[0] / b[0] if abs(b[0]) > 1e-6 else 1.0
        ky = a[1] / b[1] if abs(b[1]) > 1e-6 else 1.0
        if len(k) == 2 and not mods & Qt.ShiftModifier:
            kx = ky = (a[0] * b[0] + a[1] * b[1]) / (b[0] ** 2 + b[1] ** 2)
        elif k in "ns":
            kx = 1.0
        elif k in "ew":
            ky = 1.0
        kx, ky = max(kx, 0.01), max(ky, 0.01)
        values = {"scale_x": round(v.scale_x * kx, 4), "scale_y": round(v.scale_y * ky, 4)}
        if mods & Qt.AltModifier:
            c = rotate(cx - ox, cy - oy, -v.rotation)
            nx, ny = rotate(c[0] * kx, c[1] * ky, v.rotation)
            values |= {"x": round(v.x + ox + nx - cx, 2), "y": round(v.y + oy + ny - cy, 2)}
        self._set(**values)

    def _snap_edges(self, k, x, y, view) -> tuple[float, float]:
        if self.start.values.rotation % 90:
            return x, y
        reach = REACH / view.scale
        w, h = self.start.canvas
        xs = [t for t in (0, w) if abs(t - x) < reach]
        ys = [t for t in (0, h) if abs(t - y) < reach]
        self.snap = Snap(xs=tuple(xs), ys=tuple(ys))
        return (xs[0] if xs else x), (ys[0] if ys else y)

    def release(self) -> None:
        self.snap = Snap()
        super().release()

class CropHandles(ClipOverlay):
    mode, label = "crop", "Crop clip"
    GRIPS = {"nw": "lt", "n": "t", "ne": "rt", "e": "r", "se": "rb", "s": "b", "sw": "lb", "w": "l"}

    def _places(self, pl: Placement, view: ViewTransform) -> dict[str, QPointF]:
        l, r, t, b = pl.values.crop
        us, vs = {"l": l, "r": 1 - r}, {"t": t, "b": 1 - b}
        return {k: view.to_widget(*pl.to_canvas(us.get(s[0], (l + 1 - r) / 2), vs.get(s[-1], (t + 1 - b) / 2))) for k, s in self.GRIPS.items()}

    def paint(self, p, view) -> None:
        pl = self.placement()
        if pl is None:
            return
        outline(p, [view.to_widget(*c) for c in pl.corners], theme.color("text_dim"), dashed=True)
        q = self._places(pl, view)
        outline(p, [q[k] for k in ("nw", "ne", "se", "sw")])
        # Bars on the edges and brackets at the corners, so crop never looks like scale.
        p.setPen(QPen(theme.color("text"), 3, Qt.SolidLine, Qt.FlatCap))
        order = ("nw", "ne", "se", "sw")
        for i, k in enumerate(order):
            for other in (order[i - 1], order[(i + 1) % 4]):
                d = q[other] - q[k]
                n = math.hypot(d.x(), d.y()) or 1
                p.drawLine(q[k], q[k] + d * min(12 / n, 0.4))
        for k, side in (("n", "ne"), ("s", "se"), ("e", "se"), ("w", "sw")):
            d = q[side] - q[k]
            n = math.hypot(d.x(), d.y()) or 1
            p.drawLine(q[k] - d * min(9 / n, 0.5), q[k] + d * min(9 / n, 0.5))

    def hit(self, x, y, view):
        pl = self.placement()
        if pl is None:
            return None
        at, q = view.to_widget(x, y), self._places(pl, view)
        for k in ("nw", "ne", "se", "sw", "n", "e", "s", "w"):
            if near(at, q[k]):
                return k
        return "slide" if any(pl.values.crop) and pl.contains(x, y) else None

    def cursor(self, x, y, view):
        k = self.hit(x, y, view)
        if k is None or k == "slide":
            return Qt.SizeAllCursor if k else None
        pl = self.placement()
        q = self._places(pl, view)
        c = (q["nw"] + q["se"]) / 2
        return resize_cursor(math.degrees(math.atan2(q[k].y() - c.y(), q[k].x() - c.x())))

    def move(self, x, y, view, mods) -> None:
        pl, f = self.start, self.start.frame
        l, r, t, b = pl.values.crop
        u0, v0 = pl.to_source(*self.at)
        u, v = pl.to_source(x, y)
        du, dv = u - u0, v - v0
        if self.grip == "slide":
            du, dv = min(max(du, -l), r), min(max(dv, -t), b)
            l, r, t, b = l + du, r - du, t + dv, b - dv
        else:
            side, least = self.GRIPS[self.grip], 0.01
            snap = REACH / view.scale / max(pl.width * abs(pl.out[0, 0]) + pl.width * abs(pl.out[1, 0]), 1)
            if mods & (Qt.ControlModifier | Qt.MetaModifier):
                snap = 0

            def hold(val: float, other: float) -> float:
                val = min(max(val, 0.0), 1 - other - least)
                return 0.0 if val < snap else val
            if "l" in side:
                l = hold(l + du, r)
            if "r" in side:
                r = hold(r - du, l)
            if "t" in side:
                t = hold(t + dv, b)
            if "b" in side:
                b = hold(b - dv, t)
        vals = {"crop_left": l, "crop_right": r, "crop_top": t, "crop_bottom": b}
        self.edit(lambda c: with_transform(c, f, **{k: round(val, 5) for k, val in vals.items()}))


def places(definition) -> list:
    """The params of an effect that are places on the picture, given as 0..1 across and down."""
    return [d for d in definition.params if d.kind == "point" and 1.0 <= d.max <= 3.0] if definition else []


class PointHandles(ClipOverlay):
    """Every place an effect or title on the selected clip has: a position, a centre, the pins of a corner pin."""

    mode, label = "points", "Move point"

    def items(self) -> list[tuple[str, object, tuple[float, float]]]:
        """(effect id, param, where it is now)."""
        pl = self.placement()
        if pl is None:
            return []
        c, out = pl.clip, []
        for e in ((c.generator,) if c.generator else ()) + c.effects:
            defs = places(registry.get(e.type)) if e.enabled else []
            if defs:
                now = registry.resolve(e, pl.frame)
                out += [(e.id, d, now[d.id]) for d in defs]
        return out

    def visible(self) -> bool:
        return (self.manager.mode == self.mode and bool(self.items())) or self.grip is not None

    def paint(self, p, view) -> None:
        pl, items = self.placement(), self.items()
        for eid in dict.fromkeys(i[0] for i in items):
            pts = [view.to_widget(*pl.to_canvas(*at)) for e, _d, at in items if e == eid]
            if len(pts) >= 4:  # a corner pin: join its corners, going round
                c = QPointF(sum(q.x() for q in pts) / len(pts), sum(q.y() for q in pts) / len(pts))
                outline(p, sorted(pts, key=lambda q: math.atan2(q.y() - c.y(), q.x() - c.x())))
        f = p.font()
        f.setPixelSize(11)
        p.setFont(f)
        for _e, d, at in items:
            q = view.to_widget(*pl.to_canvas(*at))
            for w, col in ((3, QColor(0, 0, 0, 150)), (1.4, theme.color("accent"))):
                p.setPen(QPen(col, w))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(q, 6, 6)
                p.drawPoint(q)
            w = p.fontMetrics().horizontalAdvance(d.label) + 10
            r = QRectF(q.x() - w / 2, q.y() - 30, w, 18)  # above, where it does not cover what the point places
            if r.top() < 0:
                r.moveTop(q.y() + 12)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 150))
            p.drawRoundedRect(r, 3, 3)
            p.setPen(theme.color("text"))
            p.drawText(r, Qt.AlignCenter, d.label)

    def hit(self, x, y, view):
        pl, at = self.placement(), view.to_widget(x, y)
        return next(((e, d) for e, d, uv in reversed(self.items()) if near(at, view.to_widget(*pl.to_canvas(*uv)))), None)

    def cursor(self, x, y, view):
        return Qt.SizeAllCursor if self.hit(x, y, view) else None

    def move(self, x, y, view, mods) -> None:
        pl, (eid, d) = self.start, self.grip
        u, v = pl.to_source(x, y)
        if not mods & (Qt.ControlModifier | Qt.MetaModifier):
            for t in (0.0, 0.5, 1.0):
                a, b = pl.to_canvas(t, v), pl.to_canvas(u, t)
                u = t if math.hypot(a[0] - x, a[1] - y) * view.scale < REACH else u
                v = t if math.hypot(b[0] - x, b[1] - y) * view.scale < REACH else v
        value = tuple(round(min(max(n, d.min), d.max), 5) for n in (u, v))

        def change(e):
            return replace(e, params={**e.params, d.id: set_value(e.params.get(d.id, d.default), pl.frame, value)}) if e is not None and e.id == eid else e

        self.edit(lambda c: replace(c, generator=change(c.generator), effects=tuple(change(e) for e in c.effects)))


def install(session, services) -> None:
    from .shapes import ShapeHandles

    manager = services.overlays
    for cls in (TransformHandles, CropHandles, PointHandles):
        manager.register(cls(session, manager))
    manager.register(ShapeHandles(session, services, manager))

    def added(old, new) -> None:
        """A new effect that has places on the picture shows them at once."""
        if manager.mode == "off" or old.timelines is new.timelines:
            return
        a, b = old.timeline(session.timeline_id), new.timeline(session.timeline_id)
        if a is None or b is None or a is b:
            return
        before = {c.id: c for t in a.tracks for c in t.clips} if session.selection else {}
        for c in session.selected_clips():
            was = before.get(c.id)
            if was and was is not c and len(c.effects) == len(was.effects) + 1:
                fresh = next(e for e in c.effects if all(e.id != o.id for o in was.effects))
                if places(registry.get(fresh.type)):
                    manager.set_mode("points")

    session.project_changed.connect(added)


__all__ = ["CropHandles", "MODES", "PointHandles", "TransformHandles", "install", "places"]
