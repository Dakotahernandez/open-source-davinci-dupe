"""The drawing area of the keyframe panel: rows of keys, or curves with handles."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QWidget

from ...model.params import Keyframe, evaluate
from ...model.timecode import format_tc, parse_tc
from ...model.types import Clip, Timeline, Transition
from ..theme import color
from ..widgets.number import UNIT_TEXT
from ..widgets.paths import find_owner
from ..widgets.rows import display_factor
from . import edits as K

RULER_H, ROW_H, HEAD_H = 24, 24, 22
REACH = 7  # pixels within which a key is hit or snaps
LANE_COLOURS = ("accent", "info", "ok", "rose", "plum", "teal")
PART_COLOURS = {2: ("accent", "info"), 3: ("danger", "ok", "info"), 4: ("danger", "ok", "info", "text_dim")}
Sel = dict[tuple, frozenset[int]]


@dataclass(slots=True)
class Row:
    y: float
    h: float
    lane: K.Lane | None  # None for the heading of a section
    section: str


@dataclass(slots=True)
class Gesture:
    kind: str  # "move" "scale" "handle" "box" "pan" "head"
    press: QPointF
    base: Timeline | None = None
    lanes: dict[tuple, K.Lane] = field(default_factory=dict)
    sel: Sel = field(default_factory=dict)
    data: tuple = ()
    merge: str = ""
    moved: bool = False


def _nice(span: float, count: int) -> float:
    raw = max(span, 1e-9) / max(1, count)
    p = 10 ** math.floor(math.log10(raw))
    return next(m * p for m in (1, 2, 5, 10) if m * p >= raw)


def start_frame(tl: Timeline | None) -> int:
    try:
        return parse_tc(tl.start_timecode, tl.fps, tl.drop_frame) if tl else 0
    except ValueError:
        return 0


class KeyCanvas(QWidget):
    selection_changed = Signal()
    lanes_changed = Signal()
    scrolled = Signal()

    def __init__(self, session, parent: QWidget | None = None):
        super().__init__(parent)
        self.session = session
        self.curves = False
        self.lanes: list[K.Lane] = []
        self.sel: Sel = {}
        self.active: set[tuple] = set()  # lanes shown as curves
        self.x0, self.ppf = 0.0, 4.0  # timeline frame at the left edge of the plot, pixels for each frame
        self.scroll = 0.0
        self.range = (0, 1)  # timeline frames of the clip
        self.copied: K.CopiedKeys | None = None
        self._subject: object = None
        self._watch: tuple = ()
        self._g: Gesture | None = None
        self._serial = 0
        self._hover: tuple | None = None
        self._vrange = (0.0, 1.0)
        self._fitted = True
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(260, 90)
        session.project_changed.connect(lambda _o, _n: self.reload())
        session.selection_changed.connect(self.reload)
        session.timeline_changed.connect(lambda _t: self.reload())
        session.project_opened.connect(self.reload)
        session.playhead_changed.connect(self._head_moved)
        self.reload()

    # ---- what is shown
    def subject(self):
        """The current clip, a selected transition or track, as (owner, its id)."""
        s, tl = self.session, self.session.timeline
        if tl is None:
            return None
        for i in s.selection:
            o = find_owner(tl, i)[1]
            if o is not None and not isinstance(o, (Clip, Timeline)):
                if not any(isinstance(find_owner(tl, k)[1], Clip) for k in s.selection):
                    return o
        return s.current_clip()

    def reload(self) -> None:
        tl, o = self.session.timeline, self.subject()
        clip = o if isinstance(o, Clip) else None
        watch: tuple = (o,)
        if tl is not None and clip is not None:
            watch = tuple(c for t in tl.tracks for c in t.clips if c is clip or (clip.link_id and c.link_id == clip.link_id))
            ids = {c.id for c in watch}
            watch += tuple(t.gain_db for t in tl.tracks if any(c.id in ids for c in t.clips))
            watch += tuple(t for t in tl.tracks if t.effects and any(c.id in ids for c in t.clips))
        if len(watch) == len(self._watch) and all(a is b for a, b in zip(watch, self._watch, strict=True)) and tl is not None:
            return
        self._watch = watch
        old = {x.key: x for x in self.lanes}
        self.lanes = K.lanes_for(tl, clip, () if clip or o is None else (o.id,), o.id if isinstance(o, Transition) else "")
        keys = {x.key: x for x in self.lanes}
        busy = self._g is not None and self._g.kind in ("move", "scale", "handle")
        if not busy:  # drop what is gone; indexes stay right only while the number of keys does
            self.sel = {k: v for k, v in self.sel.items() if k in keys and len(old[k].param.keys if k in old else ()) == len(keys[k].param.keys)}
        self.active &= set(keys)
        if not self.active and self.lanes:
            self.active = {self.lanes[0].key}
        subject = getattr(o, "id", None)
        if clip is not None or isinstance(o, Transition):
            rng = (o.start, max(o.start + 1, o.end - 1))
        else:
            ends = [x.offset + x.param.keys[-1].frame for x in self.lanes]
            rng = (0, max([tl.duration if tl else 1, 1, *map(int, ends)]))
        changed = subject != self._subject or (rng != self.range and self._fitted)
        self.range, self._subject = rng, subject
        if changed:
            self.scroll = 0
            self.fit()
        self.lanes_changed.emit()
        self.selection_changed.emit()
        self.update()

    def rows(self) -> list[Row]:
        out, y, section = [], RULER_H - self.scroll, None
        for lane in self.lanes:
            if lane.section != section:
                section = lane.section
                out.append(Row(y, HEAD_H, None, section))
                y += HEAD_H
            out.append(Row(y, ROW_H, lane, section))
            y += ROW_H
        return out

    def content_height(self) -> float:
        return sum(ROW_H for _ in self.lanes) + HEAD_H * len({x.section for x in self.lanes})

    def max_scroll(self) -> float:
        return max(0.0, self.content_height() + RULER_H - self.height() + 6)

    def set_scroll(self, v: float) -> None:
        self.scroll = min(max(0.0, v), self.max_scroll())
        self.scrolled.emit()
        self.update()

    # ---- geometry
    @property
    def left(self) -> int:
        """Width of the names column."""
        return int(min(230, max(130, self.width() * 0.3)))

    def x_of(self, frame: float) -> float:
        return self.left + (frame - self.x0) * self.ppf

    def frame_at(self, x: float) -> float:
        return self.x0 + (x - self.left) / self.ppf

    def fit(self) -> None:
        """Show the whole clip."""
        a, b = self.range
        w = max(50, self.width() - self.left - 32)
        self.ppf = min(40.0, w / max(1, b - a))
        self.x0 = a - 16 / self.ppf
        self._fitted = True
        self._fit_values()
        self.update()

    def zoom(self, factor: float, x: float) -> None:
        f = self.frame_at(x)
        self.ppf = min(80.0, max(0.002, self.ppf * factor))
        self.x0 = f - (x - self.left) / self.ppf
        self._fitted = False
        self.update()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self._fitted:
            self.fit()
        self.scroll = min(self.scroll, self.max_scroll())
        self.scrolled.emit()

    def _fit_values(self) -> None:
        vals = [v for lane in self.shown() for part in range(lane.parts) for _f, v in K.curve_points(lane.param, part if lane.parts > 1 else None, 12)]
        lo, hi = min(vals, default=0.0), max(vals, default=1.0)
        if hi - lo < 1e-6:
            pad = max(abs(hi) * 0.25, 0.5)
            lo, hi = lo - pad, hi + pad
        self._vrange = lo, hi

    def shown(self) -> list[K.Lane]:
        return [x for x in self.lanes if x.key in self.active]

    def y_of(self, v: float) -> float:
        lo, hi = self._vrange
        top, bottom = RULER_H + 22, self.height() - 22
        return bottom - (v - lo) / (hi - lo) * max(1, bottom - top)

    def value_at(self, y: float) -> float:
        lo, hi = self._vrange
        top, bottom = RULER_H + 22, self.height() - 22
        return lo + (bottom - y) / max(1, bottom - top) * (hi - lo)

    @staticmethod
    def _part(v, part: int) -> float:
        return float(v[part]) if isinstance(v, tuple) else float(v)

    # ---- hits
    def _hit(self, pos: QPointF) -> tuple | None:
        """What is under the pointer: ("scale", side), ("handle", lane, key, side, part), ("key", lane, key, part), ("group", section, frame)."""
        if pos.x() < self.left:
            return None
        if pos.y() < RULER_H:
            bar = self._bar()
            if bar:
                for side, x in (("left", bar[0]), ("right", bar[1])):
                    if abs(pos.x() - x) <= 6 and pos.y() > RULER_H - 12:
                        return "scale", side
            return None
        best: tuple[float, tuple] | None = None

        def offer(p: QPointF, what: tuple) -> None:
            nonlocal best
            d = math.hypot(p.x() - pos.x(), p.y() - pos.y())
            if d <= REACH + 1 and (best is None or d < best[0]):
                best = d, what

        if self.curves:
            for lane, i, side, part, p, _k in self._handles():
                offer(p, ("handle", lane, i, side, part))
            if best:
                return best[1]
            for lane in self.shown():
                for i, k in enumerate(lane.param.keys):
                    for part in range(lane.parts):
                        offer(QPointF(self.x_of(lane.offset + k.frame), self.y_of(self._part(k.value, part))), ("key", lane, i, part))
        else:
            for r in self.rows():
                if not r.y <= pos.y() < r.y + r.h:
                    continue
                y = r.y + r.h / 2
                for lane in [r.lane] if r.lane else [x for x in self.lanes if x.section == r.section]:
                    for i, k in enumerate(lane.param.keys):
                        f = lane.offset + k.frame
                        offer(QPointF(self.x_of(f), y), ("key", lane, i, 0) if r.lane else ("group", r.section, f))
        return best[1] if best else None

    def _handles(self):
        """Bezier handles next to selected keys: (lane, key, side, part, position, position of its key)."""
        for lane in self.shown():
            sel = self.sel.get(lane.key, ())
            keys = lane.param.keys
            for i in range(len(keys) - 1):
                k, n = keys[i], keys[i + 1]
                if k.interp != "bezier" or (i not in sel and i + 1 not in sel):
                    continue
                span = n.frame - k.frame
                for part in range(lane.parts):
                    a, b = self._part(k.value, part), self._part(n.value, part)
                    for side, (hx, hy), at in (("out", k.out_handle, k), ("in", k.in_handle, n)):
                        p = QPointF(self.x_of(lane.offset + k.frame + hx * span), self.y_of(a + (b - a) * hy))
                        yield lane, i, side, part, p, QPointF(self.x_of(lane.offset + at.frame), self.y_of(self._part(at.value, part)))

    def _bar(self) -> tuple[float, float] | None:
        """x of both ends of the selection, when it has more than one frame."""
        fs = [x.offset + x.param.keys[i].frame for x in self.lanes for i in self.sel.get(x.key, ()) if i < len(x.param.keys)]
        return (self.x_of(min(fs)), self.x_of(max(fs))) if fs and max(fs) > min(fs) else None

    # ---- selection
    def count(self) -> int:
        return sum(len(v) for v in self.sel.values())

    def chosen(self) -> list[tuple[K.Lane, frozenset[int]]]:
        return [(x, self.sel[x.key]) for x in self.lanes if self.sel.get(x.key)]

    def select(self, sel: Sel) -> None:
        sel = {k: frozenset(v) for k, v in sel.items() if v}
        if sel != self.sel:
            self.sel = sel
            self.selection_changed.emit()
        self.update()

    def select_all(self) -> None:
        self.select({x.key: frozenset(range(len(x.param.keys))) for x in (self.shown() if self.curves else self.lanes)})

    def _group(self, section: str, frame: float) -> Sel:
        return {x.key: hit for x in self.lanes if x.section == section
                and (hit := frozenset(i for i, k in enumerate(x.param.keys) if abs(x.offset + k.frame - frame) < 0.01))}

    # ---- edits
    def _commit(self, label: str, fn: Callable[[Timeline], Timeline], sel: Sel | None = None, merge: str | None = None) -> None:
        if sel is not None:
            self.sel = {k: v for k, v in sel.items() if v}
        hold, self._g = self._g, self._g or Gesture("move", QPointF())  # keeps the new selection while lanes are read again
        self.session.edit_timeline(label, fn, merge)
        self._g = hold
        self.selection_changed.emit()
        self.update()

    def _change(self, label: str, fn: Callable[[K.Lane, frozenset[int]], tuple], merge: str | None = None) -> None:
        """Run ``fn(lane, keys) -> (param, keys)`` on every lane with selected keys, as one step."""
        out = {x.key: (x, *fn(x, keys)) for x, keys in self.chosen()}

        def go(tl):
            for lane, param, _s in out.values():
                tl = K.set_lane(tl, lane, param)
            return tl

        if out:
            self._commit(label, go, {k: s for k, (_l, _p, s) in out.items()}, merge)

    def delete(self) -> None:
        self._change("Delete keyframes", lambda x, keys: (K.delete_keys(x.param, keys), frozenset()))

    def set_shape(self, shape: str) -> None:
        self._change("Change keyframe shape", lambda x, keys: (K.set_shape(x.param, keys, shape), keys))

    def nudge(self, frames: int = 0, steps: float = 0.0) -> None:
        def go(x, keys):
            lo, hi = x.limits
            step = (x.d.step if x.d else 0.01) * steps
            return K.move_keys(x.param, keys, frames, step, None, lo, hi)

        self._change("Move keyframes", go)

    def set_values(self, v: float) -> None:
        def go(x, keys):
            lo, hi = x.limits
            a = x.param
            for i in keys:
                if not isinstance(a.keys[i].value, tuple):
                    a, _s = K.move_keys(a, {i}, 0, v - a.keys[i].value, None, lo, hi)
            return a, keys

        self._change("Change keyframe value", go)

    def move_to(self, frame: float) -> None:
        """Put the first selected key on timeline ``frame`` and the others along with it."""
        fs = [x.offset + x.param.keys[i].frame for x, keys in self.chosen() for i in keys]
        if fs:
            d = frame - min(fs)
            self._change("Move keyframes", lambda x, keys: K.move_keys(x.param, keys, d))

    def add_key(self, lane: K.Lane | None = None, frame: float | None = None) -> None:
        """A key at the playhead on the lanes in use, or at ``frame`` on one lane."""
        at = self.session.playhead if frame is None else round(frame)
        lanes = [lane] if lane else ([x for x, _k in self.chosen()] or self.shown())
        new = {x.key: (x, *K.insert_key(x.param, at - x.offset)) for x in lanes}

        def go(tl):
            for x, a, _i in new.values():
                tl = K.set_lane(tl, x, a)
            return tl

        if new:
            self._commit("Add keyframe", go, {k: frozenset({i}) for k, (_x, _a, i) in new.items()})

    def copy(self) -> None:
        if self.count():
            self.copied = K.copy_keys(self.session.timeline, self.chosen())

    def paste(self) -> None:
        if self.copied is None:
            return
        o = self.subject()
        ids = [o.id] if o is not None else []
        ids += [x.owner_id for x in self.lanes if x.owner_id not in ids]
        # Copied keys go to the setting they came from. With one other lane picked they go there.
        own = {c.path for c in self.copied.lanes}
        picked = self.shown()
        onto = picked[0] if len(picked) == 1 and picked[0].path not in own and len(own) == 1 else None
        self.session.edit_timeline("Paste keyframes", lambda tl: K.paste_keys(tl, self.copied, list(dict.fromkeys(ids)), self.session.playhead, onto))

    # ---- dragging
    def _start(self, kind: str, pos: QPointF, *data) -> None:
        self._serial += 1
        self._g = Gesture(kind, pos, self.session.timeline, {x.key: x for x in self.lanes}, dict(self.sel), data, f"keys-{id(self)}-{self._serial}")

    def _targets(self, g: Gesture) -> set[float]:
        """Frames to snap to: the playhead, both ends of the clip, markers and the keys that stay put."""
        if not self.session.snapping:
            return set()
        tl = self.session.timeline
        out = {float(self.session.playhead), *map(float, self.range), *(float(m.frame) for m in tl.markers)}
        for key, x in g.lanes.items():
            still = set(range(len(x.param.keys))) - set(g.sel.get(key, ()))
            out |= {x.offset + x.param.keys[i].frame for i in still}
        return out

    def _drag_move(self, e, g: Gesture) -> None:
        d = e.position() - g.press
        if not g.moved and math.hypot(d.x(), d.y()) < 3:
            return
        g.moved = True
        dx, dy = d.x() / self.ppf, 0.0
        if self.curves:
            dy = self.value_at(e.position().y()) - self.value_at(g.press.y())
            if e.modifiers() & Qt.ShiftModifier:
                if abs(d.x()) >= abs(d.y()):
                    dy = 0.0
                else:
                    dx = 0.0
        frames, room = [], (-math.inf, math.inf)
        for key, keys in g.sel.items():
            x = g.lanes[key]
            for i in keys:
                f = x.param.keys[i].frame
                frames.append(x.offset + f)
                last = x.length - 1 if x.length else math.inf
                if 0 <= f <= last:  # keys inside the clip stay inside
                    room = max(room[0], -f), min(room[1], last - f)
        shift = K.snap_shift(frames, dx, self._targets(g), REACH / self.ppf)
        shift = min(max(shift, room[0]), room[1])
        part = g.data[0] if self.curves else None
        out: dict[tuple, tuple] = {}
        for key, keys in g.sel.items():
            x = g.lanes[key]
            lo, hi = x.limits
            out[key] = K.move_keys(x.param, keys, shift, dy, part if x.parts > 1 else None, lo, hi)
        self._apply(g, "Move keyframes", out)

    def _drag_scale(self, e, g: Gesture) -> None:
        side, a, b = g.data
        g.moved = True
        pivot, handle = (b, a) if side == "left" else (a, b)
        to = K.snap(self.frame_at(e.position().x()), self._targets(g), REACH / self.ppf)
        factor = (to - pivot) / (handle - pivot)
        if abs(factor) < 1e-6:
            return
        self._apply(g, "Stretch keyframes", {k: K.scale_keys(g.lanes[k].param, keys, pivot - g.lanes[k].offset, factor) for k, keys in g.sel.items()})

    def _drag_handle(self, e, g: Gesture) -> None:
        lane, i, side, part = g.data
        g.moved = True
        k: Keyframe = lane.param.keys[i]
        n = lane.param.keys[i + 1]
        a, b = self._part(k.value, part), self._part(n.value, part)
        x = (self.frame_at(e.position().x()) - lane.offset - k.frame) / (n.frame - k.frame)
        old = k.out_handle if side == "out" else k.in_handle
        y = (self.value_at(e.position().y()) - a) / (b - a) if abs(b - a) > 1e-9 else old[1]
        if e.modifiers() & Qt.ShiftModifier:
            y = 0.0 if side == "out" else 1.0
        self._apply(g, "Shape the curve", {lane.key: (K.set_handle(lane.param, i, side, (x, y)), g.sel.get(lane.key, frozenset()))}, keep=True)

    def _apply(self, g: Gesture, label: str, out: dict[tuple, tuple], keep: bool = False) -> None:
        def go(_tl):
            tl = g.base
            for key, (param, _s) in out.items():
                tl = K.set_lane(tl, g.lanes[key], param)
            return tl

        self._commit(label, go, None if keep else {k: s for k, (_p, s) in out.items()}, g.merge)

    # ---- mouse
    def mousePressEvent(self, e) -> None:
        self.setFocus(Qt.MouseFocusReason)
        pos, add = e.position(), bool(e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier))
        if e.button() == Qt.MiddleButton:
            self._start("pan", pos, self.x0, self.scroll)
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() not in (Qt.LeftButton, Qt.RightButton):
            return
        hit = self._hit(pos)
        if pos.x() < self.left:
            self._press_name(pos, add)
        elif hit and hit[0] == "scale" and e.button() == Qt.LeftButton:
            fs = [x.offset + x.param.keys[i].frame for x, keys in self.chosen() for i in keys]
            self._start("scale", pos, hit[1], min(fs), max(fs))
        elif pos.y() < RULER_H:
            if e.button() == Qt.LeftButton:
                self._start("head", pos)
                self.session.set_playhead(round(self.frame_at(pos.x())))
        elif hit and hit[0] == "handle" and e.button() == Qt.LeftButton:
            self._start("handle", pos, *hit[1:])
        elif hit and hit[0] in ("key", "group"):
            new = {hit[1].key: frozenset({hit[2]})} if hit[0] == "key" else self._group(hit[1], hit[2])
            inside = all(v <= self.sel.get(k, frozenset()) for k, v in new.items())
            if add:
                both = {k: self.sel.get(k, frozenset()) | new.get(k, frozenset()) for k in {*self.sel, *new}}
                self.select({k: v - new.get(k, frozenset()) for k, v in self.sel.items()} if inside else both)
            elif not inside:
                self.select(new)
            if e.button() == Qt.LeftButton and self.count():
                self._start("move", pos, hit[3] if hit[0] == "key" else 0)
        elif e.button() == Qt.LeftButton:
            if not add:
                self.select({})
            self._start("box", pos, dict(self.sel))

    def _press_name(self, pos: QPointF, add: bool) -> None:
        r = next((r for r in self.rows() if r.y <= pos.y() < r.y + r.h and pos.y() >= RULER_H), None)
        if r is None:
            return
        keys = {r.lane.key} if r.lane else {x.key for x in self.lanes if x.section == r.section}
        if add:
            self.active = (self.active - keys if keys <= self.active else self.active | keys) or self.active
        else:
            self.active = keys
        self._fit_values()
        self.lanes_changed.emit()
        self.update()

    def mouseMoveEvent(self, e) -> None:
        g = self._g
        if g is None:
            hit = self._hit(e.position())
            self.setCursor(Qt.SizeHorCursor if hit and hit[0] == "scale" else Qt.PointingHandCursor if hit else Qt.ArrowCursor)
            if hit != self._hover:
                self._hover = hit
                self.setToolTip(self._describe(hit))
                self.update()
            return
        if g.kind == "move":
            self._drag_move(e, g)
        elif g.kind == "scale":
            self._drag_scale(e, g)
        elif g.kind == "handle":
            self._drag_handle(e, g)
        elif g.kind == "head":
            self.session.set_playhead(round(self.frame_at(e.position().x())))
        elif g.kind == "pan":
            self.x0 = g.data[0] - (e.position().x() - g.press.x()) / self.ppf
            self._fitted = False
            self.set_scroll(g.data[1] - (e.position().y() - g.press.y()))
        elif g.kind == "box":
            g.moved = True
            self._box(QRectF(g.press, e.position()).normalized(), g.data[0])

    def _box(self, r: QRectF, before: Sel) -> None:
        sel = {k: set(v) for k, v in before.items()}
        if self.curves:
            for x in self.shown():
                for i, k in enumerate(x.param.keys):
                    if any(r.contains(QPointF(self.x_of(x.offset + k.frame), self.y_of(self._part(k.value, p)))) for p in range(x.parts)):
                        sel.setdefault(x.key, set()).add(i)
        else:
            for row in self.rows():
                if row.lane and row.y + ROW_H / 2 >= r.top() and row.y + ROW_H / 2 <= r.bottom():
                    for i, k in enumerate(row.lane.param.keys):
                        if r.left() <= self.x_of(row.lane.offset + k.frame) <= r.right():
                            sel.setdefault(row.lane.key, set()).add(i)
        self._g.data = (before, r)
        self.select(sel)

    def mouseReleaseEvent(self, e) -> None:
        g, self._g = self._g, None
        if g is None:
            return
        if g.kind in ("move", "scale", "handle"):
            self.session.end_merge()
            if self.curves and g.moved:
                self._fit_values()
        self.setCursor(Qt.ArrowCursor)
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        pos = e.position()
        if e.button() != Qt.LeftButton or pos.y() < RULER_H:
            return
        row = next((r for r in self.rows() if r.y <= pos.y() < r.y + r.h), None)
        if pos.x() < self.left:
            if row is not None and not self.curves:
                self.select({x.key: frozenset(range(len(x.param.keys))) for x in self.lanes if x is row.lane or (row.lane is None and x.section == row.section)})
        elif self._hit(pos) is None:
            f = self.frame_at(pos.x())
            lane = row.lane if row and not self.curves else None
            if self.curves and self.shown():
                lane = min(self.shown(), key=lambda x: min(abs(self.y_of(self._part(evaluate(x.param, f - x.offset), p)) - pos.y()) for p in range(x.parts)))
            if lane is not None:
                self.add_key(lane, f)

    def cancel(self) -> None:
        """Escape during a drag puts everything back."""
        g, self._g = self._g, None
        if g is not None and g.kind in ("move", "scale", "handle") and g.moved:
            self.sel = g.sel
            self._commit("Move keyframes", lambda _tl: g.base, g.sel, g.merge)
            self.session.end_merge()

    def wheelEvent(self, e) -> None:
        d, mods = e.angleDelta(), e.modifiers()
        px = e.pixelDelta()
        if mods & Qt.ControlModifier:
            self.zoom(1.0015 ** (d.y() or d.x()), max(self.left, e.position().x()))
        elif abs(d.x()) > abs(d.y()) or mods & Qt.ShiftModifier or self.curves or self.max_scroll() == 0:
            step = (px.x() or px.y()) if not px.isNull() else (d.x() or d.y()) * 0.6
            self.x0 -= step / self.ppf
            self._fitted = False
            self.update()
        else:
            self.set_scroll(self.scroll - (px.y() if not px.isNull() else d.y() * 0.4))
        e.accept()

    def contextMenuEvent(self, e) -> None:
        m = QMenu(self)
        if self.count():
            for name, (label, *_x) in K.SHAPES.items():
                m.addAction(label, lambda name=name: self.set_shape(name))
            m.addSeparator()
        m.addAction("Add a key at the playhead", self.add_key).setEnabled(bool(self.lanes))
        m.addAction("Copy", self.copy).setEnabled(self.count() > 0)
        m.addAction("Paste at the playhead", self.paste).setEnabled(self.copied is not None)
        m.addAction("Select all", self.select_all).setEnabled(bool(self.lanes))
        m.addSeparator()
        m.addAction("Delete", self.delete).setEnabled(self.count() > 0)
        m.exec(e.globalPos())
        m.deleteLater()

    # ---- keyboard. These keys are commands elsewhere, so they are taken only when they do something here.
    def _command(self, e) -> Callable[[], None] | None:
        k, mods = e.key(), e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier | Qt.AltModifier)
        big = 10 if mods & Qt.ShiftModifier else 1
        if k == Qt.Key_Escape and self._g is not None:
            return self.cancel
        if mods == Qt.ControlModifier:
            if k == Qt.Key_A and self.lanes:
                return self.select_all
            if k == Qt.Key_C and self.count():
                return self.copy
            if k == Qt.Key_V and self.copied is not None:
                return self.paste
            return None
        if not self.count() or mods & (Qt.ControlModifier | Qt.AltModifier):
            return None
        return {Qt.Key_Delete: self.delete, Qt.Key_Backspace: self.delete, Qt.Key_Left: lambda: self.nudge(-big), Qt.Key_Right: lambda: self.nudge(big),
                Qt.Key_Up: lambda: self.nudge(0, big), Qt.Key_Down: lambda: self.nudge(0, -big), Qt.Key_Escape: lambda: self.select({})}.get(k)

    def event(self, e) -> bool:
        if e.type() == QEvent.ShortcutOverride and self._command(e):
            e.accept()
            return True
        if e.type() == QEvent.NativeGesture and e.gestureType() == Qt.ZoomNativeGesture:
            self.zoom(1 + e.value(), max(self.left, e.position().x()))
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        fn = self._command(e)
        if fn:
            fn()
        else:
            super().keyPressEvent(e)

    # ---- painting
    def colours(self, lane: K.Lane) -> tuple[str, ...]:
        """One colour for each number in the lane's value. Single numbers are told apart by their place."""
        if lane.parts > 1:
            return PART_COLOURS.get(lane.parts, LANE_COLOURS)
        keys = [x.key for x in self.shown() if x.parts == 1]
        return (LANE_COLOURS[keys.index(lane.key) % len(LANE_COLOURS)] if lane.key in keys else "accent",)

    def _head_moved(self, f: int) -> None:
        if not self.session.selection:
            self.reload()  # the clip under the playhead may be another one now
        if self.isVisible():
            self.update()

    def value_text(self, lane: K.Lane, v) -> str:
        if isinstance(v, tuple):
            if lane.d is not None and lane.d.kind == "color":
                from ..widgets.color import to_hex

                return to_hex(v).upper()
            return ", ".join(f"{x:.3g}" for x in v)
        k = display_factor(lane.d) if lane.d else 1.0
        unit = lane.d.unit if lane.d else ""
        s = f"{v * k:.2f}".rstrip("0").rstrip(".")
        return ("0" if s == "-0" else s) + (UNIT_TEXT.get(unit) or (f" {unit}" if unit else ""))

    def timecode(self, frame: float) -> str:
        """Timeline timecode, counted from the timeline's start time like the other rulers."""
        tl = self.session.timeline
        return format_tc(round(frame) + start_frame(tl), tl.fps, tl.drop_frame) if tl else ""

    def _describe(self, hit: tuple | None) -> str:
        if not hit or hit[0] not in ("key", "group"):
            return "Drag to stretch the selected keys" if hit and hit[0] == "scale" else ""
        if hit[0] == "group":
            return self.timecode(hit[2])
        k = hit[1].param.keys[hit[2]] if hit[2] < len(hit[1].param.keys) else None
        return f"{hit[1].label}: {self.value_text(hit[1], k.value)} at {self.timecode(hit[1].offset + k.frame)}" if k else ""

    def paintEvent(self, _e) -> None:
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        w, h, left = self.width(), self.height(), self.left
        q.fillRect(self.rect(), color("panel"))
        q.fillRect(QRectF(left, 0, w - left, h), color("bg"))
        if not self.lanes:
            q.setPen(color("text_dim"))
            q.drawText(QRectF(20, 0, w - 40, h), Qt.AlignCenter | Qt.TextWordWrap, self._empty_text())
            return
        a, b = self.x_of(self.range[0]), self.x_of(self.range[1])
        q.setClipRect(QRectF(left, 0, w - left, h))
        q.fillRect(QRectF(a, RULER_H, b - a, h), color("panel"))
        self._paint_grid(q, w, h)
        q.setClipRect(QRectF(0, RULER_H, w, h - RULER_H))
        self._paint_curves(q) if self.curves else self._paint_keys(q)
        self._paint_names(q)
        q.setClipping(False)
        self._paint_ruler(q, w)
        if self._g and self._g.kind == "box" and len(self._g.data) > 1:
            q.setPen(color("accent"))
            q.setBrush(color("accent", 30))
            q.drawRect(self._g.data[1])
        x = round(self.x_of(self.session.playhead)) + 0.5
        if x >= left:
            q.setPen(QPen(color("playhead"), 1))
            q.drawLine(QPointF(x, 6), QPointF(x, h))
            q.setPen(Qt.NoPen)
            q.setBrush(color("playhead"))
            q.drawPolygon(QPolygonF([QPointF(x - 5, 4), QPointF(x + 5, 4), QPointF(x + 5, 9), QPointF(x, 14), QPointF(x - 5, 9)]))
        q.fillRect(QRectF(left - 1, 0, 1, h), color("line"))

    def _empty_text(self) -> str:
        if self.subject() is None:
            return "Select a clip to see its keyframes."
        return "No keyframes yet. Press the diamond beside a setting in the inspector to add one."

    def _step(self) -> int:
        """Frames between ruler marks: a round number of seconds, or a few frames when zoomed in."""
        fps = max(1, round(self.session.timeline.fps))
        for s in (1, 2, 5, 10, fps // 2, fps, 2 * fps, 5 * fps, 10 * fps, 30 * fps, 60 * fps, 300 * fps, 600 * fps, 3600 * fps):
            if s > 0 and s * self.ppf >= 84:
                return s
        return 36000 * fps

    def _marks(self, w: float):
        step = self._step()
        f = math.floor(self.frame_at(self.left) / step) * step
        while (x := self.x_of(f)) < w:
            yield f, x
            f += step

    def _paint_grid(self, q: QPainter, w: float, h: float) -> None:
        q.setPen(color("line_soft"))
        for _f, x in self._marks(w):
            q.drawLine(QPointF(x, RULER_H), QPointF(x, h))

    def _paint_ruler(self, q: QPainter, w: float) -> None:
        q.fillRect(QRectF(0, 0, w, RULER_H), color("raised"))
        q.setClipRect(QRectF(self.left, 0, w, RULER_H))
        for f, x in self._marks(w):
            q.setPen(color("text_faint"))
            q.drawLine(QPointF(x, RULER_H - 6), QPointF(x, RULER_H))
            if f >= 0:
                q.setPen(color("text_dim"))
                q.drawText(QPointF(x + 4, RULER_H - 9), self.timecode(f))
        bar = self._bar()
        if bar:
            q.setPen(Qt.NoPen)
            q.setBrush(color("accent", 110))
            q.drawRect(QRectF(bar[0], RULER_H - 4, bar[1] - bar[0], 4))
            q.setBrush(color("accent"))
            for x in bar:
                q.drawRoundedRect(QRectF(x - 2.5, RULER_H - 10, 5, 10), 1.5, 1.5)
        q.setClipping(False)
        n = self.count()
        q.setPen(color("text_dim"))
        q.drawText(QRectF(10, 0, self.left - 16, RULER_H), Qt.AlignVCenter, f"{n} key{'s' if n != 1 else ''} selected" if n else self._subject_name())

    def _subject_name(self) -> str:
        o = self.subject()
        name = getattr(o, "name", "") or ("Transition" if isinstance(o, Transition) else "")
        return self.fontMetrics().elidedText(name, Qt.ElideRight, self.left - 18)

    def _paint_names(self, q: QPainter) -> None:
        left, head = self.left, self.session.playhead
        q.fillRect(QRectF(0, RULER_H, left, self.height()), color("panel"))
        fm = q.fontMetrics()
        for r in self.rows():
            if r.y > self.height() or r.y + r.h < RULER_H:
                continue
            if r.lane is None:
                q.fillRect(QRectF(0, r.y, left, r.h), color("raised"))
                f = q.font()
                f.setBold(True)
                q.save()
                q.setFont(f)
                q.setPen(color("text"))
                q.drawText(QRectF(10, r.y, left - 14, r.h), Qt.AlignVCenter, q.fontMetrics().elidedText(r.section, Qt.ElideRight, left - 18))
                q.restore()
                continue
            on = r.lane.key in self.active
            if on:
                c = self.colours(r.lane)[0] if self.curves else "accent"
                q.fillRect(QRectF(0, r.y, left, r.h), color(c, 28))
                q.fillRect(QRectF(0, r.y, 2, r.h), color(c))
            text = self.value_text(r.lane, evaluate(r.lane.param, head - r.lane.offset))
            tw = fm.horizontalAdvance(text)
            q.setPen(color("text_dim"))
            q.drawText(QRectF(18, r.y, left - 28, r.h), Qt.AlignVCenter | Qt.AlignRight, text)
            q.setPen(color("text"))
            q.drawText(QRectF(18, r.y, left - 28, r.h), Qt.AlignVCenter, fm.elidedText(r.lane.label, Qt.ElideRight, int(left - 38 - tw)))

    def _key_shape(self, q: QPainter, p: QPointF, k: Keyframe, on: bool, r: float = 5.0) -> None:
        """A diamond, or a square before a hold, or a circle before an eased move."""
        q.setPen(QPen(color("bg"), 1))
        q.setBrush(color("accent" if on else "text"))
        if k.interp == "hold":
            q.drawRect(QRectF(p.x() - r + 1, p.y() - r + 1, 2 * r - 2, 2 * r - 2))
        elif k.interp == "bezier":
            q.drawEllipse(p, r - 0.5, r - 0.5)
        else:
            q.drawPolygon(QPolygonF([p + QPointF(0, -r - 0.5), p + QPointF(r + 0.5, 0), p + QPointF(0, r + 0.5), p + QPointF(-r - 0.5, 0)]))

    def _paint_keys(self, q: QPainter) -> None:
        left, w, h = self.left, self.width(), self.height()
        for r in self.rows():
            if r.y > h or r.y + r.h < RULER_H:
                continue
            y = r.y + r.h / 2
            if r.lane is None:
                q.fillRect(QRectF(left, r.y, w - left, r.h), color("raised", 110))
                for f in sorted({x.offset + k.frame for x in self.lanes if x.section == r.section for k in x.param.keys}):
                    q.setPen(Qt.NoPen)
                    q.setBrush(color("text_faint"))
                    q.drawEllipse(QPointF(self.x_of(f), y), 3, 3)
                continue
            q.fillRect(QRectF(left, r.y + r.h - 1, w - left, 1), color("line_soft"))
            sel = self.sel.get(r.lane.key, ())
            keys = r.lane.param.keys
            for i in range(len(keys) - 1):
                x0, x1 = self.x_of(r.lane.offset + keys[i].frame), self.x_of(r.lane.offset + keys[i + 1].frame)
                if x1 < left or x0 > w:
                    continue
                same = keys[i].value == keys[i + 1].value
                q.fillRect(QRectF(x0, y - 1.5, x1 - x0, 3), color("line" if same else "text_faint", 255 if same else 150))
            for i, k in enumerate(keys):
                x = self.x_of(r.lane.offset + k.frame)
                if left - 8 < x < w + 8:
                    self._key_shape(q, QPointF(x, y), k, i in sel)

    def _paint_curves(self, q: QPainter) -> None:
        w, left = self.width(), self.left
        lanes = self.shown()
        if not lanes:
            return
        lo, hi = self.value_at(self.height()), self.value_at(RULER_H)
        k = display_factor(lanes[0].d) if lanes[0].d else 1.0
        step = _nice((hi - lo) * k, max(2, (self.height() - RULER_H) // 44)) / k
        v = math.ceil(lo / step) * step
        while v <= hi:
            y = self.y_of(v)
            q.setPen(color("line_soft"))
            q.drawLine(QPointF(left, y), QPointF(w, y))
            q.setPen(color("text_faint"))
            q.drawText(QPointF(left + 6, y - 3), self.value_text(lanes[0], v) if lanes[0].parts == 1 else f"{v:.3g}")
            v += step
        for lane in lanes:
            sel = self.sel.get(lane.key, ())
            names = self.colours(lane)
            for part in range(lane.parts):
                c = color(names[part % len(names)])
                pts = K.curve_points(lane.param, part if lane.parts > 1 else None, 32)
                poly = [QPointF(self.x_of(lane.offset + f), self.y_of(v)) for f, v in pts]
                poly = [QPointF(left, poly[0].y()), *poly, QPointF(max(w, poly[-1].x()), poly[-1].y())] if poly[0].x() > left else [*poly, QPointF(max(w, poly[-1].x()), poly[-1].y())]
                q.setPen(QPen(c, 1.75))
                q.setBrush(Qt.NoBrush)
                q.drawPolyline(QPolygonF(poly))
        for _lane, _i, _side, _part, p, at in self._handles():
            q.setPen(QPen(color("text_dim"), 1))
            q.drawLine(at, p)
            q.setBrush(color("panel"))
            q.setPen(QPen(color("focus"), 1.5))
            q.drawEllipse(p, 3.5, 3.5)
        for lane in lanes:
            sel = self.sel.get(lane.key, ())
            keys = lane.param.keys
            for i, key in enumerate(keys):
                for part in range(lane.parts):
                    self._key_shape(q, QPointF(self.x_of(lane.offset + key.frame), self.y_of(self._part(key.value, part))), key, i in sel)
