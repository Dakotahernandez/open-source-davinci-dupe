"""What is under the pointer."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF

from ...model.params import Animated, evaluate
from ...model.types import Clip, Marker, Timeline, Transition
from .paint import line_param, line_y, name_height
from .view import Row, View, clip_at

EDGE = 9  # how far inside a clip its edge can be grabbed
ROLL = 3  # this close to a cut both sides are grabbed


@dataclass(frozen=True, slots=True)
class Hit:
    kind: str = "none"
    # "clip" "edge_in" "edge_out" "cut" "fade_in" "fade_out" "line" "key"
    # "trans" "trans_in" "trans_out" "empty" "above" "below" "middle"
    row: Row | None = None
    clip: Clip | None = None
    other: Clip | None = None  # the clip on the right of a "cut"
    trans: Transition | None = None
    key: int = -1  # keyframe index
    upper: bool = False  # on the name strip


def fade_values(clip: Clip, track_kind: str) -> tuple[int, int]:
    return (clip.audio.fade_in, clip.audio.fade_out) if track_kind == "audio" else (clip.fade_in, clip.fade_out)


def fade_handle_x(view: View, clip: Clip, track_kind: str) -> tuple[float, float]:
    x0, x1 = view.px(clip.start), view.px(clip.end) - 1
    fi, fo = fade_values(clip, track_kind)
    a = max(x0 + 7, x0 + fi * view.ppf)
    b = min(x1 - 7, x1 - fo * view.ppf)
    return min(a, x1 - 7), max(b, x0 + 7)


def has_handles(view: View, clip: Clip, row: Row) -> bool:
    """Whether there is room for fade handles and the level line."""
    return row.h >= 42 and (clip.end - clip.start) * view.ppf > 44 and clip.kind != "subtitle"


def hit_test(view: View, tl: Timeline | None, pos: QPointF, selection: frozenset[str], tool: str) -> Hit:
    """``pos`` is relative to the track area."""
    if tl is None:
        return Hit()
    row = view.row_at(pos.y())
    if row is None:
        return Hit(view.zone(pos.y()))
    t = row.track
    x, y = pos.x(), pos.y() - view.ry(row)
    nh = name_height(row.h)
    upper = y < 1 + (nh or row.h * 0.3)
    f = view.xf(x)
    if tool in ("select", "trim"):
        for tr in t.transitions:
            a, b = view.px(tr.start), view.px(tr.end)
            if a - 3 <= x <= b + 2 and y >= nh:
                if b - a > 14 and abs(x - a) <= 5:
                    return Hit("trans_in", row, trans=tr)
                if b - a > 14 and abs(x - b) <= 5:
                    return Hit("trans_out", row, trans=tr)
                if a <= x <= b:
                    return Hit("trans", row, trans=tr)
    clip = clip_at(t, f)
    if clip is None:
        # a very short clip, or just past an edge: still easy to grab
        near = clip_at(t, view.xf(x + 3)) or clip_at(t, view.xf(x - 3))
        if near is None or tool not in ("select", "trim"):
            return Hit("empty", row)
        return Hit("edge_in" if near.start > f else "edge_out", row, near, upper=upper)
    if tool not in ("select", "trim"):
        return Hit("clip", row, clip, upper=upper)
    x0, x1 = view.px(clip.start), view.px(clip.end)
    w = x1 - x0
    selected = clip.id in selection
    if tool == "select" and has_handles(view, clip, row):
        a, b = fade_handle_x(view, clip, t.kind)
        if abs(y - (nh + 6)) <= 6:
            if abs(x - a) <= 5:
                return Hit("fade_in", row, clip)
            if abs(x - b) <= 5:
                return Hit("fade_out", row, clip)
        if t.kind == "audio" or selected:
            param = line_param(clip, t.kind)
            if isinstance(param, Animated):
                for i, k in enumerate(param.keys):
                    if abs(x0 + k.frame * view.ppf - x) <= 6 and abs(line_y(k.value, t.kind, row.h) - y) <= 6:
                        return Hit("key", row, clip, key=i)
            if x0 + EDGE < x < x1 - EDGE and abs(line_y(evaluate(param, f - clip.start), t.kind, row.h) - y) <= 4 and y >= nh:
                return Hit("line", row, clip)
    edge = min(EDGE, w / 4)
    if x - x0 < edge:
        prev = clip_at(t, clip.start - 1)
        if prev is not None and x - x0 < min(ROLL, w / 5):
            return Hit("cut", row, prev, clip, upper=upper)
        return Hit("edge_in", row, clip, upper=upper)
    if x1 - x < edge:
        nxt = clip_at(t, clip.end)
        if nxt is not None and x1 - x < min(ROLL, w / 5):
            return Hit("cut", row, clip, nxt, upper=upper)
        return Hit("edge_out", row, clip, upper=upper)
    return Hit("clip", row, clip, upper=upper)


# ---------------------------------------------------------------- ruler


def ruler_hit(view: View, tl: Timeline | None, x: float, y: float) -> tuple[str, Marker | None]:
    """("marker", m), ("marker_end", m), ("in", None), ("out", None) or ("ruler", None)."""
    if tl is None:
        return "ruler", None
    if y >= 16:
        for m in reversed(tl.markers):
            a = view.px(m.frame)
            if m.duration > 1 and abs(view.px(m.frame + m.duration) - x) <= 4:
                return "marker_end", m
            if abs(a - x) <= 6:
                return "marker", m
        for m in reversed(tl.markers):
            if m.duration > 1 and view.px(m.frame) <= x <= view.px(m.frame + m.duration):
                return "marker", m
    if y < 16:
        for kind, f in (("in", tl.in_point), ("out", tl.out_point)):
            if f is not None and abs(view.px(f) - x) <= 5:
                return kind, None
    return "ruler", None
