"""Where things are: zoom, scroll and the rows of the timeline, with the maths both ways.

Horizontal: ``x = frame * ppf - scroll``. Vertical: the line between picture and sound is
``y = 0`` before scrolling, picture tracks stack up from it and sound tracks down.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal

from ...model.types import Clip, Timeline, Track

MIN_HEIGHT, MAX_HEIGHT = 24, 260
DIVIDER = 6  # gap between picture and sound
MARGIN = 46  # empty space kept above and below, where a drop adds a track
MAX_PPF = 48.0


@dataclass(frozen=True, slots=True)
class Row:
    track: Track
    y: float  # top, before scrolling
    h: int
    index: int  # index in Timeline.tracks

    @property
    def bottom(self) -> float:
        return self.y + self.h


def clamp_height(h: float) -> int:
    return int(min(max(h, MIN_HEIGHT), MAX_HEIGHT))


def build_rows(tl: Timeline | None) -> list[Row]:
    """Rows from top to bottom."""
    if tl is None:
        return []
    up, down = [], []
    for i, t in enumerate(tl.tracks):
        (down if t.kind == "audio" else up).append((i, t))
    up.sort(key=lambda it: it[1].kind == "subtitle")  # stable, so subtitles end on top
    rows, y = [], 0.0
    for i, t in up:
        h = clamp_height(t.height)
        y -= h
        rows.append(Row(t, y, h, i))
    rows.reverse()
    y = float(DIVIDER)
    for i, t in down:
        h = clamp_height(t.height)
        rows.append(Row(t, y, h, i))
        y += h
    return rows


def clips_between(track: Track, f0: float, f1: float) -> tuple[Clip, ...]:
    """Clips of a track touching frames ``[f0, f1)``. Clips are sorted and never overlap."""
    clips = track.clips
    lo = bisect_right(clips, f0, key=lambda c: c.start + c.duration)
    hi = bisect_left(clips, f1, key=lambda c: c.start)
    return clips[lo:hi]


def clip_at(track: Track, frame: float) -> Clip | None:
    i = bisect_right(track.clips, frame, key=lambda c: c.start) - 1
    if i >= 0 and frame < track.clips[i].end:
        return track.clips[i]
    return None


class View(QObject):
    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.ppf = 4.0  # pixels for each frame
        self.x = 0.0  # scroll, pixels
        self.y = 0.0
        self.width = 800
        self.height = 300
        self.rows: list[Row] = []
        self.duration = 0
        self.placed = False  # True once the person scrolled up or down

    # ---- horizontal
    def fx(self, frame: float) -> float:
        return frame * self.ppf - self.x

    def px(self, frame: float) -> int:
        """Whole pixel of a frame boundary, the same one the cached tiles use."""
        return round(frame * self.ppf) - int(self.x)

    def xf(self, x: float) -> float:
        """Exact frame position under ``x``."""
        return (x + self.x) / self.ppf

    def frame_at(self, x: float) -> int:
        return max(0, math.floor(self.xf(x) + 1e-9))

    def nearest(self, x: float) -> int:
        """Nearest frame boundary."""
        return max(0, round(self.xf(x)))

    def min_ppf(self) -> float:
        return min(1.0, max(1e-4, self.width * 0.5 / max(self.duration, self.width)))

    def max_x(self) -> float:
        return max(0.0, self.duration * self.ppf - self.width * 0.4)

    def set_x(self, x: float) -> None:
        x = float(round(min(max(0.0, x), self.max_x())))
        if x != self.x:
            self.x = x
            self.changed.emit()

    def zoom_at(self, ppf: float, anchor_x: float) -> None:
        """Zoom and keep the frame under ``anchor_x`` where it is."""
        f = self.xf(anchor_x)
        self.ppf = min(max(ppf, self.min_ppf()), MAX_PPF)
        self.x = float(round(min(max(0.0, f * self.ppf - anchor_x), self.max_x())))
        self.changed.emit()

    def show_range(self, f0: float, f1: float) -> None:
        pad = 24
        span = max(f1 - f0, 1)
        self.ppf = min(max((self.width - 2 * pad) / span, 1e-4), MAX_PPF)
        self.x = float(round(max(0.0, f0 * self.ppf - pad)))
        self.changed.emit()

    def reveal(self, frame: float, margin: float = 40) -> None:
        x = self.fx(frame)
        if x < 0 or x > self.width - 8:
            self.set_x(frame * self.ppf - (margin if x < 0 else self.width * 0.25))

    # slider position 0..1, logarithmic
    def zoom_pos(self) -> float:
        lo, hi = math.log(self.min_ppf()), math.log(MAX_PPF)
        return (math.log(min(max(self.ppf, self.min_ppf()), MAX_PPF)) - lo) / max(hi - lo, 1e-9)

    def ppf_at(self, pos: float) -> float:
        lo, hi = math.log(self.min_ppf()), math.log(MAX_PPF)
        return math.exp(lo + (hi - lo) * pos)

    # ---- vertical
    def set_timeline(self, tl: Timeline | None) -> None:
        self.rows = build_rows(tl)
        self.duration = tl.duration if tl else 0
        self.set_y(self.y)

    def top(self) -> float:
        return self.rows[0].y if self.rows else 0.0

    def bottom(self) -> float:
        return max(self.rows[-1].bottom, DIVIDER) if self.rows else 0.0

    def y_range(self) -> tuple[float, float]:
        top, bottom = self.top() - MARGIN, self.bottom() + MARGIN
        if bottom - top <= self.height:
            mid = top - (self.height - (bottom - top)) / 2
            return mid, mid
        return top, bottom - self.height

    def set_y(self, y: float) -> None:
        lo, hi = self.y_range()
        self.y = float(round(min(max(y, lo), hi)))

    def resize(self, w: int, h: int) -> None:
        # keep the line between picture and sound at the same share of the height
        share = -self.y / self.height if self.height > 1 else 0.5
        self.width, self.height = max(1, w), max(1, h)
        self.set_y(-share * self.height)
        if not self.placed:
            self.frame_rows()
        self.changed.emit()

    def frame_rows(self) -> None:
        """Show every track when they fit, before the empty space above and below them."""
        room = self.height - (self.bottom() - self.top())
        if self.rows and room >= 0:
            self.set_y(self.top() - room / 2)

    def scroll_y(self, y: float) -> None:
        self.placed = True
        self.set_y(y)
        self.changed.emit()

    def reveal_rows(self, rows: list[Row]) -> None:
        """Scroll up or down when not one of ``rows`` is in sight as a whole."""
        if not rows or any(r.y >= self.y and r.bottom <= self.y + self.height for r in rows):
            return
        r = rows[0]
        self.set_y(r.y - 4 if r.y < self.y else r.bottom - self.height + 4)
        self.changed.emit()

    def ry(self, row: Row) -> float:
        return row.y - self.y

    def row_at(self, y: float) -> Row | None:
        cy = y + self.y
        return next((r for r in self.rows if r.y <= cy < r.bottom), None)

    def row_of(self, track_id: str) -> Row | None:
        return next((r for r in self.rows if r.track.id == track_id), None)

    def zone(self, y: float) -> str:
        """Where ``y`` is when no row is there: "above", "below" or "middle"."""
        cy = y + self.y
        if cy < self.top():
            return "above"
        return "below" if cy >= self.bottom() else "middle"
