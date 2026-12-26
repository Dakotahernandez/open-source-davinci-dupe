"""One class for each thing a drag can do.

A gesture never touches the project while the mouse moves. It builds a preview from the
timeline as it was at the press, the canvas draws that, and the release records it as one
undo step. Level and fade drags are the exception: they are written live, under one merge key,
so that the picture and the sound follow the hand.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPen, QPolygonF

from ...model import ops
from ...model.params import Animated, evaluate, remove_key, set_key
from ...model.timecode import format_tc
from ...model.types import Clip, Timeline, new_id
from ..theme import color
from .hits import Hit, fade_values
from .paint import line_param, line_value, line_y

SNAP_PX = 9
Mod = Qt.KeyboardModifier


def short_tc(frames: int, tl: Timeline) -> str:
    """A length as timecode without leading empty groups: "2:05" is 2 seconds and 5 frames."""
    t = format_tc(abs(frames), tl.fps)
    parts = t.replace(";", ":").split(":")
    while len(parts) > 2 and int(parts[0]) == 0:
        parts.pop(0)
    parts[0] = str(int(parts[0]))
    return ":".join(parts)


def signed(frames: int, tl: Timeline) -> str:
    sign = "+" if frames > 0 else ("\u2212" if frames < 0 else "")
    return f"{sign}{short_tc(frames, tl)}" if abs(frames) >= round(tl.fps) else f"{sign}{abs(frames)} frame{'' if abs(frames) == 1 else 's'}"


class Gesture:
    label = ""
    threshold = 4  # pixels before a press becomes a drag
    autoscroll = True
    zone = 26  # pixels from the side where a drag starts to scroll

    def __init__(self, canvas, pos: QPointF, mods, hit: Hit | None = None):
        self.canvas, self.ctrl, self.view = canvas, canvas.ctrl, canvas.view
        self.session = self.ctrl.session
        self.base: Timeline = self.session.timeline
        self.press, self.pos, self.mods, self.hit = pos, pos, mods, hit
        self.f0 = self.view.xf(pos.x())  # exact frame at the press
        self.y0 = pos.y() + self.view.y
        self.started = self.threshold == 0
        self.preview: Timeline | None = None
        self.snap: int | None = None
        self.tip: list[str] = []
        self.pictures: list[tuple[Clip, int]] = []  # (clip, frame in it) shown with the tip: the frames at the cut
        self._points: list[int] = []

    # ---- called by the canvas
    def moved(self, pos: QPointF, mods) -> None:
        self.pos, self.mods = pos, mods
        if not self.started:
            if (pos - self.press).manhattanLength() < self.threshold:
                return
            self.started = True
            self.begin()
        self.drag()

    def begin(self) -> None:
        pass

    def drag(self) -> None:
        pass

    def finish(self) -> None:
        """Mouse released after a drag."""
        self.commit()

    def click(self) -> None:
        """Mouse released without a drag."""

    def cancel(self) -> None:
        pass

    def paint(self, p: QPainter) -> None:
        """Extra drawing over the tracks."""

    # ---- helpers
    def edge_frames(self, *edges: tuple[str, str]) -> None:
        """Show the frames that meet at a cut. ``edges`` are (clip id, "in" or "out")."""
        tl = self.preview or self.base
        self.pictures = []
        for cid, edge in edges:
            found = tl.find_clip(cid)
            if found and found[0].kind == "audio":  # look at the picture this sound belongs to
                found = next(((t, c) for t in tl.tracks if t.kind == "video" for c in t.clips
                              if c.link_id and c.link_id == found[1].link_id), None)
            if found and found[0].kind == "video" and found[1].kind == "media":
                self.pictures.append((found[1], 0 if edge == "in" else found[1].duration - 1))

    @property
    def df(self) -> float:
        """Exact frames moved since the press, also when the view scrolled meanwhile."""
        return self.view.xf(self.pos.x()) - self.f0

    def tc(self, frame: int) -> str:
        """A place on the timeline, as the ruler shows it."""
        return format_tc(frame + self.canvas.start_offset(self.base), self.base.fps, self.base.drop_frame)

    def commit(self) -> bool:
        new = self.preview
        if new is None or new is self.base:
            return False
        return self.ctrl.edit(self.label, lambda tl: new if tl is self.base else tl)

    def use_points(self, exclude=(), playhead: bool = True) -> None:
        pts = set(ops.snap_points(self.base, set(exclude)))
        pts.add(0)
        if playhead:
            pts.add(self.session.playhead)
        self._points = sorted(pts)

    @property
    def snaps(self) -> bool:
        """Snapping as it is set, or the opposite while Shift is held."""
        return self.session.snapping != bool(self.mods & Mod.ShiftModifier)

    def nearest_point(self, frame: float) -> tuple[int | None, float]:
        if not self.snaps or not self._points:
            return None, 0
        i = bisect_left(self._points, frame)
        best = min(self._points[max(0, i - 1) : i + 1], key=lambda q: abs(q - frame))
        return (best, best - frame) if abs(best - frame) * self.view.ppf <= SNAP_PX else (None, 0)

    def snap_delta(self, df: float, edges) -> int:
        """Whole frames to move, pulled so that one of ``edges`` lands on a snap point."""
        self.snap = None
        best = None
        for e in edges:
            pt, off = self.nearest_point(e + df)
            if pt is not None and (best is None or abs(off) < abs(best[1])):
                best = (pt, off, e)
        if best is None:
            return round(df)
        self.snap = best[0]
        return best[0] - best[2]


class Scrub(Gesture):
    threshold = 0
    zone = 2

    def __init__(self, canvas, pos, mods):
        super().__init__(canvas, pos, mods)
        self.session.play_requested.emit(0.0)
        self.use_points(playhead=False)
        self.drag()

    @property
    def snaps(self) -> bool:
        """The playhead moves freely, and catches on edges only with Shift."""
        return bool(self.mods & Mod.ShiftModifier)

    def drag(self) -> None:
        f = self.view.frame_at(max(self.pos.x(), 0))
        self.snap = None
        if self.snaps:
            pt, _ = self.nearest_point(self.view.xf(self.pos.x()))
            if pt is not None:
                f = self.snap = pt
        self.session.set_playhead(f)

    def commit(self) -> bool:
        return False


class Pan(Gesture):
    threshold = 0
    autoscroll = False

    def __init__(self, canvas, pos, mods):
        super().__init__(canvas, pos, mods)
        self.x, self.vy = self.view.x, self.view.y

    def drag(self) -> None:
        self.view.scroll_y(self.vy - (self.pos.y() - self.press.y()))
        self.view.set_x(self.x - (self.pos.x() - self.press.x()))

    def commit(self) -> bool:
        return False


class ZoomBox(Gesture):
    autoscroll = False

    def click(self) -> None:
        out = bool(self.mods & Mod.AltModifier)
        self.view.zoom_at(self.view.ppf * (0.5 if out else 2.0), self.press.x())

    def finish(self) -> None:
        a, b = sorted((self.view.xf(self.press.x()), self.view.xf(self.pos.x())))
        self.view.show_range(max(a, 0), b)

    def paint(self, p: QPainter) -> None:
        a, b = sorted((self.press.x(), self.pos.x()))
        p.setPen(QPen(color("focus"), 1))
        p.setBrush(color("focus", 40))
        p.drawRect(QRectF(a + 0.5, 0.5, b - a, self.view.height - 2))


class RubberBand(Gesture):
    def begin(self) -> None:
        self.keep = self.session.selection if self.mods & (Mod.ControlModifier | Mod.ShiftModifier) else frozenset()

    def drag(self) -> None:
        f0, f1 = sorted((self.f0, self.view.xf(self.pos.x())))
        y0, y1 = sorted((self.y0, self.pos.y() + self.view.y))
        ids = set()
        for r in self.view.rows:
            if r.bottom > y0 and r.y < y1 and not r.track.locked:
                ids |= {c.id for c in r.track.clips if c.end > f0 and c.start < f1}
        self.session.set_selection(self.keep | self.ctrl.with_links(ids))

    def click(self) -> None:
        if not self.mods & (Mod.ControlModifier | Mod.ShiftModifier):
            self.session.set_selection(())
            row = self.hit.row if self.hit else None
            f = int(max(self.f0, 0))
            self.ctrl.set_gap(self.ctrl.gap_at(row.track, f) if row and not row.track.locked else None)

    def commit(self) -> bool:
        return False

    def paint(self, p: QPainter) -> None:
        x0, x1 = sorted((self.view.fx(self.f0), self.pos.x()))
        y0, y1 = sorted((self.y0 - self.view.y, self.pos.y()))
        p.setPen(QPen(color("focus"), 1))
        p.setBrush(color("focus", 30))
        p.drawRect(QRectF(round(x0) + 0.5, round(y0) + 0.5, x1 - x0, y1 - y0))


class MoveClips(Gesture):
    """Drag clips along and across tracks. Alt copies them, Ctrl makes room by inserting."""

    label = "Move clip"

    def __init__(self, canvas, pos, mods, hit):
        super().__init__(canvas, pos, mods, hit)
        self.pick = not (mods & (Mod.ControlModifier | Mod.ShiftModifier))
        self.toggle = hit.clip.id in self.session.selection
        if self.pick and not self.toggle:
            alone = bool(mods & Mod.AltModifier)
            self.session.set_selection({hit.clip.id} if alone else self.ctrl.with_links({hit.clip.id}))
            canvas.anchor = hit.clip.id

    def click(self) -> None:
        cid, sel = self.hit.clip.id, self.session.selection
        if self.mods & Mod.ShiftModifier:
            self.session.set_selection(sel | self.ctrl.with_links(self._between(cid)))
        elif self.mods & Mod.ControlModifier:
            group = self.ctrl.with_links({cid})
            self.session.set_selection(sel - group if cid in sel else sel | group)
        elif self.toggle:
            self.session.set_selection({cid} if self.mods & Mod.AltModifier else self.ctrl.with_links({cid}))
        if not self.mods & Mod.ShiftModifier:
            self.canvas.anchor = cid

    def _between(self, cid: str) -> set[str]:
        """Everything on the track from the last clicked clip to this one."""
        clips = self.hit.row.track.clips
        idx = {c.id: i for i, c in enumerate(clips)}
        a = idx.get(self.canvas.anchor)
        if a is None or self.canvas.anchor not in self.session.selection:
            return {cid}
        a, b = sorted((a, idx[cid]))
        return {c.id for c in clips[a : b + 1]}

    def begin(self) -> None:
        cid = self.hit.clip.id
        if cid not in self.session.selection:
            self.session.set_selection(self.ctrl.with_links({cid}))
        self.ids = {c.id for c in self.session.selected_clips()}
        locked = {c.id for t in self.base.tracks if t.locked for c in t.clips}
        self.ids -= locked
        clips = [c for t in self.base.tracks for c in t.clips if c.id in self.ids]
        self.first = min((c.start for c in clips), default=0)
        ends = {self.first, max((c.end for c in clips), default=0), self.hit.clip.start, self.hit.clip.end}
        self.edges = sorted({e for c in clips for e in (c.start, c.end)} if len(clips) <= 40 else ends)
        self.use_points(self.ids)
        self.kinds = [t for t in self.base.tracks if t.kind == self.hit.row.track.kind]
        self.home = next(i for i, t in enumerate(self.kinds) if t.id == self.hit.row.track.id)
        self.last = None

    def _dtrack(self) -> int:
        """Tracks to move by, away from the line between picture and sound. One past the last adds a track."""
        kind = self.hit.row.track.kind
        row = self.view.row_at(self.pos.y())
        if row is not None and row.track.kind == kind:
            for i, t in enumerate(self.preview_kinds()):
                if t.id == row.track.id:
                    return min(i, len(self.kinds)) - self.home
        zone = self.view.zone(self.pos.y())
        if (zone == "above" and kind == "video") or (zone == "below" and kind == "audio"):
            return len(self.kinds) - self.home
        if kind == "video" and (row is None or row.track.kind == "subtitle") and zone != "middle":
            return len(self.kinds) - 1 - self.home if zone != "below" else -self.home
        if kind == "audio" and zone == "above":
            return -self.home
        return -self.home if row is not None and row.track.kind != kind else 0

    def preview_kinds(self):
        tl = self.preview or self.base
        return [t for t in tl.tracks if t.kind == self.hit.row.track.kind]

    def drag(self) -> None:
        if not self.ids:
            self.tip = ["This track is locked"]
            return
        d = max(self.snap_delta(self.df, self.edges), -self.first)
        if self.snap is not None and not any(e + d == self.snap for e in self.edges):
            self.snap = None
        dt = self._dtrack()
        copy = bool(self.mods & Mod.AltModifier)
        insert = bool(self.mods & Mod.ControlModifier)
        state = (d, dt, copy, insert)
        if state != self.last:
            self.last = state
            if copy:
                self.preview = ops.duplicate(self.base, self.ids, self.first + d, dt)
            elif d or dt:
                ids, linked = self.ids, self.session.linked_selection
                if dt and linked:
                    # Only the kind that was grabbed changes tracks. What is linked to it follows in time.
                    kind = self.hit.row.track.kind
                    same = {c.id for t in self.base.tracks if t.kind == kind for c in t.clips if c.id in ids}
                    if self.ctrl.with_links(same) >= ids:
                        ids = same
                self.preview = ops.move_clips(self.base, ids, d, dt, linked=linked, mode="insert" if insert else "overwrite")
            else:
                self.preview = self.base
        self.label = "Duplicate clip" if copy else ("Move and insert clip" if insert else "Move clip")
        found = self.preview.find_clip(self.hit.clip.id)
        moved = (found[1].start - self.hit.clip.start) if found and not copy else d
        self.tip = [signed(moved, self.base), self.tc(self.hit.clip.start + moved)]
        if copy:
            self.tip.append("Copy")
        elif insert:
            self.tip.append("Insert, later clips move along")

    def finish(self) -> None:
        old = {c.id for t in self.base.tracks for c in t.clips}
        if self.commit() and self.label == "Duplicate clip":
            new = {c.id for t in self.session.timeline.tracks for c in t.clips} - old
            # pieces cut off other clips are new as well, so go by where the copies lie
            lo, hi = self.first + self.last[0], max(self.edges) + self.last[0]
            self.session.set_selection(c.id for t in self.session.timeline.tracks for c in t.clips
                                       if c.id in new and c.start >= lo and c.end <= hi)


class Trim(Gesture):
    """Drag a clip's edge. With ``ripple`` the clips after it follow."""

    threshold = 2

    def __init__(self, canvas, pos, mods, hit, edge: str, ripple: bool):
        super().__init__(canvas, pos, mods, hit)
        self.clip, self.edge, self.ripple = hit.clip, edge, ripple
        self.label = "Ripple trim" if ripple else "Trim clip"
        if self.clip.id not in self.session.selection:
            self.session.set_selection(self.ctrl.with_links({self.clip.id}))
        group = self.ctrl.with_links({self.clip.id})
        self.group = group
        self.use_points(group)
        p = self.session.project
        heads, tails, shortest = [], [], self.clip.duration
        for t in self.base.tracks:
            for c in t.clips:
                if c.id in group:
                    h, tail = ops.max_handles(p, self.base, c)
                    heads.append(h)
                    tails.append(tail)
                    shortest = min(shortest, c.duration)
        side = [x for x in (heads if edge == "in" else tails) if x is not None]
        self.room = min(side) if side else None  # frames the edge may still go outwards
        self.short = shortest - 1

    def drag(self) -> None:
        c = self.clip
        at = c.start if self.edge == "in" else c.end
        d = self.snap_delta(self.df, [at])
        out = -d if self.edge == "in" else d
        limit = ""
        if self.room is not None and out > self.room:
            out, limit = self.room, "No more footage"
        if out < -self.short:
            out = -self.short
        d = -out if self.edge == "in" else out
        if self.edge == "in" and not self.ripple and at + d < 0:
            d = -at
        if self.snap is not None and at + d != self.snap:
            self.snap = None
        self.preview = ops.trim(self.base, c.id, self.edge, d, ripple=self.ripple, linked=self.session.linked_selection, source_len=self.session.project) if d else self.base
        found = self.preview.find_clip(c.id)
        new = found[1] if found else c
        self.tip = [signed((new.duration - c.duration) * (-1 if self.edge == "in" else 1), self.base),
                    f"Length {short_tc(new.duration, self.base)}"]
        if limit:
            self.tip.append(limit)
        self.edge_frames((c.id, self.edge))


class Roll(Gesture):
    """Drag a cut: one side gets longer as the other gets shorter."""

    label = "Roll cut"
    threshold = 2

    def __init__(self, canvas, pos, mods, hit):
        super().__init__(canvas, pos, mods, hit)
        self.a, self.b = hit.clip, hit.other
        group = self.ctrl.with_links({self.a.id, self.b.id})
        self.use_points(group)
        self.session.set_selection(group)
        p = self.session.project
        ends = {self.a.end}
        lo, hi = self.a.duration - 1, self.b.duration - 1
        for t in self.base.tracks:
            for c in t.clips:
                if c.id in group:
                    head, tail = ops.max_handles(p, self.base, c)
                    if c.end in ends and tail is not None:
                        hi = min(hi, tail)
                    if c.start in ends and head is not None:
                        lo = min(lo, head)
        self.lo, self.hi = lo, hi

    def drag(self) -> None:
        want = self.snap_delta(self.df, [self.b.start])
        d = min(max(want, -self.lo), self.hi)
        if d != want:
            self.snap = None
        self.preview = ops.roll(self.base, self.a.id, self.b.id, d, linked=self.session.linked_selection, source_len=self.session.project) if d else self.base
        self.tip = [signed(d, self.base), f"Left {short_tc(self.a.duration + d, self.base)}, right {short_tc(self.b.duration - d, self.base)}"]
        if d != want:
            self.tip.append("No more footage" if min(self.lo, self.hi) < min(self.a.duration, self.b.duration) - 1 else "Limit reached")
        self.edge_frames((self.a.id, "out"), (self.b.id, "in"))


class Slip(Gesture):
    """Change which part of the source shows, without moving the clip."""

    label = "Slip clip"
    threshold = 2
    autoscroll = False

    def __init__(self, canvas, pos, mods, hit):
        super().__init__(canvas, pos, mods, hit)
        self.clip = hit.clip
        group = self.ctrl.with_links({self.clip.id})
        self.session.set_selection(group)
        p, heads, tails = self.session.project, [], []
        for t in self.base.tracks:
            for c in t.clips:
                if c.id in group:
                    h, tail = ops.max_handles(p, self.base, c)
                    heads.append(h)
                    tails.append(tail)
        self.head = min((x for x in heads if x is not None), default=None)
        self.tail = min((x for x in tails if x is not None), default=None)
        self.d = 0

    def drag(self) -> None:
        # Dragging right pulls earlier footage into view, like moving film behind a window.
        want = -round(self.df)
        d = want
        if self.head is not None:
            d = max(d, -self.head)
        if self.tail is not None:
            d = min(d, self.tail)
        self.d = d
        self.preview = ops.slip(self.base, self.clip.id, d, linked=self.session.linked_selection, source_len=self.session.project) if d else self.base
        found = self.preview.find_clip(self.clip.id)
        src = found[1].source_in if found else self.clip.source_in
        self.tip = [signed(d, self.base), f"Source starts at {format_tc(round(src * self.base.fps), self.base.fps)}"]
        if self.head is None and self.tail is None:
            self.tip = ["This clip has no source footage to slip"]
        elif d != want:
            self.tip.append("No more footage")
        self.edge_frames((self.clip.id, "in"), (self.clip.id, "out"))

    def paint(self, p: QPainter) -> None:
        """The whole source as an outline behind the clip, to show how much is left."""
        if self.head is None or self.tail is None:
            return
        row = self.view.row_of(self.hit.row.track.id)
        if row is None:
            return
        v, c = self.view, self.clip
        x0, x1 = v.fx(c.start - self.head - self.d), v.fx(c.end + self.tail - self.d)
        p.setPen(QPen(color("focus", 200), 1, Qt.PenStyle.DashLine))
        p.setBrush(color("focus", 24))
        p.drawRect(QRectF(x0, v.ry(row) + 2.5, x1 - x0, row.h - 6))


class Slide(Gesture):
    """Move a clip between its neighbours, which give and take the frames."""

    label = "Slide clip"
    threshold = 2

    def __init__(self, canvas, pos, mods, hit):
        super().__init__(canvas, pos, mods, hit)
        self.clip = hit.clip
        group = self.ctrl.with_links({self.clip.id})
        self.use_points(group)
        self.session.set_selection(group)
        p, tl = self.session.project, self.base
        lo, hi = self.clip.start, None
        for t in tl.tracks:
            for i, c in enumerate(t.clips):
                if c.id not in group:
                    continue
                a = t.clips[i - 1] if i else None
                b = t.clips[i + 1] if i + 1 < len(t.clips) else None
                if a is not None and a.end == c.start:
                    lo = min(lo, a.duration - 1)
                    tail = ops.max_handles(p, tl, a)[1]
                    if tail is not None:
                        hi = tail if hi is None else min(hi, tail)
                elif a is not None:
                    lo = min(lo, c.start - a.end)
                if b is not None and b.start == c.end:
                    hi = b.duration - 1 if hi is None else min(hi, b.duration - 1)
                    head = ops.max_handles(p, tl, b)[0]
                    if head is not None:
                        lo = min(lo, head)
                elif b is not None:
                    hi = b.start - c.end if hi is None else min(hi, b.start - c.end)
        self.lo, self.hi = lo, hi
        track = next(t for t in tl.tracks if any(c.id == self.clip.id for c in t.clips))
        i = next(i for i, c in enumerate(track.clips) if c.id == self.clip.id)
        self.around = [(c.id, e) for c, e in ((track.clips[i - 1] if i else None, "out"),
                                              (track.clips[i + 1] if i + 1 < len(track.clips) else None, "in")) if c]

    def drag(self) -> None:
        want = self.snap_delta(self.df, [self.clip.start, self.clip.end])
        d = max(want, -self.lo)
        if self.hi is not None:
            d = min(d, self.hi)
        if d != want:
            self.snap = None
        self.preview = ops.slide(self.base, self.clip.id, d, linked=self.session.linked_selection, source_len=self.session.project) if d else self.base
        self.tip = [signed(d, self.base), self.tc(self.clip.start + d)]
        if d != want:
            self.tip.append("Limit reached")
        self.edge_frames(*self.around)


class Live(Gesture):
    """Base for drags that write to the project as they go, as one undo step."""

    threshold = 2
    autoscroll = False

    def __init__(self, *a):
        super().__init__(*a)
        self.key = f"drag-{new_id()}"
        self.wrote = False

    def write(self, ids, fn) -> None:
        """``fn`` gets each clip as it was at the press."""
        base = {c.id: c for t in self.base.tracks for c in t.clips if c.id in ids}
        self.wrote |= self.ctrl._clips(self.label, base, lambda c: fn(base[c.id]), self.key)

    def finish(self) -> None:
        self.session.end_merge()

    def cancel(self) -> None:
        self.session.end_merge()
        if self.wrote:
            self.session.undo()
            self.session._redo.clear()  # a drag that was given up is not something to redo


class Fade(Live):
    label = "Change fade"

    def drag(self) -> None:
        c, kind, left = self.hit.clip, self.hit.row.track.kind, self.hit.kind == "fade_in"
        fi, fo = fade_values(c, kind)
        start = fi if left else fo
        d = self.df if left else -self.df
        n = round(min(max(start + d, 0), c.duration - (fo if left else fi)))
        if n * self.view.ppf < 3:
            n = 0

        def put(clip: Clip) -> Clip:
            field = {"fade_in" if left else "fade_out": min(n, clip.duration)}
            return replace(clip, audio=replace(clip.audio, **field)) if kind == "audio" else replace(clip, **field)

        self.write({c.id}, put)
        self.tip = [f"Fade {'in' if left else 'out'} {short_tc(n, self.base)}"]


def level_text(value: float, kind: str) -> str:
    if kind == "audio":
        return "Silent" if value <= -60 else f"{value:+.1f} dB"
    return f"{value * 100:.0f}%"


class Level(Live):
    """Drag a clip's volume or opacity line. Alt+click adds a key, or removes the one there."""

    def __init__(self, canvas, pos, mods, hit):
        super().__init__(canvas, pos, mods, hit)
        self.kind = hit.row.track.kind
        self.label = "Change volume" if self.kind == "audio" else "Change opacity"
        self.clip = hit.clip
        self.row_h = hit.row.h
        self.keyed: float | None = None  # key frame being dragged
        self.param = line_param(self.clip, self.kind)
        rel = min(max(self.f0 - self.clip.start, 0), self.clip.duration - 1)
        alt = mods & Mod.AltModifier
        if hit.kind == "key":
            self.keyed = self.param.keys[hit.key].frame
            if alt:
                self._store(remove_key(self.param, self.keyed), "Remove keyframe")
                self.keyed, self.done = None, True
                return
        elif alt:
            f = round(rel)
            self.param = set_key(self.param, f, evaluate(self.param, f))
            self._store(self.param, "Add keyframe")
            self.keyed = f
        self.done = False
        sel = self.session.selection
        self.ids = {self.clip.id}
        if self.keyed is None and self.clip.id in sel:
            self.ids |= {c.id for t in self.base.tracks if t.kind == self.kind for c in t.clips if c.id in sel}
        self.start = self.param.keys[self._index()].value if self.keyed is not None else evaluate(self.param, rel)
        self.rel = rel
        if self.clip.id not in sel:
            self.session.set_selection(self.ctrl.with_links({self.clip.id}))

    def _index(self) -> int:
        return next(i for i, k in enumerate(self.param.keys) if abs(k.frame - self.keyed) < 1e-6)

    def _with(self, c: Clip, param) -> Clip:
        return replace(c, audio=replace(c.audio, gain_db=param)) if self.kind == "audio" else replace(c, opacity=param)

    def _store(self, param, label: str) -> None:
        self.label = label
        self.write({self.clip.id}, lambda c: self._with(c, param))

    def drag(self) -> None:
        if self.done:
            return
        fine = 0.2 if self.mods & Mod.ShiftModifier else 1.0
        y = line_y(self.start, self.kind, self.row_h) + (self.pos.y() - self.press.y()) * fine
        value = line_value(y, self.kind, self.row_h)
        if self.kind == "audio":
            value = round(value, 1)
            if abs(value) < 0.35 and fine == 1.0:
                value = 0.0
        else:
            value = round(value, 2)
        delta = value - self.start
        if self.keyed is not None:
            i = self._index()
            keys = list(self.param.keys)
            lo = keys[i - 1].frame + 1 if i else 0
            hi = keys[i + 1].frame - 1 if i + 1 < len(keys) else self.clip.duration - 1
            keys[i] = replace(keys[i], value=value, frame=min(max(round(self.keyed + self.df), lo), max(hi, lo)))
            self._store(Animated(tuple(keys)), self.label)
        else:
            self.write(self.ids, lambda c: self._with(c, self._shift(line_param(c, self.kind), delta)))
        self.tip = [level_text(value, self.kind)]
        if abs(delta) > 1e-9 and self.kind == "audio":
            self.tip.append(f"{delta:+.1f} dB change")

    def _shift(self, param, delta: float):
        lo, hi = (-60.0, 12.0) if self.kind == "audio" else (0.0, 1.0)
        if not isinstance(param, Animated):
            return min(max(param + delta, lo), hi)
        # A keyed line: move the piece that was grabbed, that is the keys on both sides of it.
        keys = param.keys
        after = next((i for i, k in enumerate(keys) if k.frame > self.rel), len(keys))
        near = {max(after - 1, 0), min(after, len(keys) - 1)}
        return Animated(tuple(replace(k, value=min(max(k.value + delta, lo), hi)) if i in near else k for i, k in enumerate(keys)))

    def click(self) -> None:
        self.session.end_merge()

    def finish(self) -> None:
        self.session.end_merge()


class TransitionEdge(Gesture):
    label = "Change transition length"
    threshold = 2

    def drag(self) -> None:
        tr = self.hit.trans
        found = [self.base.find_clip(i) if i else None for i in (tr.clip_a, tr.clip_b)]
        a, b = (f[1] if f else None for f in found)
        left = self.hit.kind == "trans_in"
        d = round(-self.df if left else self.df)
        both = a is not None and b is not None
        n = max(1, tr.duration + d * (2 if both and self._centred(tr, b) else 1))
        n = min(n, *(c.duration for c in (a, b) if c is not None))
        limit = ""
        if both:
            fit, ok = self.ctrl.fit_transition(self.base, a, b, max(n, 2))
            if ok and fit < n:
                n, limit = fit, "No more footage"
        self.preview = ops.set_transition_duration(self.base, tr.id, n) if n != tr.duration else self.base
        self.tip = [f"Transition {short_tc(n, self.base)}"]
        if limit:
            self.tip.append(limit)

    @staticmethod
    def _centred(tr, b: Clip) -> bool:
        return abs((b.start - tr.start) - (tr.end - b.start)) <= 1


class MarkerDrag(Gesture):
    label = "Move marker"

    def __init__(self, canvas, pos, mods, marker, end: bool):
        super().__init__(canvas, pos, mods)
        self.marker, self.end = marker, end
        self.use_points()
        self._points = [q for q in self._points if q != marker.frame]

    def drag(self) -> None:
        m = self.marker
        at = m.frame + (max(m.duration, 1) if self.end else 0)
        d = self.snap_delta(self.df, [at])
        if self.end:
            new = replace(m, duration=max(1, m.duration + d))
            self.tip = [f"Length {short_tc(new.duration, self.base)}"]
        else:
            new = replace(m, frame=max(0, m.frame + d))
            self.tip = [self.tc(new.frame)]
        if m.name:
            self.tip.append(m.name)
        self.preview = ops.update_marker(self.base, m.id, frame=new.frame, duration=new.duration)

    def click(self) -> None:
        self.session.set_playhead(self.marker.frame)


class RangeDrag(Gesture):
    """Drag the in or the out point on the ruler."""

    label = "Change in and out"

    def __init__(self, canvas, pos, mods, which: str):
        super().__init__(canvas, pos, mods)
        self.which = which
        self.use_points()
        mine = self.base.in_point if which == "in" else self.base.out_point
        self._points = [q for q in self._points if q != mine]

    def drag(self) -> None:
        tl = self.base
        if self.which == "in":
            f = max(0, tl.in_point + self.snap_delta(self.df, [tl.in_point]))
            f = min(f, tl.out_point - 1) if tl.out_point is not None else f
            self.preview = replace(tl, in_point=f)
        else:
            f = tl.out_point + self.snap_delta(self.df, [tl.out_point])
            f = max(f, (tl.in_point or 0) + 1)
            self.preview = replace(tl, out_point=f)
        self.tip = [self.tc(f if self.which == "in" else f - 1)]
        r = (self.preview.in_point or 0, self.preview.out_point if self.preview.out_point is not None else tl.duration)
        self.tip.append(f"Length {short_tc(max(0, r[1] - r[0]), tl)}")


def draw_insert_mark(p: QPainter, x: float, y0: float, y1: float) -> None:
    """The arrow shown where later clips will be pushed along."""
    p.setPen(QPen(color("focus"), 2))
    p.drawLine(QPointF(x, y0), QPointF(x, y1))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color("focus"))
    m = (y0 + y1) / 2
    p.drawPolygon(QPolygonF([QPointF(x + 2, m - 7), QPointF(x + 12, m), QPointF(x + 2, m + 7)]))
