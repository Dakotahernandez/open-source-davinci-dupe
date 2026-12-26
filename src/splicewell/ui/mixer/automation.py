"""Writing fader and knob moves as keyframes while the timeline plays.

A pass starts when a fader is grabbed on a strip with W on, and ends when it is let go. The moves
replace the automation under them. Before and after, the old automation stays, with a short glide back.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from PySide6.QtCore import QObject, QTimer, Signal

from ...model.params import Animated, Keyframe, Param, evaluate
from ..widgets.paths import update_owner

GLIDE = 0.2  # seconds back to what was there before


def thin(points: list[tuple[float, float]], tolerance: float) -> list[tuple[float, float]]:
    """Fewest points whose straight lines stay within ``tolerance`` of all of them."""
    if len(points) < 3:
        return list(points)
    keep = {0, len(points) - 1}
    todo = [(0, len(points) - 1)]
    while todo:
        a, b = todo.pop()
        (x0, y0), (x1, y1) = points[a], points[b]
        worst, at = tolerance, -1
        for i in range(a + 1, b):
            x, y = points[i]
            d = abs(y - (y0 + (y1 - y0) * (x - x0) / ((x1 - x0) or 1)))
            if d > worst:
                worst, at = d, i
        if at >= 0:
            keep.add(at)
            todo += [(a, at), (at, b)]
    return [points[i] for i in sorted(keep)]


def written(old: Param, points: list[tuple[float, float]], glide: float | None, tolerance: float) -> Animated:
    """``old`` with ``points`` written over it. ``glide`` None means the pass is still going on."""
    f0, f1 = points[0][0], points[-1][0]
    keys = [k for k in old.keys if k.frame < f0] if isinstance(old, Animated) else []
    if keys and keys[-1].frame < f0 - 1:
        keys.append(Keyframe(f0 - 1, evaluate(old, f0 - 1)))
    elif not keys and f0 > 0:
        keys.append(Keyframe(f0 - 1, evaluate(old, f0 - 1)))
    keys += [Keyframe(f, v) for f, v in (points if glide is None else thin(points, tolerance))]
    if glide is not None:
        back = f1 + max(1, round(glide))
        keys.append(Keyframe(back, evaluate(old, back)))
        if isinstance(old, Animated):
            keys += [k for k in old.keys if k.frame > back]
    return Animated(tuple(keys))


@dataclass(slots=True)
class _Pass:
    old: Param
    value: float
    points: list[tuple[float, float]] = field(default_factory=list)
    label: str = "Write automation"
    merge: str | None = None


class Writer(QObject):
    armed_changed = Signal()

    def __init__(self, session, services, parent: QObject | None = None):
        super().__init__(parent)
        self.session, self.services = session, services
        self.armed: set[str] = set()
        self._passes: dict[tuple[str, str], _Pass] = {}
        self._timer = QTimer(self, interval=60)
        self._timer.timeout.connect(self._hold)
        player = getattr(services, "player", None)
        if player is not None:
            player.state_changed.connect(lambda on: None if on else self._finish_all())

    @property
    def playing(self) -> bool:
        p = getattr(self.services, "player", None)
        return bool(p is not None and p.playing)

    def arm(self, tid: str, on: bool) -> None:
        (self.armed.add if on else self.armed.discard)(tid)
        self.armed_changed.emit()

    @staticmethod
    def _field(tid: str, which: str) -> str:
        return "master_gain_db" if tid == "" else which

    def _param(self, tid: str, which: str) -> Param:
        tl = self.session.timeline
        o = tl if tid == "" else tl.track(tid)
        return getattr(o, self._field(tid, which)) if o is not None else 0.0

    def begin(self, tid: str, which: str) -> None:
        if self.playing and tid in self.armed:
            old = self._param(tid, which)
            f = self.session.playhead
            self._passes[tid, which] = _Pass(old, float(evaluate(old, f)), [(f, float(evaluate(old, f)))])
            self._timer.start()

    def move(self, tid: str, which: str, value: float, label: str, merge: str | None) -> bool:
        """True when a pass took the value. Otherwise the strip sets it in the ordinary way."""
        p = self._passes.get((tid, which))
        if p is None:
            return False
        p.value, p.merge = value, merge
        self._point(tid, which, p)
        return True

    def _point(self, tid: str, which: str, p: _Pass) -> None:
        f = self.session.playhead
        if f < p.points[-1][0]:  # looped back: keep what was written, go on from here
            self._write(tid, which, p, True)
            p.old, p.points = self._param(tid, which), [(f, p.value)]
        elif f == p.points[-1][0]:
            p.points[-1] = (f, p.value)
        else:
            p.points.append((f, p.value))
        self._write(tid, which, p, False)

    def _write(self, tid: str, which: str, p: _Pass, final: bool) -> None:
        tl = self.session.timeline
        if tl is None:
            return
        glide = GLIDE * float(tl.fps) if final else None
        new = written(p.old, p.points, glide, 0.02 if which == "pan" else 0.25)
        self.session.edit_timeline("Write pan" if which == "pan" else "Write level",
                                   lambda t: update_owner(t, tid, lambda o: replace(o, **{self._field(tid, which): new})), p.merge)

    def _hold(self) -> None:
        if not self._passes:
            self._timer.stop()
        for (tid, which), p in list(self._passes.items()):
            if self.session.playhead != p.points[-1][0]:
                self._point(tid, which, p)

    def end(self, tid: str, which: str, label: str = "", merge: str | None = None) -> None:
        p = self._passes.pop((tid, which), None)
        if p is not None:
            if self.session.playhead > p.points[-1][0]:
                p.points.append((self.session.playhead, p.value))
            self._write(tid, which, p, True)

    def _finish_all(self) -> None:
        for tid, which in list(self._passes):
            self.end(tid, which)
        self.session.end_merge()
