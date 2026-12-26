"""Playback's side of the sound: follows the loop, keeps time, and gives short bits while scrubbing.

The device is started and stopped on a small thread of its own, since opening one can take a while.
"""

from __future__ import annotations

import logging
import threading
from fractions import Fraction

import numpy as np

from ..audio import filters
from ..audio.mixer import frame_to_sample
from ..model.types import Project, Timeline
from .clock import Course

log = logging.getLogger(__name__)
GRAIN = 0.08  # seconds heard for each scrub step
SCRUB_REST = 0.6  # seconds without a step before the device is let go


class SoundOut:
    """The master clock while playing. ``device`` is an ``audio.device.AudioOut`` or the like."""

    def __init__(self, mixer, device, threaded: bool = True):
        self.mixer, self.device = mixer, device
        self._scene: tuple[Project | None, str] = (None, "")
        self._cond = threading.Condition()
        self._todo = None
        self._token = 0  # one for each start or stop asked
        self._live = -1  # the start that is running
        self.broken = False  # the device failed, so its time cannot be trusted
        self._course: Course | None = None
        self._first = 0
        self._per_second = 1.0
        self._scrubbing = False
        self._grain_from: int | None = None
        self._grain: np.ndarray | None = None
        self._closing = False
        self._threaded = threaded
        self._thread: threading.Thread | None = None

    # ---- asked by the player
    def set_scene(self, project: Project | None, timeline_id: str) -> None:
        self._scene = (project, timeline_id)

    def prepare(self, course: Course, tl: Timeline) -> bool:
        if self.device is None:
            return False
        self._course = course
        self._first = frame_to_sample(course.start, tl)
        if course.speed < 0:
            self._first = frame_to_sample(course.start + 1, tl)
        self._per_second = tl.sample_rate * float(course.speed)
        self._render = self._reader(course, tl)
        self._rate = tl.sample_rate
        return True

    def start(self) -> None:
        self._scrubbing = self.broken = False
        self._ask(("play", self._render, self._first, float(self._course.speed), self._rate))

    def elapsed(self) -> float:
        """Seconds of sound heard since the start. 0 until the device is running."""
        if self._live != self._token:
            return 0.0
        return max(0.0, (self.device.position() - self._first) / self._per_second)

    def stop(self) -> None:
        if self._live >= 0 or self._scrubbing or self._todo is not None:
            self._scrubbing = False
            self._ask(("stop",))

    def snippet(self, frame: int, tl: Timeline | None) -> None:
        """A short bit of sound at ``frame``. The newest one wins."""
        if tl is None or self.device is None or not tl.sample_rate:
            return
        self._grain_from = frame_to_sample(frame, tl)
        self._rate = tl.sample_rate
        if not self._scrubbing:
            self._scrubbing = True
            self._ask(("scrub", self._rate))
        else:
            with self._cond:
                self._cond.notify_all()

    def warm(self) -> None:
        """Load the sound library ahead of the first play, since that takes a while."""
        if self._live < 0 and not self._scrubbing and self._todo is None:
            self._ask(("warm",))

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(5)
        elif self.device is not None:
            self.device.stop()

    # ---- the sound itself, called by the device's worker
    def _reader(self, c: Course, tl: Timeline):
        lo, hi = frame_to_sample(c.lo, tl), frame_to_sample(c.hi, tl)
        size = Fraction(c.hi - c.lo) * tl.sample_rate / tl.fps

        def render(at: int, n: int) -> np.ndarray:
            project, tid = self._scene
            if project is None or project.timeline(tid) is None:
                return np.zeros((n, 2), np.float32)
            parts, end = [], at + n
            while at < end:
                if lo <= at < hi:
                    k, src = min(end, hi) - at, at
                elif c.loop and (at >= hi if c.speed > 0 else at < lo):
                    turn = ((at - lo) / size).__floor__()
                    a, b = lo + round(turn * size), lo + round((turn + 1) * size)
                    if at >= b:  # rounding put this sample in the next turn
                        a, b = b, lo + round((turn + 2) * size)
                    k, src = min(end, b) - at, min(lo + at - a, hi - 1)
                    k = max(1, min(k, hi - src))
                else:  # before the start or past the end of a single run
                    k, src = (min(end, lo) - at if at < lo else end - at), None
                parts.append(np.zeros((k, 2), np.float32) if src is None else self.mixer.render(project, tid, src, k))
                at += k
            return parts[0] if len(parts) == 1 else np.concatenate(parts)

        return render

    def _scrub(self, _at: int, n: int) -> np.ndarray:
        at, self._grain_from = self._grain_from, None
        project, tid = self._scene
        if at is not None and project is not None and project.timeline(tid) is not None:
            size = int(GRAIN * self._rate)
            g = self.mixer.render(project, tid, at, size)
            fade = np.minimum(1, np.minimum(np.arange(size), np.arange(size)[::-1]) / (size / 6))
            self._grain = g * fade[:, None].astype(np.float32)
        out = np.zeros((n, 2), np.float32)
        if self._grain is not None:
            k = min(n, len(self._grain))
            out[:k] = self._grain[:k]
            self._grain = self._grain[k:] if k < len(self._grain) else None
        return out

    # ---- the control thread
    def _ask(self, what: tuple) -> None:
        with self._cond:
            self._token += 1
            self._todo = (self._token, what)
            if not self._threaded:
                todo, self._todo = self._todo, None
            else:
                if self._thread is None and not self._closing:
                    self._thread = threading.Thread(target=self._control, name="sound-control", daemon=True)
                    self._thread.start()
                self._cond.notify_all()
                return
        self._do(*todo)

    def _do(self, token: int, what: tuple) -> None:
        d = self.device
        try:
            if what[0] == "play":
                _, render, first, speed, rate = what
                d.stop()
                d.rate = rate
                d.start(render, first, speed)
                self._live = token
            elif what[0] == "scrub":
                d.stop()
                self._live = -1
                if d.available:
                    d.rate = what[1]
                    d.start(self._scrub, 0, 1.0)
            elif what[0] == "warm":
                d.available  # noqa: B018  (asking loads it)
                filters.warm()
            else:
                d.stop()
                self._live = -1
        except Exception:
            self.broken = True
            log.exception("the sound device failed")

    def _control(self) -> None:
        while True:
            with self._cond:
                while self._todo is None and not self._closing:
                    woken = self._cond.wait(SCRUB_REST if self._scrubbing else None)
                    if not woken and self._scrubbing and self._todo is None:
                        self._scrubbing = False
                        self._todo = (self._token, ("stop",))
                if self._closing:
                    break
                todo, self._todo = self._todo, None
            self._do(*todo)
        self._do(self._token, ("stop",))
