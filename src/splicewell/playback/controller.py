"""The transport: play, shuttle, seek and scrub, with pictures kept in step with the sound."""

from __future__ import annotations

import logging
import math
from fractions import Fraction

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal

from ..model.types import Project, Timeline
from .clock import Course, SystemClock
from .frames import FrameStore, Job, Scene, scaled
from .sound import SoundOut

log = logging.getLogger(__name__)
SHUTTLE = (1, 2, 4, 8)
QUALITIES = {"full": 1.0, "half": 0.5, "quarter": 0.25}
LEAD_TICKS = 16  # pictures drawn ahead of the clock
PREROLL = 3  # ready pictures wanted before the clock starts
MOST_LATE = 0.5  # seconds ahead of the clock at most that a slow renderer aims for
PREROLL_LIMIT = 0.4  # seconds to wait for them at most
IDLE_DELAY = 700  # ms of rest before the range around the playhead is cached


class Player(QObject):
    """Plays one timeline. The program viewer and the source viewer each have one.

    Nothing here blocks: pictures come from ``FrameStore`` workers, and a tick that has no
    picture yet is passed over and counted in ``dropped``.
    """

    frame_ready = Signal(object, int)  # uint8 RGBA (h, w, 4) and its timeline frame
    state_changed = Signal(bool)
    dropped = Signal(int)  # total since play began
    position_changed = Signal(int)
    speed_changed = Signal(float)
    loop_changed = Signal(bool)
    quality_changed = Signal()
    cached_changed = Signal()
    failed = Signal(str)
    _finished = Signal(object)

    def __init__(self, renderer, mixer=None, device=None, clock: SystemClock | None = None, threads: int = 2,
                 timers: bool = True, parent: QObject | None = None):
        """``renderer`` is a callable that returns the renderer to use now. ``device`` is a sound output or None."""
        super().__init__(parent)
        self.peers: list[Player] = [self]  # share this list so that one player stops the others
        self.playing = False
        self.speed = 1.0
        self.position = 0
        self.last_frame: np.ndarray | None = None
        self.last_frame_index = -1
        self.before_frame: np.ndarray | None = None  # what "before" shows while compare is on
        self.complete = True  # False when the picture on screen lacks a file
        self.drops = 0
        self.shown = 0
        self.scrub_sound = True
        self.cache_when_idle = True
        self.sound = SoundOut(mixer, device) if mixer is not None else None
        self._clock = clock or SystemClock()
        self._master = self._clock
        self._timers = timers
        self._loop = False
        self._quality = "auto"
        self._auto = 1.0  # what "auto" uses while playing
        self._view: tuple[int, int] | None = None
        self._proxies = False
        self._bypass, self._compare = "", False
        self._alpha = False
        self._plan_view = None
        self._reference: np.ndarray | None = None
        self._project: Project | None = None
        self._tid = ""
        self._course: Course | None = None
        self._tick = -1
        self._shown_tick = -1
        self._shown_generation = -1
        self._anchor = 0  # ticks played before the current course began
        self._waiting = False  # preroll
        self._return_to: int | None = None
        self._recent: list[bool] = []
        self._asked: int | None = None  # the frame a seek still owes
        self._asked_order: list[int] = []
        self._finished.connect(self._on_finished, Qt.QueuedConnection if threads else Qt.DirectConnection)
        self.store = FrameStore(renderer, self._finished.emit, threads, on_error=self.failed.emit)
        self._timer = QTimer(self, timerType=Qt.PreciseTimer, singleShot=True)
        self._timer.timeout.connect(self.advance)
        self._idle_timer = QTimer(self, singleShot=True, interval=IDLE_DELAY)
        self._idle_timer.timeout.connect(self._cache_around)

    # ---- what to play
    @property
    def timeline(self) -> Timeline | None:
        return self._project.timeline(self._tid) if self._project else None

    @property
    def duration(self) -> int:
        tl = self.timeline
        return tl.duration if tl else 0

    @property
    def cached_frames(self) -> list[int]:
        return self.store.ready_frames(self.size)

    def set_scene(self, project: Project | None, timeline_id: str) -> None:
        """Take a new snapshot. While playing, pictures already drawn stay up until fresh ones are ready."""
        other = timeline_id != self._tid
        if other and self.playing:
            self.pause()
        old = self.timeline
        self._project, self._tid = project, timeline_id
        self._sync_scene()
        if self.sound:
            self.sound.set_scene(project, timeline_id)
        tl = self.timeline
        if self.playing:
            if old is not None and tl is not None and (old.duration, old.in_point, old.out_point) != (tl.duration, tl.in_point, tl.out_point):
                self._rebound()
            self._schedule()
        else:
            if other:
                self._move(0)
            self._ask(self.position)

    def _sync_scene(self) -> None:
        ok = self._project is not None and self._project.timeline(self._tid) is not None
        self.store.set_scene(Scene(self._project, self._tid, self._proxies, self._bypass, self._compare and self._reference is None,
                                   self._alpha, self._plan_view) if ok else None)

    def refresh(self) -> None:
        """Draw everything again: a file came back or the renderer changed."""
        self.store.refresh()
        self._schedule() if self.playing else self._ask(self.position)

    # ---- settings
    @property
    def loop(self) -> bool:
        return self._loop

    @loop.setter
    def loop(self, on: bool) -> None:
        if bool(on) != self._loop:
            self._loop = bool(on)
            if self.playing:
                self._rebound()
            self.loop_changed.emit(self._loop)

    @property
    def quality(self) -> str:
        return self._quality

    @quality.setter
    def quality(self, q: str) -> None:
        if q not in QUALITIES and q != "auto":
            raise ValueError(q)
        self._quality = q
        self._look_changed()

    @property
    def proxies(self) -> bool:
        return self._proxies

    @proxies.setter
    def proxies(self, on: bool) -> None:
        self._proxies = bool(on)
        self._look_changed()

    @property
    def bypass(self) -> str:
        return self._bypass

    @bypass.setter
    def bypass(self, what: str) -> None:
        self._bypass = what
        self._look_changed()

    @property
    def alpha(self) -> bool:
        """Keep transparency in the pictures instead of the timeline's background."""
        return self._alpha

    @alpha.setter
    def alpha(self, on: bool) -> None:
        self._alpha = bool(on)
        self._look_changed()

    @property
    def plan_view(self):
        """A function FramePlan -> FramePlan for the screen only: the grade page shows mattes with it. None is normal."""
        return self._plan_view

    @plan_view.setter
    def plan_view(self, fn) -> None:
        if fn != self._plan_view:
            self._plan_view = fn
            self._look_changed()

    @property
    def reference(self) -> np.ndarray | None:
        """A picture (uint8 RGBA, any size) for the wipe to show instead of the ungraded one."""
        return self._reference

    @reference.setter
    def reference(self, img: np.ndarray | None) -> None:
        self._reference = img
        if self._compare:
            self._look_changed()

    @property
    def compare(self) -> bool:
        return self._compare

    @compare.setter
    def compare(self, on: bool) -> None:
        self._compare = bool(on)
        if not on:
            self.before_frame = None
        self._look_changed()

    def _look_changed(self) -> None:
        self._sync_scene()
        self._schedule() if self.playing else self._ask(self.position, always=True)
        self.quality_changed.emit()

    def set_view_size(self, w: int, h: int) -> None:
        """Device pixels the picture covers on screen. "Auto" draws no more than that needs."""
        if (w, h) != self._view:
            before = self.size
            self._view = (w, h)
            if self.size != before and not self.playing:
                self._ask(self.position)

    @property
    def scale(self) -> float:
        if self._quality != "auto":
            return QUALITIES[self._quality]
        fit = 1.0
        tl = self.timeline
        if self._view and tl:
            need = max(self._view[0] / tl.width, self._view[1] / tl.height)
            fit = next((s for s in (0.25, 0.5) if need <= s * 1.05), 1.0)
        return min(fit, self._auto) if self.playing else fit

    @property
    def size(self) -> tuple[int, int]:
        tl = self.timeline
        return scaled(tl.width, tl.height, self.scale) if tl else (0, 0)

    # ---- transport
    def play(self, speed: float = 1.0) -> None:
        if speed == 0:
            return self.pause()
        end = self.duration
        at = self.position
        if speed > 0 and at >= end - 1 and not self._loop:
            at = 0
        elif speed < 0 and at <= 0 and not self._loop:
            at = end - 1
        lo, hi = self._range() if self._loop else (0, end)
        self._run(at, lo, hi, speed)

    def _range(self) -> tuple[int, int]:
        tl = self.timeline
        if tl is None:
            return 0, 0
        lo = 0 if tl.in_point is None else min(tl.in_point, max(tl.duration - 1, 0))
        hi = tl.duration if tl.out_point is None else min(tl.out_point, tl.duration)
        return (lo, hi) if hi > lo else (0, tl.duration)

    def play_range(self, lo: int, hi: int, start: int | None = None, back_to: int | None = None) -> None:
        """Play ``[lo, hi)`` once, or round and round when loop is on. Then go to ``back_to``."""
        lo, hi = max(0, lo), min(hi, self.duration)
        if hi > lo:
            self._run(lo if start is None else start, lo, hi, 1.0)
            self._return_to = back_to

    def play_in_to_out(self) -> None:
        self.play_range(*self._range())

    def play_around(self, seconds: float = 2.0) -> None:
        """Play from before the playhead to after it, then come back: for judging a cut."""
        tl = self.timeline
        if tl:
            n = math.ceil(seconds * tl.fps)
            self.play_range(self.position - n, self.position + n, back_to=self.position)

    def _run(self, start: int, lo: int, hi: int, speed: float) -> None:
        if hi <= lo or self.timeline is None:
            return
        for p in self.peers:
            if p is not self and p.playing:
                p.pause()
        was = self.playing
        self._halt()
        self._return_to = None
        self._asked = None
        self._idle_timer.stop()
        self.playing = True
        self.drops = self.shown = 0
        self._recent.clear()
        self._begin(Course(min(max(start, lo), hi - 1), lo, hi, Fraction(speed).limit_denominator(1000), self._loop))
        if speed != self.speed or not was:
            self.speed = speed
            self.speed_changed.emit(speed)
        if not was:
            self.state_changed.emit(True)
        self.dropped.emit(0)

    def _begin(self, course: Course) -> None:
        self._course = course
        self._move(course.start)
        self._tick = self._shown_tick = -1
        self._waiting = True
        self._waited_from = self._clock.now()
        self._schedule()
        self.advance()

    def _start_clock(self) -> None:
        self._waiting = False
        self._master = self.sound if self.sound and self.sound.prepare(self._course, self.timeline) else self._clock
        self._master.start()

    def _halt(self) -> None:
        self._timer.stop()
        self._clock.stop()
        if self.sound:
            self.sound.stop()

    def pause(self) -> None:
        if not self.playing:
            return
        self._halt()
        self.playing = False
        self._waiting = False
        self.speed = 0.0
        back, self._return_to = self._return_to, None
        self.state_changed.emit(False)
        self.speed_changed.emit(0.0)
        if back is not None:
            self._move(back)
        self._ask(self.position)

    def toggle(self) -> None:
        self.pause() if self.playing else self.play(1.0)

    def jkl(self, direction: int) -> None:
        """L and J press faster each time, the other one slows down and turns round, K stops."""
        if direction == 0:
            return self.pause()
        now = self.speed if self.playing else 0.0
        if now * direction > 0:
            step = next((i for i, s in enumerate(SHUTTLE) if s >= abs(now)), 0)
            return self.play(direction * SHUTTLE[min(step + 1, len(SHUTTLE) - 1)])
        if abs(now) > 1:
            step = next(i for i, s in enumerate(SHUTTLE) if s >= abs(now))
            return self.play(-direction * SHUTTLE[step - 1])
        self.play(direction)

    def seek(self, frame: int) -> None:
        """Go to ``frame``. Playing goes on from there. The newest seek always wins."""
        frame = max(0, int(frame))
        if self.playing:
            c = self._course
            lo, hi = (c.lo, c.hi) if c.lo <= frame < c.hi else (0, max(self.duration, 1))
            speed = self.speed
            self._move(frame)
            self._run(frame, lo, hi, speed)
            return
        moved = frame != self.position
        self._move(frame)
        self._ask(frame, always=True)
        if moved and self.scrub_sound and self.sound:
            self.sound.snippet(frame, self.timeline)

    def step(self, n: int) -> None:
        if self.playing:
            self.pause()
        self.seek(self.position + n)

    def to_start(self) -> None:
        self.seek(0)

    def to_end(self) -> None:
        self.seek(max(0, self.duration - 1))

    def _move(self, frame: int) -> None:
        if frame != self.position:
            self.position = frame
            self.position_changed.emit(frame)

    def _rebound(self) -> None:
        """The range or loop changed under a running clock: carry on from where we are."""
        if self.duration <= 0:
            return self.pause()
        lo, hi = self._range() if self._loop else (0, self.duration)
        back = self._return_to
        self._run(self.position, lo, hi, self.speed)
        self._return_to = back

    # ---- the clock
    def advance(self) -> None:
        """Show what is due now. Runs on a timer, or by hand in tests."""
        if not self.playing:
            return
        tl, c = self.timeline, self._course
        if tl is None:
            return self.pause()
        fps = tl.fps
        if self._waiting:
            ready = all(self.store.get(f, self.size, stale=True) for f, _s in self._ahead(0, PREROLL))
            if not ready and self._clock.now() - self._waited_from < PREROLL_LIMIT:
                return self._rearm(0.004)
            self._start_clock()
        if self._master is self.sound and self.sound.broken:
            self._master = self._clock  # play on without sound rather than stop
            self._clock.start()
        now = self._master.elapsed() * float(fps)
        tick = math.floor(now + 1e-6)
        if c.ended(tick):
            self._count_missed(tick)
            last = c.hi - 1 if c.speed > 0 else c.lo
            self._move(last)
            return self.pause()
        if tick > self._tick:
            self._count_missed(tick)
            self._tick = tick
            self._move(c.frame(tick))
            self._schedule()
        if self._shown_tick < tick:
            f = c.frame(tick)
            pic = self.store.get(f, self.size, stale=True)
            if pic is None and f == self.last_frame_index:
                self._shown_tick = tick  # slower than one frame a tick: it is still up
            elif pic is not None:
                self._shown_tick = tick
                self.shown += 1
                self._show(pic, f)
        self._rearm((tick + 1 - now) / float(fps) if self._shown_tick == tick else 0.002)

    def _rearm(self, seconds: float) -> None:
        if self._timers and self.playing:
            self._timer.start(max(1, math.ceil(seconds * 1000)))

    def _count_missed(self, tick: int) -> None:
        """Ticks before ``tick`` whose picture never came up."""
        missed = tick - 1 - self._shown_tick
        if missed > 0:
            self.drops += missed
            self._shown_tick = tick - 1
            self.dropped.emit(self.drops)
        self._adapt(missed)

    def _adapt(self, missed: int) -> None:
        """Auto quality: go down when pictures keep coming late, up again when drawing is easy."""
        if self._quality != "auto" or self._tick < 12:  # the first moments say little
            return
        self._recent = (self._recent + [True] * min(missed, 4) + [False])[-48:]
        if sum(self._recent) >= 8 and self._auto > 0.25:
            self._auto /= 2
            self._recent.clear()
            self.store.forget_cost()
            self.quality_changed.emit()
        elif len(self._recent) == 48 and not any(self._recent) and self._auto < 1:
            tl = self.timeline
            workers = max(1, len(self.store._threads))
            if self.store.cost * 5 < workers / float(tl.fps):  # four times the pixels must still fit
                self._auto *= 2
                self.store.forget_cost()
                self.quality_changed.emit()
            self._recent.clear()

    def _ahead(self, first: int, count: int) -> list[tuple[int, tuple[int, int]]]:
        c, size = self._course, self.size
        out, seen = [], set()
        for t in range(first, first + count):
            if c.ended(t):
                break
            f = c.frame(t)
            if f not in seen:
                seen.add(f)
                out.append((f, size))
        return out

    def _schedule(self) -> None:
        """Ask for the pictures that can still be ready in time, soonest first."""
        if self._course is None or self.timeline is None:
            return
        if self._waiting:
            first = 0
        else:
            late = min(self.store.cost, MOST_LATE) * float(self.timeline.fps)
            first = max(self._tick, 0) + math.ceil(late - 0.2)
        self.store.want(self._ahead(first, LEAD_TICKS), center=self.position)

    # ---- paused pictures
    def _ask(self, frame: int, always: bool = False) -> None:
        self._idle_timer.stop()
        if self.timeline is None:
            self.store.want(())
            return
        size = self.size
        pic = self.store.get(frame, size)
        if pic is not None:
            self._asked = None
            self._asked_order.clear()
            self.store.want((), center=frame)
            if always or pic.image is not self.last_frame or frame != self.last_frame_index:
                self._show(pic, frame)
            self._rest()
            return
        self._asked = frame
        if frame in self._asked_order:
            self._asked_order.remove(frame)
        self._asked_order = (self._asked_order + [frame])[-8:]
        wants = [(frame, size)]
        draft = self._draft_size()
        if draft and (self.store.cost > 0.06 or not self.store.cost):
            wants.insert(0, (frame, draft))
        self.store.want(wants, center=frame)

    def _draft_size(self) -> tuple[int, int] | None:
        tl = self.timeline
        return scaled(tl.width, tl.height, self.scale / 4) if self.scale > 0.2 else None

    def _on_finished(self, job: Job) -> None:
        if self.playing:
            if self._waiting or self._shown_tick < self._tick:
                self.advance()
            return
        if self._asked is None:
            self.cached_changed.emit()
            return
        if job.frame == self._asked:
            pic = self.store.get(job.frame, job.size)
            if pic is None:
                # Changed again while it was drawn, as when a handle is dragged: still nearer than what is up.
                pic = self.store.get(job.frame, job.size, stale=True)
                if pic is not None and pic.generation > self._shown_generation:
                    self._show(pic, job.frame)
                return
            self._asked_order.clear()
            self._show(pic, job.frame)
            if job.size == self.size:
                self._asked = None
                self._rest()
        elif job.frame in self._asked_order:
            # Mid-drag: a frame asked for a moment ago is better than a frozen picture, as long as
            # nothing asked for later has been shown.
            pic = self.store.get(job.frame, job.size)
            if pic is not None:
                del self._asked_order[: self._asked_order.index(job.frame) + 1]
                self._show(pic, job.frame)

    def _show(self, pic, frame: int) -> None:
        self._shown_generation = pic.generation
        self.last_frame, self.last_frame_index, self.complete = pic.image, frame, pic.complete
        self.before_frame = self._reference if self._compare and self._reference is not None else pic.before
        self.frame_ready.emit(pic.image, frame)

    def _rest(self) -> None:
        if self.cache_when_idle and self._timers:
            self._idle_timer.start()

    def _cache_around(self) -> None:
        """At rest, get the range around the playhead ready, ahead of it first."""
        if self.playing or self._asked is not None or self.timeline is None:
            return
        size, end, at = self.size, self.duration, self.position
        fps = math.ceil(self.timeline.fps)
        frames = list(range(at + 1, min(end, at + 5 * fps))) + list(range(at - 1, max(-1, at - fps), -1))
        self.store.want((), [(f, size) for f in frames], center=at)

    def close(self) -> None:
        self._halt()
        self._idle_timer.stop()
        self.playing = False
        if self.sound:
            self.sound.close()
        self.store.close()


class PlaybackController(Player):
    """The program player: follows the session's project, timeline and playhead."""

    def __init__(self, session, services, **kw):
        self.session = session
        super().__init__(lambda: services.renderer, services.mixer, **kw)
        self._moving = False
        self._before_pick: str | None = None  # the bypass to go back to after a colour was picked
        session.source_colors.connect(self._source_colors)
        session.project_changed.connect(lambda _old, _new: self._follow())
        session.timeline_changed.connect(lambda _id: self._follow())
        session.project_opened.connect(self._follow)
        session.playhead_changed.connect(self._playhead)
        session.play_requested.connect(self.play)
        if self.sound and self._timers:
            self._warm = QTimer(self, singleShot=True, interval=1500)
            self._warm.timeout.connect(self.sound.warm)
            self._warm.start()
        self.position_changed.connect(self._tell)
        self._follow()

    def close(self) -> None:
        for p in self.peers:
            if p is not self:
                p.close()
        super().close()

    def _source_colors(self, on: bool) -> None:
        """Show the pictures without effects and grades while a colour is taken from them."""
        if on and self._before_pick is None:
            self._before_pick, self.bypass = self.bypass, "all"
        elif not on and self._before_pick is not None:
            self.bypass, self._before_pick = self._before_pick, None

    def _follow(self) -> None:
        self._source_colors(False)
        self.set_scene(self.session.project, self.session.timeline_id)

    def _tell(self, frame: int) -> None:
        self._moving = True
        try:
            self.session.set_playhead(frame)
        finally:
            self._moving = False

    def _playhead(self, frame: int) -> None:
        if not self._moving and frame != self.position:
            self.seek(frame)
