"""Renders frames ahead in worker threads and keeps them in a bounded cache. No Qt in here.

The player hands over a list of wanted frames, most urgent first, whenever the clock moves.
Workers take the first one that is not ready. A new list replaces the old one whole, so a
stale request costs nothing beyond the picture that is already being drawn.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..engine.plan import FramePlan, LayerPlan, TransitionPlan, plan_frame
from ..model.types import Project

log = logging.getLogger(__name__)
Size = tuple[int, int]
Want = tuple[int, Size]


@dataclass(frozen=True, slots=True)
class Scene:
    """A snapshot of what to draw."""

    project: Project
    timeline_id: str
    proxies: bool = False
    bypass: str = ""  # "" | "grade" | "all": leave out grades, or grades and effects
    compare: bool = False  # also draw the ungraded picture, for the split wipe
    alpha: bool = False  # leave the background out and keep transparency, to show it as squares
    view: Callable[[FramePlan], FramePlan] | None = None  # a change for the screen only, such as showing a matte

    def plan(self, frame: int) -> FramePlan:
        p = plan_frame(self.project, self.timeline_id, frame, self.proxies)
        p = without(p, self.bypass) if self.bypass else p
        if self.alpha:
            p = replace(p, background=(0.0, 0.0, 0.0, 0.0))
        return self.view(p) if self.view else p


def without(plan: FramePlan, what: str) -> FramePlan:
    """The plan with no grades ("grade"), or no grades and no effects ("all")."""

    def layer(l: LayerPlan | None) -> LayerPlan | None:
        if l is None:
            return None
        return replace(l, grade=(), effects=() if what == "all" else l.effects, group=without(l.group, what) if l.group else None)

    items = tuple(replace(i, a=layer(i.a), b=layer(i.b)) if isinstance(i, TransitionPlan) else layer(i) for i in plan.items)
    return replace(plan, items=items, grade=())


def render_u8(renderer, plan: FramePlan, w: int, h: int, alpha: bool = False) -> np.ndarray:
    return renderer.render_u8(plan, w, h, alpha=True) if alpha else renderer.render_u8(plan, w, h)


@dataclass(slots=True)
class Picture:
    generation: int
    plan: FramePlan
    image: np.ndarray
    before: np.ndarray | None = None
    complete: bool = True  # False when a file it needs could not be read

    @property
    def nbytes(self) -> int:
        return self.image.nbytes + (self.before.nbytes if self.before is not None else 0)


@dataclass(slots=True)
class Job:
    frame: int
    size: Size
    scene: Scene
    generation: int
    plan: FramePlan | None = None
    seconds: float = 0.0
    complete: bool = True


class FrameStore:
    def __init__(self, renderer: Callable[[], object], on_done: Callable[[Job], None], threads: int = 2,
                 budget: int = 768 * 1024 * 1024, on_error: Callable[[str], None] | None = None):
        self._renderer = renderer
        self._on_done = on_done
        self._on_error = on_error
        self.budget = budget
        self._times: deque[float] = deque(maxlen=7)
        self.scene: Scene | None = None
        self.generation = 0
        self.center = 0
        self._cond = threading.Condition()
        self._pictures: dict[Want, Picture] = {}
        self._bytes = 0
        self._wanted: list[Want] = []
        self._idle: list[Want] = []
        self._busy: dict[Want, int] = {}
        self._closing = False
        self._failed = ""
        self._threads = [threading.Thread(target=self._work, name=f"frames-{i}", daemon=True) for i in range(threads)]
        for t in self._threads:
            t.start()

    @property
    def cost(self) -> float:
        """Usual seconds for one picture. The middle of the last few, so one slow start does not count. 0 when unknown."""
        t = sorted(self._times)
        return t[len(t) // 2] if t else 0.0

    def forget_cost(self) -> None:
        self._times.clear()

    # ---- asked from the UI thread
    def set_scene(self, scene: Scene | None) -> None:
        with self._cond:
            if scene != self.scene or scene is None:
                old, self.scene = self.scene, scene
                self.generation += 1
                if scene is None or old is None or old.timeline_id != scene.timeline_id or old.compare != scene.compare:
                    self._drop_all()

    def refresh(self) -> None:
        """Forget every picture, for when a file on disk or the renderer changed."""
        with self._cond:
            self.generation += 1
            self._drop_all()

    def _drop_all(self) -> None:
        self._pictures.clear()
        self._bytes = 0

    def want(self, wanted: Sequence[Want], idle: Sequence[Want] = (), center: int | None = None) -> None:
        """Replace what to work on: ``wanted`` in order of need, ``idle`` only when nothing else runs."""
        with self._cond:
            if center is not None:
                self.center = center
            self._wanted, self._idle = list(wanted), list(idle)
            self._cond.notify_all()

    def get(self, frame: int, size: Size, stale: bool = False) -> Picture | None:
        """The finished picture, or None. ``stale`` allows one from before the latest edit."""
        with self._cond:
            pic = self._pictures.get((frame, size))
            scene, gen = self.scene, self.generation
        if pic is None or scene is None:
            return None
        if pic.generation != gen and not self._still_true(pic, scene, frame, gen):
            return pic if stale else None
        return pic

    def ready_frames(self, size: Size) -> list[int]:
        with self._cond:
            return sorted(f for (f, s), p in self._pictures.items() if s == size and p.generation == self.generation)

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        for t in self._threads:
            t.join(timeout=10)
        self._threads = []
        with self._cond:
            self._drop_all()

    # ---- the work, one job at a time. Tests call take and finish by hand.
    def take(self) -> Job | None:
        with self._cond:
            return self._take()

    def _take(self) -> Job | None:
        if self.scene is None:
            return None
        for key in self._wanted:
            if self._needs(key):
                return self._start(key)
        if not self._busy:
            room = self.budget - self._bytes
            for key in self._idle:
                if self._needs(key):
                    pic = self._pictures.get(key)
                    if pic is None and room < key[1][0] * key[1][1] * 4:
                        return None
                    return self._start(key)
        return None

    def _needs(self, key: Want) -> bool:
        pic = self._pictures.get(key)
        return (pic is None or pic.generation != self.generation) and self._busy.get(key) != self.generation

    def _start(self, key: Want) -> Job:
        self._busy[key] = self.generation
        return Job(key[0], key[1], self.scene, self.generation)

    def _still_true(self, pic: Picture, scene: Scene, frame: int, gen: int) -> bool:
        """An edit elsewhere on the timeline leaves this frame's plan equal, so keep the picture."""
        try:
            if scene.plan(frame) != pic.plan:
                return False
        except Exception:
            return False
        pic.generation = gen
        return True

    def run(self, job: Job) -> tuple[np.ndarray, np.ndarray | None] | None:
        """Draw the job. None when the picture in store is still right."""
        with self._cond:
            pic = self._pictures.get((job.frame, job.size))
        if pic is not None and self._still_true(pic, job.scene, job.frame, job.generation):
            return None
        w, h = job.size
        t0 = time.perf_counter()
        before = None
        try:
            job.plan = job.scene.plan(job.frame)
            renderer = self._renderer()
            image = render_u8(renderer, job.plan, w, h, job.scene.alpha)
            job.complete = bool(getattr(renderer, "complete", True))
            if job.scene.compare:
                before = render_u8(renderer, without(job.plan, "grade"), w, h, job.scene.alpha)
            self._failed = ""
        except Exception as e:
            if str(e) != self._failed:  # once, not once a frame
                self._failed = str(e)
                log.exception("frame %s could not be drawn", job.frame)
                if self._on_error:
                    self._on_error(f"Frame {job.frame} could not be drawn: {e}")
            image = np.zeros((h, w, 4), np.uint8)
            image[..., 3] = 255
        job.seconds = time.perf_counter() - t0
        return image, before

    def finish(self, job: Job, result: tuple[np.ndarray, np.ndarray | None] | None) -> None:
        key = (job.frame, job.size)
        with self._cond:
            if self._busy.get(key) == job.generation:
                del self._busy[key]
            if result is not None:
                self._times.append(job.seconds)
                old = self._pictures.get(key)
                scene_same = self.scene is not None and self.scene.timeline_id == job.scene.timeline_id and self.scene.compare == job.scene.compare
                if scene_same and (old is None or old.generation <= job.generation):
                    pic = Picture(job.generation, job.plan, *result, job.complete)
                    self._bytes += pic.nbytes - (old.nbytes if old else 0)
                    self._pictures[key] = pic
                    self._trim(key)
        self._on_done(job)

    def _trim(self, keep: Want) -> None:
        if self._bytes <= self.budget:
            return
        wanted = set(self._wanted)
        order = sorted((k for k in self._pictures if k != keep and k not in wanted), key=lambda k: -self._distance(k[0]))
        for k in order:
            self._bytes -= self._pictures.pop(k).nbytes
            if self._bytes <= self.budget:
                return

    def _distance(self, frame: int) -> float:
        d = frame - self.center
        return d if d >= 0 else -2.0 * d  # what lies ahead is needed sooner than what has passed

    def _work(self) -> None:
        while True:
            with self._cond:
                job = None
                while not self._closing and (job := self._take()) is None:
                    self._cond.wait()
                if self._closing:
                    return
            self.finish(job, self.run(job))


def scaled(w: int, h: int, scale: float) -> Size:
    """Preview size, kept even so chroma and halves line up."""
    if scale >= 1:
        return w, h
    return max(2, math.ceil(w * scale / 2) * 2), max(2, math.ceil(h * scale / 2) * 2)
