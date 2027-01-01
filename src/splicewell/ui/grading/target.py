"""What the grade page works on: one clip's grade or the whole timeline's, and the node in it.

The four grade panels share one :class:`GradeTarget` through :func:`target_for`. All reads and
edits of effects on the current node go through it, so the panels hold no project data.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

import numpy as np
import shiboken6
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QWidget

from ...effects import registry
from ...effects.registry import ParamDef, RenderContext
from ...engine.cpu import CpuRenderer, run_grade
from ...engine.plan import FramePlan, TransformPlan, TransitionPlan, grade_plan, layer_plan, plan_frame
from ...model.params import Animated, evaluate, remove_key, set_key, set_value
from ...model.types import Clip, EffectInstance, Grade, GradeNode, new_id
from . import graph
from .worker import Worker

# The order in which one node's colour effects run, whatever order they were added in.
ORDER = ("color.space_transform", "color.exposure", "color.primaries", "color.log_wheels", "color.mixer", "color.curves",
         "color.hue_curves", "color.lut")
BASE_WIDTH = 256  # pixels across the small picture that thumbnails and histograms are made from


def _rank(type_id: str) -> int:
    return ORDER.index(type_id) if type_id in ORDER else len(ORDER)


def part_of(type_id: str) -> str:
    return "matte" if type_id.startswith("matte.") else "effects"


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(a - b) < 1e-9
        except TypeError:
            return False
    return a == b


class GradeTarget(QObject):
    changed = Signal()  # the grade, the node, the clip or a value at the playhead may differ: read again
    level_changed = Signal(str)
    base_changed = Signal()  # ``base`` holds a new picture
    shape_changed = Signal(str)  # the shape picked in the list or on the picture

    def __init__(self, session, services):
        super().__init__(session)
        self.session, self.services = session, services
        self.level = "clip"  # "clip" | "timeline"
        self.worker = Worker(self)
        self.base: np.ndarray | None = None  # the ungraded picture, small, float32 RGBA
        self.base_ctx = RenderContext(1, 1)
        self._base_key: Any = None
        self._watchers: list[QWidget] = []
        self._clipboard: Grade | None = None
        self.shape_id = ""
        self._spare = GradeNode(id="first", inputs=("input",))  # stands in until the first change
        self._timer = QTimer(self, singleShot=True, interval=40)
        self._timer.timeout.connect(self._load_base)
        self._soon = QTimer(self, singleShot=True, interval=0)
        self._soon.timeout.connect(self.changed)
        self._commands = QTimer(self, singleShot=True, interval=60)
        self._commands.timeout.connect(services.actions.refresh)
        self.changed.connect(self.refresh_commands)
        self._seen: tuple | None = None
        self._now: tuple[Clip | None, Grade, GradeNode] = (None, Grade(), self._spare)
        self._moving: tuple[Grade | None, bool] = (None, False)
        session.project_changed.connect(self._project)
        session.project_opened.connect(self._all)
        session.timeline_changed.connect(lambda _t: self._all())
        session.selection_changed.connect(self._all)
        session.node_changed.connect(lambda _n: self._soon.start())
        session.playhead_changed.connect(self._playhead)

    def _project(self, old, new) -> None:
        self._all()

    def _playhead(self, _f: int) -> None:
        """Playback moves the playhead for every frame, so read again only when something can differ."""
        old = self._now
        if old[0] is not self.clip or self._has_keys(self.grade):
            self._soon.start()
        if not self._timer.isActive():
            self._timer.start()

    def _has_keys(self, g: Grade) -> bool:
        if self._moving[0] is not g:
            self._moving = (g, any(isinstance(v, Animated) for n in g.nodes for e in (*n.effects, *n.matte) for v in e.params.values()))
        return self._moving[1]

    def refresh_commands(self) -> None:
        """Bring menus and buttons up to date shortly, once for many changes."""
        if not self._commands.isActive():
            self._commands.start()

    def _all(self) -> None:
        self._soon.start()
        if not self._timer.isActive():
            self._timer.start()

    # ---- what is being graded
    def _look(self) -> tuple[Clip | None, Grade, GradeNode]:
        """The clip, the tidy grade and the node. Asked for many times over, so kept until something moves."""
        s = self.session
        seen = (s.project, s.timeline_id, s.playhead, s.selection, s.node_id, self.level)
        old = self._seen
        if old is None or old[0] is not seen[0] or old[1:] != seen[1:]:
            c = self._find_clip()
            g = c.grade if c else s.timeline.grade if s.timeline and self.level == "timeline" else Grade()
            g = graph.tidy(g) if g.nodes else replace(g, nodes=(self._spare,))
            self._now = (c, g, graph.node(g, s.node_id) or g.nodes[-1])
            self._seen = seen
        return self._now

    def _find_clip(self) -> Clip | None:
        if self.level == "timeline":
            return None
        c = self.session.current_clip()
        if c is None:
            return None
        track, _ = self.session.timeline.find_clip(c.id)
        return c if track.kind == "video" else None

    @property
    def clip(self) -> Clip | None:
        """The clip being graded, or None at timeline level or when nothing here has a picture."""
        return self._look()[0]

    def neighbour(self, way: int) -> Clip | None:
        """The next clip with a picture on this clip's track, or on any track when nothing is being graded.
        Titles are passed by, unless one is being graded now."""
        tl, here = self.session.timeline, self.clip
        if tl is None:
            return None
        tracks = [t for t in tl.video_tracks() if here is None or any(c.id == here.id for c in t.clips)]
        at = here.start if here else self.session.playhead
        step = 1 if way > 0 else -1
        words = here is not None and here.kind == "title"
        near = []  # the nearest on each track, which keeps its clips in order
        for t in tracks:
            i = bisect_right(t.clips, at, key=lambda c: c.start) if way > 0 else bisect_left(t.clips, at, key=lambda c: c.start) - 1
            while 0 <= i < len(t.clips) and t.clips[i].kind == "title" and not words:
                i += step
            if 0 <= i < len(t.clips):
                near.append(t.clips[i])
        return (min if way > 0 else max)(near, key=lambda c: c.start, default=None)

    @property
    def active(self) -> bool:
        return self.session.timeline is not None and (self.level == "timeline" or self.clip is not None)

    @property
    def locked(self) -> bool:
        c = self.clip
        return bool(c and self.session.timeline.find_clip(c.id)[0].locked)

    @property
    def editable(self) -> bool:
        return self.active and not self.locked

    @property
    def frame(self) -> int:
        """The playhead in the frames this grade's keys use."""
        c = self.clip
        return self.session.playhead - (c.start if c else 0)

    @property
    def grade(self) -> Grade:
        c = self.clip
        if c is not None:
            return c.grade
        tl = self.session.timeline
        return tl.grade if tl and self.level == "timeline" else Grade()

    @property
    def shown(self) -> Grade:
        """The grade in tidy order, with a stand-in node when it has none yet."""
        return self._look()[1]

    @property
    def node(self) -> GradeNode:
        return self._look()[2]

    @property
    def shapes(self) -> tuple[EffectInstance, ...]:
        return tuple(e for e in self.node.matte if e.type == "matte.shape")

    @property
    def shape(self) -> EffectInstance | None:
        """The picked shape on this node, else its first."""
        s = self.shapes
        return next((e for e in s if e.id == self.shape_id), s[0] if s else None)

    def set_shape(self, iid: str) -> None:
        if iid != self.shape_id:
            self.shape_id = iid
            self.shape_changed.emit(iid)

    def set_level(self, level: str) -> None:
        if level != self.level:
            self.level = level
            self.level_changed.emit(level)
            self._all()

    # ---- edits
    def edit(self, label: str, fn: Callable[[Grade], Grade], merge: str | None = None) -> bool:
        """Change the whole grade with a pure function."""
        if not self.active:
            return False
        if self.locked:
            self.session.status.emit("This track is locked. Unlock it to change the grade.")
            return False

        c = self.clip
        if c is not None:
            def on_clip(x: Clip) -> Clip:
                g = fn(x.grade)
                return x if g is x.grade else replace(x, grade=g)

            return self.session.update_clip(label, c.id, on_clip, merge)

        def on_timeline(tl):
            g = fn(tl.grade)
            return tl if g is tl.grade else replace(tl, grade=g)

        return self.session.edit_timeline(label, on_timeline, merge)

    def edit_node(self, label: str, fn: Callable[[GradeNode], GradeNode], merge: str | None = None) -> bool:
        """Change the current node. A grade with no nodes gets one."""
        made = [""]

        def go(g: Grade) -> Grade:
            if not g.nodes:
                g = replace(g, nodes=(replace(self._spare, id=new_id()),))
            g, nid = graph.ensure_node(g, self.session.node_id)
            n = graph.node(g, nid)
            new = fn(n)
            if new is n or new == n:
                return self.grade
            made[0] = nid
            return replace(g, nodes=tuple(new if x.id == nid else x for x in g.nodes))

        ok = self.edit(label, go, merge)
        if ok:
            self.session.set_node(made[0])
        return ok

    # ---- one effect on the current node. Ids that start with "matte." are looked up among its mattes.
    # ``iid`` names one instance when a node may hold several of a kind, as with shapes.
    def find(self, type_id: str, iid: str = "") -> EffectInstance | None:
        return next((e for e in getattr(self.node, part_of(type_id)) if e.type == type_id and iid in ("", e.id)), None)

    def definition(self, type_id: str, pid: str) -> ParamDef | None:
        d = registry.get(type_id)
        return d.param(pid) if d else None

    def raw(self, type_id: str, pid: str, iid: str = "") -> Any:
        """The stored param, which may be Animated, or its default."""
        e = self.find(type_id, iid)
        if e is not None and pid in e.params:
            return e.params[pid]
        d = self.definition(type_id, pid)
        return d.default if d else None

    def value(self, type_id: str, pid: str, iid: str = "") -> Any:
        return evaluate(self.raw(type_id, pid, iid), self.frame)

    def set(self, type_id: str, values: dict[str, Any], label: str, merge: str | None = None, iid: str = "") -> bool:
        """Set plain values at the playhead. An animated param gets a key, others are replaced."""
        f = self.frame
        return self._params(type_id, label, lambda pid, old: set_value(old, f, values[pid]), values, merge, iid)

    def _params(self, type_id, label, fn, pids: Iterable[str], merge=None, iid="") -> bool:
        d = registry.get(type_id)
        if d is None:
            return False
        defaults, part = d.defaults(), part_of(type_id)
        pids = [p for p in pids if p in defaults]

        def go(n: GradeNode) -> GradeNode:
            items = getattr(n, part)
            e = next((x for x in items if x.type == type_id and iid in ("", x.id)), None)
            if iid and e is None:
                return n
            params = dict(e.params) if e else {}
            for pid in pids:
                v = fn(pid, params.get(pid, defaults[pid]))
                if not isinstance(v, Animated) and _same(v, defaults[pid]):
                    params.pop(pid, None)
                else:
                    params[pid] = v
            if params == (e.params if e else {}):
                return n
            if not params and not iid:  # back at its defaults: it does nothing, so it goes
                items = tuple(x for x in items if x is not e)
            elif e is not None:
                items = tuple(replace(e, params=params) if x is e else x for x in items)
            else:
                items = (*items, EffectInstance(type_id, params))
                if part == "effects":
                    items = tuple(sorted(items, key=lambda x: _rank(x.type)))
            return replace(n, **{part: items})

        return self.edit_node(label, go, merge)

    def reset(self, type_id: str, pids: Iterable[str] | None = None, label: str = "Reset", iid: str = "") -> bool:
        d = registry.get(type_id)
        if d is None:
            return False
        defaults = d.defaults()
        return self._params(type_id, label, lambda pid, _old: defaults[pid], list(defaults) if pids is None else pids, None, iid)

    def differs(self, type_id: str, pids: Iterable[str] | None = None, iid: str = "") -> bool:
        e = self.find(type_id, iid)
        return bool(e and (e.params if pids is None else any(p in e.params for p in pids)))

    def add_effect(self, type_id: str, params: dict[str, Any] | None = None, label: str = "Add effect") -> str:
        """Put a new effect or matte on the current node. Returns its id, or "" when that failed."""
        e = EffectInstance(type_id, dict(params or {}))
        part = part_of(type_id)
        ok = registry.get(type_id) is not None and self.edit_node(label, lambda n: replace(n, **{part: (*getattr(n, part), e)}))
        return e.id if ok else ""

    def remove_effect(self, iid: str, label: str = "Remove effect") -> bool:
        return self.edit_node(label, lambda n: replace(n, effects=tuple(e for e in n.effects if e.id != iid),
                                                       matte=tuple(e for e in n.matte if e.id != iid)))

    def enable_effect(self, iid: str, on: bool) -> bool:
        def go(n: GradeNode) -> GradeNode:
            return replace(n, **{part: tuple(replace(e, enabled=on) if e.id == iid else e for e in getattr(n, part))
                                 for part in ("effects", "matte")})

        return self.edit_node("Turn on" if on else "Turn off", go)

    # ---- keys
    def animated(self, type_id: str, pids: Iterable[str], iid: str = "") -> bool:
        return any(isinstance(self.raw(type_id, p, iid), Animated) for p in pids)

    def has_key(self, type_id: str, pids: Iterable[str], iid: str = "") -> bool:
        f = self.frame
        return any(isinstance(r, Animated) and any(abs(k.frame - f) < 1e-6 for k in r.keys)
                   for r in (self.raw(type_id, p, iid) for p in pids))

    def key_frames(self, type_id: str, pids: Iterable[str], iid: str = "") -> list[float]:
        return sorted({k.frame for p in pids for r in (self.raw(type_id, p, iid),) if isinstance(r, Animated) for k in r.keys})

    def toggle_key(self, type_id: str, pids: Iterable[str], iid: str = "") -> bool:
        pids, f = list(pids), self.frame
        if self.has_key(type_id, pids, iid):
            return self._params(type_id, "Remove key", lambda _p, old: remove_key(old, f), pids, None, iid)
        return self._params(type_id, "Add key", lambda _p, old: set_key(old, f, evaluate(old, f)), pids, None, iid)

    def go_to_key(self, type_id: str, pids: Iterable[str], step: int, iid: str = "") -> None:
        f = self.frame
        keys = self.key_frames(type_id, pids, iid)
        near = [k for k in keys if k > f + 1e-6] if step > 0 else [k for k in keys if k < f - 1e-6]
        if near:
            self.session.set_playhead(round(self.session.playhead + (near[0] if step > 0 else near[-1]) - f))

    # ---- whole grades
    def copy(self) -> None:
        if self.active:
            self._clipboard = self.grade
            self.session.status.emit("Grade copied")

    @property
    def can_paste(self) -> bool:
        return self._clipboard is not None and self.editable

    def paste(self) -> None:
        if self._clipboard is not None:
            self.put(self._clipboard, "Paste grade")

    def put(self, grade: Grade, label: str) -> bool:
        """Swap in a whole grade, with ids of its own."""
        new = graph.fresh(grade)
        ok = self.edit(label, lambda _g: new)
        if ok:
            self.session.set_node(graph.output_id(new))
        return ok

    def put_on_selected(self, grade: Grade, label: str) -> int:
        """Give every selected clip with a picture this grade. Returns how many changed."""
        tl = self.session.timeline
        if tl is None:
            return 0
        ids = [c.id for t in tl.tracks if t.kind == "video" and not t.locked for c in t.clips
               if c.id in self.session.selection and c.grade != grade]
        want = set(ids)

        def go(t):
            tracks = tuple(
                replace(x, clips=tuple(replace(c, grade=graph.fresh(grade)) if c.id in want else c for c in x.clips))
                if any(c.id in want for c in x.clips) else x for x in t.tracks
            )
            return replace(t, tracks=tracks)

        if ids:
            self.session.edit_timeline(label, go)
        return len(ids)

    # ---- the small ungraded picture
    def watch(self, widget: QWidget) -> None:
        """Keep ``base`` up to date while ``widget`` is on screen. Call ``wake`` from its showEvent."""
        self._watchers.append(widget)

    def wake(self) -> None:
        self._timer.start()

    def _load_base(self) -> None:
        self._watchers = [w for w in self._watchers if shiboken6.isValid(w)]
        if not any(w.isVisible() for w in self._watchers):
            return
        player = getattr(self.services, "player", None)
        if getattr(player, "playing", False):
            self._timer.start(500)
            return
        s = self.session
        tl, clip = s.timeline, self.clip
        if not self.active or tl is None:
            self._base_key = None
            if self.base is not None:
                self.base = None
                self.base_changed.emit()
            return
        whole = clip is None or clip.kind == "adjustment"
        if whole:
            key = (tl.id, s.playhead, None if clip is None else clip.id, tl.tracks if clip is None else s.project)
        else:
            key = (tl.id, s.playhead, replace(clip, grade=Grade()), tl.width)
        if key == self._base_key:
            return
        self._base_key = key
        project, frame = s.project, s.playhead
        source = self.services.media
        self.worker.run("base", lambda: base_picture(source, project, tl.id, clip, frame), self._got_base)

    def _got_base(self, out) -> None:
        self.base, self.base_ctx = out
        self.base_changed.emit()

    def node_pictures(self, grade: Grade) -> Callable[[], dict[str, np.ndarray]] | None:
        """A job for the worker: every node's picture by id, or None before there is a base picture."""
        if self.base is None:
            return None
        base, ctx, f = self.base, self.base_ctx, self.frame

        def job() -> dict[str, np.ndarray]:
            done = {"input": base}
            run_grade(base, grade_plan(replace(grade, enabled=True), f), ctx, done)
            for n in grade.nodes:
                done.setdefault(n.id, base)
            return done

        return job

    def graded(self, grade: Grade, frame: float = 0) -> Callable[[], np.ndarray] | None:
        """A job for the worker: the current picture with another grade."""
        if self.base is None:
            return None
        base, ctx = self.base, self.base_ctx
        return lambda: run_grade(base, grade_plan(replace(grade, enabled=True), frame), ctx)


def base_picture(source, project, timeline_id: str, clip: Clip | None, frame: int, width: int = BASE_WIDTH):
    """The picture the grade starts from, ``width`` pixels wide, and the context to run a grade on it."""
    tl = project.timeline(timeline_id)
    w = width
    renderer = CpuRenderer(source)
    if clip is None or clip.kind == "adjustment":
        plan = plan_frame(project, timeline_id, frame, use_proxies=True)
        items = plan.items
        if clip is not None:
            at = next((i for i, x in enumerate(items) if _shows(x, clip.id)), len(items))
            items = items[:at]
        plan = replace(plan, items=items, grade=())
        local, length = (frame - clip.start, clip.duration) if clip else (frame, 1)
    else:
        layer = layer_plan(project, tl, clip, frame, use_proxies=True)
        if layer is None:
            return None, RenderContext(1, 1)
        nw, nh = layer.native if layer.native != (0, 0) else (tl.width, tl.height)
        layer = replace(layer, grade=(), transform=TransformPlan(), opacity=1.0, blend="normal")
        plan = FramePlan(nw, nh, tl.fps, frame, (layer,), (), (0.0, 0.0, 0.0, 0.0))
        local, length = frame - clip.start, clip.duration
    h = max(1, round(w * plan.height / plan.width))
    if h > 2 * w:
        w, h = max(1, round(2 * w * plan.width / plan.height)), 2 * w
    img = renderer.render(plan, w, h)
    ctx = RenderContext(w, h, w / plan.width, local, frame, plan.fps, length)
    return img, ctx


def _shows(item, clip_id: str) -> bool:
    if isinstance(item, TransitionPlan):
        return any(x is not None and x.clip_id == clip_id for x in (item.a, item.b))
    return item.clip_id == clip_id


def target_for(session, services) -> GradeTarget:
    t = getattr(services, "_grade_target", None)
    if t is None or t.session is not session:
        t = services._grade_target = GradeTarget(session, services)
    return t
