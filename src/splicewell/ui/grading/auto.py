"""Work that measures pictures and then sets the grade by itself: balancing, matching one shot to
another, following a shape, and carrying a grade to and from files.

Each runs as a job at the foot of the window, on a snapshot of the project, and ends in one undo step.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog

from ...color import bake, cdl, lut
from ...color import match as matching
from ...color import track as tracking
from ...effects import registry
from ...engine.cpu import run_grade
from ...engine.plan import grade_plan
from ...model.params import Animated, evaluate
from ...model.timecode import format_tc, parse_tc
from ...model.types import Clip, replace_clip
from . import graph, lookfile
from .target import ORDER, GradeTarget, base_picture

PRIMARIES, SHAPE = "color.primaries", "matte.shape"
PATH = ("center", "width", "height", "rotation")
FOLLOW_WIDTH = 960  # pixels across the pictures a shape is followed on
CUBES = {"33 points a side (*.cube)": 33, "65 points a side (*.cube)": 65, "17 points a side (*.cube)": 17}
CDL_FILES = "Colour decision lists (*.cdl *.ccc *.cc)"


@dataclass(frozen=True)
class Reference:
    name: str
    picture: np.ndarray


class AutoTools(QObject):
    changed = Signal()  # a track began, moved on or ended, or there is a new reference

    def __init__(self, target: GradeTarget):
        super().__init__(target)
        self.target, self.session, self.services = target, target.session, target.services
        self.reference: Reference | None = None
        self.tracking = None  # the job that follows a shape now
        self.follow = {"size": True, "turn": True}

    # ---- pictures, made in a worker
    def _source(self) -> Callable[[], tuple]:
        """A job for the ungraded picture of what is graded now, and the context to grade it in."""
        s, clip, media = self.session, self.target.clip, self.services.media
        project, tid, frame = s.project, s.timeline_id, s.playhead
        return lambda: base_picture(media, project, tid, clip, frame)

    def _before_primaries(self) -> Callable[[], np.ndarray]:
        """The picture as the wheels of the current node receive it."""
        t, src = self.target, self._source()
        early = tuple(e for e in t.node.effects if e.type in ORDER[: ORDER.index(PRIMARIES)])
        n = replace(t.node, effects=early, matte=(), enabled=True, opacity=1.0)
        upto = graph.upto(t.shown, n.id)
        nodes = grade_plan(replace(upto, enabled=True, nodes=tuple(n if x.id == n.id else x for x in upto.nodes)), t.frame)

        def job() -> np.ndarray:
            img, ctx = src()
            return run_grade(img, nodes, ctx)

        return job

    def _graded(self, clip: Clip | None, frame: int) -> Callable[[], np.ndarray]:
        """The finished picture of one clip, or of the whole timeline, at a timeline frame."""
        s, media = self.session, self.services.media
        project, tid = s.project, s.timeline_id
        grade = clip.grade if clip else s.timeline.grade
        nodes = grade_plan(grade, frame - (clip.start if clip else 0))

        def job() -> np.ndarray:
            img, ctx = base_picture(media, project, tid, clip, frame)
            if img is None:
                raise ValueError(f"{clip.name if clip else 'The timeline'} has no picture to match to.")
            return run_grade(img, nodes, ctx)

        return job

    # ---- setting the wheels
    def _set_wheels(self, title: str, label: str, work: Callable[[np.ndarray], dict], clean: bool = False) -> None:
        """Measure the picture and put the answer on the wheels of the node that was current then."""
        t = self.target
        if not t.editable:
            return
        s, get = self.session, self._before_primaries()
        here = (s.timeline_id, t.level, t.clip.id if t.clip else "", t.node.id, s.playhead)

        def done(values: dict) -> None:
            if (s.timeline_id, t.level, t.clip.id if t.clip else "", t.node.id, s.playhead) != here:
                s.status.emit("Left the grade alone, because something else was picked meanwhile")
            elif not values:
                s.status.emit(f"{label}: there is nothing to change on this picture")
            else:
                if clean:
                    values = registry.get(PRIMARIES).defaults() | values
                t.set(PRIMARIES, values, label)
                s.end_merge()
                s.status.emit(f"{label}: done. The wheels show the values, and you can change them")

        self.services.jobs.run(title, lambda _job: work(get()), done, own_thread=True)

    def balance(self) -> None:
        self._set_wheels("Balancing the colours", "Auto balance", matching.auto_balance)

    def levels(self) -> None:
        self._set_wheels("Setting the levels", "Auto levels", matching.auto_levels)

    def color(self) -> None:
        self._set_wheels("Balancing the colours", "Auto colour", matching.auto_color)

    def match_to(self, name: str, reference: Callable[[], np.ndarray]) -> None:
        self._set_wheels(f"Matching to {name}", f"Match to {name}", lambda img: matching.match(img, reference()), clean=True)

    def match_neighbour(self, way: int) -> None:
        c = self.target.neighbour(way)
        if c is not None:
            self.match_to(c.name, self._graded(c, c.start + c.duration // 2))

    def match_still(self, name: str, image: str) -> None:
        """Match to the picture kept with a saved look."""
        self.match_to(name, lambda: lookfile.as_array(lookfile.picture_from(image)))

    def keep_reference(self) -> None:
        """Remember how this shot looks now, to match others to it."""
        t = self.target
        if not t.active:
            return
        name = f"{t.clip.name if t.clip else self.session.timeline.name} at {self.timecode(self.session.playhead)}"

        def done(img) -> None:
            self.reference = Reference(name, img)
            self.target.refresh_commands()
            self.changed.emit()
            self.session.status.emit(f"The reference is now {name}")

        self.services.jobs.run("Keeping the reference", lambda _j, get=self._graded(t.clip, self.session.playhead): get(), done, quiet=True, own_thread=True)

    def match_reference(self) -> None:
        if self.reference is not None:
            self.match_to("the reference", lambda r=self.reference: r.picture)

    def timecode(self, frame: int) -> str:
        tl = self.session.timeline
        return format_tc(parse_tc(tl.start_timecode, tl.fps, tl.drop_frame) + frame, tl.fps, tl.drop_frame)

    # ---- following a shape
    def track(self, way: str) -> None:
        """Follow the picked shape "forward", "back" or "both" ways from the playhead to the clip's ends."""
        t, s = self.target, self.session
        shape, clip, tl = t.shape, t.clip, s.timeline
        if shape is None or self.tracking is not None or not t.editable:
            return
        here, end = t.frame, clip.duration if clip else tl.duration
        if not 0 <= here < end:
            s.status.emit("Put the playhead on the clip first")
            return
        runs = [r for r in ((range(here, end) if way != "back" else None), (range(here, -1, -1) if way != "forward" else None)) if r and len(r) > 1]
        if not runs:
            s.status.emit("There are no frames that way to follow the shape over")
            return
        start = {k: evaluate(v, here) for k, v in shape.params.items()}
        get, size, turn = self._pictures(clip), self.follow["size"], self.follow["turn"]
        total = sum(len(r) - 1 for r in runs)
        where = (s.timeline_id, clip.id if clip else "", t.node.id, shape.id)
        at = clip.start if clip else 0

        def work(job):
            keys, notes, done = {}, [], 0
            for frames in runs:
                def on(n: int, before: int = done) -> bool:
                    job.report((before + n) / total)
                    return not job.cancelled

                got, info = tracking.track_shape(get, frames, start, turn, size, on)
                done += len(frames) - 1
                for k, v in got.items():
                    keys[k] = tracking.merge_keys(keys[k], v) if k in keys else v
                if info.lost_at == here:
                    return {}, [], info.message
                if info.lost_at is not None:
                    notes.append(self.timecode(at + info.lost_at))
                if job.cancelled:
                    break
            return keys, notes, ""

        def finished(out) -> None:
            self._track_over()
            keys, notes, trouble = out
            if trouble:
                self.services.notify(trouble, "warn")
                return
            self._write_keys(where, keys, "Track shape")
            if notes:
                self.services.notify(f"Lost the shape at {' and '.join(notes)}. Go there, put it right by hand, and track on from there.", "info")
            else:
                s.status.emit("The shape follows the picture now")

        def failed(message: str) -> None:
            self._track_over()
            self.services.notify(message, "warn")

        job = self.tracking = self.services.jobs.run("Following the shape", work, finished, failed, own_thread=True)
        job.cancelled_.connect(self._track_over)
        job.changed.connect(self.changed)
        self.changed.emit()

    def _pictures(self, clip: Clip | None) -> Callable[[int], np.ndarray]:
        """The pictures a shape is followed on, by frames from the clip's start: what the grade receives."""
        s, media = self.session, self.services.media
        project, tl = s.project, s.timeline
        if clip is not None and clip.kind == "media" and not any(e.enabled for e in clip.effects):
            return tracking.clip_pictures(project, tl, clip, media)
        at = clip.start if clip else 0

        def get(frame: int) -> np.ndarray:
            img = base_picture(media, project, tl.id, clip, at + frame, FOLLOW_WIDTH)[0]
            if img is None:
                raise ValueError(f"{clip.name if clip else tl.name} could not be read.")
            return img

        return get

    def _track_over(self) -> None:
        self.tracking = None
        self.changed.emit()

    def stop(self) -> None:
        if self.tracking is not None:
            self.tracking.cancel()

    def _write_keys(self, where: tuple[str, str, str, str], keys: dict[str, Animated], label: str) -> None:
        """Put keys on the shape they were made for, whatever is selected by now."""
        tid, cid, nid, iid = where

        def on_grade(g):
            def on_shape(e):
                old = registry.get(SHAPE).defaults() | e.params
                return replace(e, params=e.params | {k: tracking.merge_keys(old[k], v) for k, v in keys.items()})

            return replace(g, nodes=tuple(replace(n, matte=tuple(on_shape(e) if e.id == iid else e for e in n.matte)) if n.id == nid else n for n in g.nodes))

        def go(p):
            tl = p.timeline(tid)
            if tl is None:
                return p
            if not cid:
                return p.with_timeline(replace(tl, grade=on_grade(tl.grade)))
            found = tl.find_clip(cid)
            return p if found is None or found[0].locked else p.with_timeline(replace_clip(tl, replace(found[1], grade=on_grade(found[1].grade))))

        self.session.apply(label, go)
        self.session.end_merge()

    @property
    def has_path(self) -> bool:
        s = self.target.shape
        return s is not None and any(isinstance(s.params.get(k), Animated) for k in PATH)

    def smooth(self) -> None:
        """Take small shakes out of the picked shape's path."""
        self._path("Smooth path", lambda v: tracking.smooth_keys(v, 2.0))

    def clear_path(self) -> None:
        f = self.target.frame
        self._path("Clear path", lambda v: evaluate(v, f))

    def _path(self, label: str, fn) -> None:
        t, s = self.target, self.target.shape
        if s is None:
            return
        params = s.params | {k: fn(s.params[k]) for k in PATH if isinstance(s.params.get(k), Animated)}
        t.edit_node(label, lambda n: replace(n, matte=tuple(replace(e, params=params) if e.id == s.id else e for e in n.matte)))

    # ---- files
    def _start_name(self, folder: str, suffix: str) -> str:
        t = self.target
        name = Path(t.clip.name).stem if t.clip else self.session.timeline.name
        return str(Path(self.services.settings.folder(folder)) / ((re.sub(r'[\\/:*?"<>|]+', " ", name).strip() or "Grade") + suffix))

    def export_lut(self) -> None:
        path, kind = QFileDialog.getSaveFileName(QApplication.activeWindow(), "Export grade as a LUT", self._start_name("luts_out", ".cube"), ";;".join(CUBES))
        if path:
            self.write_lut(path if path.lower().endswith(".cube") else path + ".cube", CUBES.get(kind, 33))

    def write_lut(self, path: str, size: int = 33) -> None:
        grade, frame = replace(self.target.shown, enabled=True), self.target.frame

        def work(_job):
            table, left = bake.bake_grade(grade, frame, size, Path(path).stem)
            lut.write_cube(table, path)
            return left

        def done(left: list[str]) -> None:
            self.services.settings.remember_folder("luts_out", path)
            if left:
                self.services.notify(f"Saved {Path(path).name}. A LUT only holds colour changes, so this was left out: {', '.join(left)}.", "info")
            else:
                self.session.status.emit(f"Saved {Path(path).name}")

        self.services.jobs.run(f"Writing {Path(path).name}", work, done, lambda m: self.services.notify(m, "error"))

    def _cdl(self) -> tuple[cdl.Cdl, list[str]]:
        """What the current node does as a colour decision list, and what that can't hold."""
        t = self.target
        on = [e for e in t.node.effects if e.enabled]
        basis = next((e for e in on if e.type in (PRIMARIES, "color.cdl")), None)
        lost = [registry.get(e.type).name.lower() for e in on if e is not basis and registry.get(e.type)]
        if basis is None:
            return cdl.Cdl(), lost
        p = registry.resolve(basis, t.frame)
        c, more = (cdl.Cdl.from_params(p), []) if basis.type == "color.cdl" else cdl.from_primaries(p)
        names = {k: registry.get(PRIMARIES).param(k).label.lower() for k in more}
        return c, [*(names[k] for k in more), *lost, *(["shapes and colour range"] if t.node.matte else [])]

    def export_cdl(self) -> None:
        path, _ = QFileDialog.getSaveFileName(QApplication.activeWindow(), "Export this node as a colour decision list", self._start_name("cdl", ".cdl"), CDL_FILES)
        if path:
            self.write_cdl(path if path.lower().endswith((".cdl", ".ccc", ".cc")) else path + ".cdl")

    def write_cdl(self, path: str) -> None:
        c, lost = self._cdl()
        try:
            cdl.write(path, [replace(c, id=Path(path).stem)])
        except cdl.CdlError as e:
            self.services.notify(str(e), "error")
            return
        self.services.settings.remember_folder("cdl", path)
        if lost:
            self.services.notify(f"Saved {Path(path).name}. A colour decision list has no room for these, so they were left out: {', '.join(lost)}.", "info")
        else:
            self.session.status.emit(f"Saved {Path(path).name}")

    def import_cdl(self) -> None:
        path, _ = QFileDialog.getOpenFileName(QApplication.activeWindow(), "Import a colour decision list", self.services.settings.folder("cdl"), CDL_FILES)
        if not path:
            return
        try:
            items = cdl.read(path)
        except cdl.CdlError as e:
            self.services.notify(str(e), "error")
            return
        self.services.settings.remember_folder("cdl", path)
        pick = items[0]
        if len(items) > 1:
            names = [f"{i + 1}  {c.id or c.description or 'Correction'}" for i, c in enumerate(items)]
            text, ok = QInputDialog.getItem(QApplication.activeWindow(), "Import a colour decision list", f"{Path(path).name} holds {len(items)} corrections. Which one?", names, 0, False)
            if not ok:
                return
            pick = items[names.index(text)]
        self.use_cdl(pick)

    def use_cdl(self, c: cdl.Cdl) -> bool:
        """Put a correction on the current node, in place of one that is there."""
        return self.target.set("color.cdl", c.params(), "Import colour decision list")


def auto_for(target: GradeTarget) -> AutoTools:
    a = getattr(target, "_auto", None)
    if a is None:
        a = target._auto = AutoTools(target)
    return a
