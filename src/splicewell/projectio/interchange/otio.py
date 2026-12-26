"""OpenTimelineIO JSON (.otio), written straight to its schema.

Each clip also carries Splicewell's own data under ``metadata``, so a timeline comes back here with
its effects, grades and keyframes. Where another program changed the plain OTIO part, that part wins.
"""

from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from ...model.ops_core import Work, clamp_fades
from ...model.params import Animated
from ...model.serialize import from_data, to_data
from ...model.timecode import can_drop, exact_fps, format_tc, parse_tc
from ...model.types import (
    AudioInfo,
    Clip,
    EffectInstance,
    Marker,
    MediaItem,
    Project,
    Timeline,
    Track,
    Transition,
    VideoInfo,
    new_id,
)
from .common import (
    DISSOLVE,
    Imported,
    InterchangeError,
    MediaBook,
    Warnings,
    constant_speed,
    path_to_url,
    start_seconds,
    url_to_path,
)

KEY = "splicewell"
COLORS = {"coral": "RED", "rose": "PINK", "plum": "PURPLE", "blue": "BLUE", "teal": "CYAN", "moss": "GREEN", "amber": "ORANGE", "sand": "YELLOW"}
FROM_COLORS = {v: k for k, v in COLORS.items()} | {"MAGENTA": "plum", "WHITE": "sand", "BLACK": "sand"}
KINDS = {"video": "Video", "audio": "Audio", "subtitle": "Subtitle"}


# ---------------------------------------------------------------- writing


def _rt(value: Fraction | int, rate: Fraction) -> dict:
    v = Fraction(value)
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": float(rate), "value": float(v)}


def _range(start, duration, rate: Fraction) -> dict:
    return {"OTIO_SCHEMA": "TimeRange.1", "start_time": _rt(start, rate), "duration": _rt(duration, rate)}


def _marker(m: Marker, rate: Fraction, base: Fraction = Fraction(0)) -> dict:
    return {"OTIO_SCHEMA": "Marker.2", "name": m.name, "color": COLORS.get(m.color, "CYAN"), "comment": m.note,
            "marked_range": _range(base + m.frame, m.duration, rate), "metadata": {KEY: {"color": m.color}}}


def _object(schema: str, **kw: Any) -> dict:
    return {"OTIO_SCHEMA": schema, "metadata": {}, "name": "", **kw}


def _media(m: MediaItem | None, fps: Fraction) -> dict:
    if m is None:
        return _object("MissingReference.1", available_range=None, available_image_bounds=None)
    rate = m.video.fps if m.video and m.video.fps and m.kind != "image" else fps
    span = None if m.duration <= 0 else _range(start_seconds(m, fps) * rate, m.duration * rate, rate)
    own = to_data(replace(m, meta={}, bin_id=""))
    return _object("ExternalReference.1", name=m.name, target_url=path_to_url(m.path), available_range=span,
                   available_image_bounds=None, metadata={KEY: {"media": own}})


def _clip(project: Project, c: Clip, fps: Fraction, warn: Warnings, depth: int) -> dict:
    v = constant_speed(c, fps, Warnings()) if c.kind in ("media", "compound") else Fraction(1)
    effects = []
    if isinstance(c.speed, Animated):
        warn.add("Other programs will show speed ramps as one average speed.")
    if v == 0:
        effects.append(_object("FreezeFrame.1", effect_name="FreezeFrame", time_scalar=0.0))
    elif v != 1:
        effects.append(_object("LinearTimeWarp.1", effect_name="LinearTimeWarp", time_scalar=float(v)))
    item = project.media_item(c.media_id) if c.kind == "media" else None
    base = start_seconds(item, fps) if item and item.kind != "image" else Fraction(0)
    common = dict(name=c.name, source_range=_range((base + c.source_in) * fps, c.duration, fps), effects=effects, enabled=c.enabled,
                  markers=[_marker(m, fps, (base + c.source_in) * fps) for m in c.markers],
                  metadata={KEY: {"clip": to_data(c)}})
    inner = project.timeline(c.timeline_id) if c.kind == "compound" else None
    if inner is not None and depth < 8:
        common["metadata"][KEY]["timeline"] = to_data(replace(inner, tracks=()))
        return _object("Stack.1", **common, children=[_track(project, inner, t, warn, depth + 1) for t in inner.tracks])
    if c.kind == "media":
        ref = _media(item, fps)
    elif c.generator is not None:
        ref = _object("GeneratorReference.1", available_range=None, available_image_bounds=None, generator_kind=c.generator.type,
                      parameters={k: x for k, x in c.generator.params.items() if isinstance(x, (str, int, float, bool))})
    else:
        ref = _media(None, fps)
    return _object("Clip.2", **common, media_references={"DEFAULT_MEDIA": ref}, active_media_reference_key="DEFAULT_MEDIA")


def _track(project: Project, tl: Timeline, t: Track, warn: Warnings, depth: int = 0) -> dict:
    fps = tl.fps
    kids = []
    into = {x.clip_b: x for x in t.transitions if x.clip_b}
    out_of = {x.clip_a: x for x in t.transitions if x.clip_a and not x.clip_b}

    def transition(x: Transition, cut: int) -> dict:
        return _object("Transition.1", name=x.type, transition_type="SMPTE_Dissolve" if x.type == DISSOLVE else "Custom_Transition",
                       in_offset=_rt(cut - x.start, fps), out_offset=_rt(x.end - cut, fps), metadata={KEY: {"type": x.type, "params": to_data(x.params)}})

    def gap(n: int) -> dict:
        return _object("Gap.1", source_range=_range(0, n, fps), effects=[], markers=[], enabled=True)

    pos = 0
    for c in t.clips:
        if c.start > pos:
            kids.append(gap(c.start - pos))
        if x := into.get(c.id):
            kids.append(transition(x, c.start))
        kids.append(_clip(project, c, fps, warn, depth))
        pos = c.end
        if x := out_of.get(c.id):
            kids.append(transition(x, c.end))
    own = to_data(replace(t, clips=(), transitions=()))
    return _object("Track.1", name=t.name, kind=KINDS.get(t.kind, "Video"), children=kids, source_range=None, effects=[], markers=[],
                   enabled=not t.muted, metadata={KEY: {"track": own}})


def write(project: Project, tl: Timeline) -> tuple[str, list[str]]:
    warn = Warnings()
    drop = tl.drop_frame and can_drop(tl.fps)
    own = to_data(replace(tl, tracks=(), markers=()))
    stack = _object("Stack.1", name="tracks", source_range=None, effects=[], enabled=True, children=[_track(project, tl, t, warn) for t in tl.tracks],
                    markers=[_marker(m, tl.fps) for m in tl.markers])
    doc = _object("Timeline.1", name=tl.name, global_start_time=_rt(parse_tc(tl.start_timecode, tl.fps, drop), tl.fps), tracks=stack,
                  metadata={KEY: {"timeline": own}})
    used = {c.kind for t in tl.tracks for c in t.clips}
    if used & {"adjustment", "title", "generator"}:
        warn.add("Other programs may show titles, generators and adjustment clips as missing media.")
    return json.dumps(doc, indent=1, ensure_ascii=False), list(warn)


# ---------------------------------------------------------------- reading


def _schema(o: Any) -> str:
    return str(o.get("OTIO_SCHEMA", "")).split(".")[0] if isinstance(o, dict) else ""


def _secs(rt: Any, default: Fraction = Fraction(0)) -> Fraction:
    """Seconds from a RationalTime. Rates such as 23.976 are taken for the exact ones."""
    if not isinstance(rt, dict):
        return default
    rate = exact_fps(float(rt.get("rate") or 0) or 24.0)
    return Fraction(float(rt.get("value") or 0)).limit_denominator(1_000_000) / rate


def _own(o: dict) -> dict:
    m = o.get("metadata")
    m = m.get(KEY) if isinstance(m, dict) else None
    return m if isinstance(m, dict) else {}


class _Reader:
    def __init__(self, path: Path | None):
        self.path, self.book, self.warn = path, MediaBook(), Warnings()
        self.inner: dict[str, Timeline] = {}
        self.fps = Fraction(24)

    def frames(self, rt: Any) -> int:
        return round(_secs(rt) * self.fps)

    def timeline(self, o: dict, fps: Fraction | None = None) -> Timeline:
        own = _own(o).get("timeline")
        stack = o.get("tracks") if _schema(o) == "Timeline" else o
        self.fps = fps or self._rate(o, stack)
        base = Timeline(new_id(), o.get("name") or "Timeline", fps=self.fps, start_timecode="00:00:00:00")
        if isinstance(own, dict):
            try:
                base = replace(from_data(Timeline, own), tracks=(), markers=(), name=o.get("name") or base.name)
                self.fps = base.fps
            except Exception:  # noqa: BLE001 - written by a newer version; the plain part still opens
                self.warn.add("Some of Splicewell's own settings in this file could not be read.")
        start = _secs(o.get("global_start_time"), Fraction(-1))
        if start >= 0:
            base = replace(base, start_timecode=format_tc(round(start * self.fps), self.fps, base.drop_frame))
        kids = [k for k in (stack or {}).get("children") or [] if isinstance(k, dict)]
        if any(_schema(k) != "Track" for k in kids):  # loose clips in the stack: each is a layer
            kids = [k if _schema(k) == "Track" else {"OTIO_SCHEMA": "Track.1", "kind": "Video", "children": [k]} for k in kids]
        tracks = [t for k in kids if (t := self.track(k))]
        order = {"video": 0, "audio": 1, "subtitle": 2}
        tracks.sort(key=lambda t: order[t.kind])
        if not any(t.kind == "video" for t in tracks):
            tracks.insert(0, Track(new_id(), "video", "V1"))
        marks = [self.marker(m) for m in (stack or {}).get("markers") or [] if isinstance(m, dict)]
        base = replace(base, tracks=tuple(tracks), markers=tuple(sorted((m for m in marks if m.frame >= 0), key=lambda m: m.frame)))
        w = Work(base)
        w.renumber()
        return w.done()

    def _rate(self, o: dict, stack: dict | None) -> Fraction:
        """The rate the timeline works in: its start time's, else that of the first clip with a length."""
        g = o.get("global_start_time")
        if isinstance(g, dict) and float(g.get("rate") or 0) > 1:
            return exact_fps(float(g["rate"]))
        todo = [stack or {}]
        while todo:
            x = todo.pop(0)
            r = x.get("source_range") if isinstance(x, dict) else None
            if isinstance(r, dict) and _schema(x) in ("Clip", "Gap") and float((r.get("duration") or {}).get("rate") or 0) > 1:
                return exact_fps(float(r["duration"]["rate"]))
            todo += [k for k in (x.get("children") or []) if isinstance(k, dict)]
        self.warn.add("The file does not say its frame rate. It was read at 24.")
        return Fraction(24)

    def marker(self, o: dict, base: int = 0) -> Marker:
        r = o.get("marked_range") or {}
        color = _own(o).get("color") or FROM_COLORS.get(str(o.get("color")), "teal")
        note = o.get("comment") or ""
        return Marker(self.frames(r.get("start_time")) - base, str(o.get("name") or ""), str(note), str(color), max(0, self.frames(r.get("duration"))))

    def track(self, o: dict) -> Track | None:
        kind = {"video": "video", "audio": "audio", "subtitle": "subtitle"}.get(str(o.get("kind") or "Video").lower())
        if kind is None:
            self.warn.add(f"A track of the kind {o.get('kind')} was left out.")
            return None
        t = Track(new_id(), kind, str(o.get("name") or f"{kind[0].upper()}1"), muted=o.get("enabled") is False)
        if isinstance(own := _own(o).get("track"), dict):
            try:
                t = replace(from_data(Track, own), kind=kind, clips=(), transitions=(), muted=o.get("enabled") is False)
            except Exception:  # noqa: BLE001
                self.warn.add("Some of Splicewell's own settings in this file could not be read.")
        clips: list[Clip] = []
        trans: list[Transition] = []
        time, last, wait = Fraction(0), None, None
        for k in o.get("children") or []:
            schema = _schema(k)
            if schema == "Transition":
                wait = k
                if last is not None:  # may be the fade at the end of a run: known when the next item comes
                    trans.append(self.transition(k, last, None))
                continue
            dur = self.length(k)
            f0, f1 = round(time * self.fps), round((time + dur) * self.fps)
            time += dur
            clip = self.clip(k, f0, f1 - f0, kind) if f1 > f0 and schema != "Gap" else None
            if clip is not None:
                clips.append(clip)
                if wait is not None:
                    if last is not None:
                        trans.pop()
                    trans.append(self.transition(wait, last, clip))
            wait, last = None, clip
        t = replace(t, clips=tuple(clips), transitions=tuple(x for x in trans if x.duration > 0))
        return t

    def transition(self, o: dict, a: Clip | None, b: Clip | None) -> Transition:
        own = _own(o)
        if not own.get("type") and o.get("transition_type") != "SMPTE_Dissolve":
            self.warn.add("Transitions of other kinds were read as dissolves.")
        cut = b.start if b else a.end if a else 0
        pre, post = self.frames(o.get("in_offset")) if a else 0, self.frames(o.get("out_offset")) if b else 0
        params = from_data(dict, own.get("params") or {})
        return Transition(new_id(), str(own.get("type") or DISSOLVE), a.id if a else "", b.id if b else "", cut - pre, pre + post, params)

    def length(self, o: dict) -> Fraction:
        r = o.get("source_range")
        if isinstance(r, dict):
            return _secs(r.get("duration"))
        schema = _schema(o)
        if schema == "Stack":
            return max((self.length(k) for k in o.get("children") or []), default=Fraction(0))
        if schema == "Track":
            return sum((self.length(k) for k in o.get("children") or [] if _schema(k) != "Transition"), Fraction(0))
        ref = self.reference(o)
        return _secs((ref.get("available_range") or {}).get("duration"))

    @staticmethod
    def reference(o: dict) -> dict:
        refs = o.get("media_references")
        if isinstance(refs, dict):
            return refs.get(o.get("active_media_reference_key") or "DEFAULT_MEDIA") or next(iter(refs.values()), None) or {}
        return o.get("media_reference") or {}

    def clip(self, o: dict, start: int, n: int, kind: str) -> Clip | None:
        schema = _schema(o)
        name = str(o.get("name") or "")
        begin = _secs((o.get("source_range") or {}).get("start_time")) if o.get("source_range") else None
        speed = Fraction(1)
        for e in o.get("effects") or []:
            if _schema(e) in ("LinearTimeWarp", "FreezeFrame"):
                speed *= Fraction(float(e.get("time_scalar") or 0)).limit_denominator(100000)
            else:
                self.warn.add("Effects from other programs were left out.")
        base = None
        if isinstance(own := _own(o).get("clip"), dict):
            try:
                base = from_data(Clip, own)
            except Exception:  # noqa: BLE001
                self.warn.add("Some of Splicewell's own settings in this file could not be read.")
        c = base or Clip(new_id(), "media", name, start, n)
        zero = Fraction(0)  # where the source's own clock starts
        if schema in ("Stack", "Track"):
            c = self.compound(o, c, base is None)
            if c is None:
                return None
        elif schema == "Clip":
            ref = self.reference(o)
            rs = _schema(ref)
            if rs in ("ExternalReference", "ImageSequenceReference"):
                item = self.media(ref, name, kind)
                if item.kind != "image":
                    zero = start_seconds(item, self.fps)
                c = replace(c, kind="media", media_id=item.id)
            elif base is None or base.kind == "media":
                if rs == "GeneratorReference":
                    kind_id = str(ref.get("generator_kind") or "")
                    known = kind_id.startswith(("title.", "generator."))
                    if not known:
                        self.warn.add("Generators from other programs were read as empty media.")
                    if known:
                        c = replace(c, kind="title" if kind_id.startswith("title.") else "generator", generator=EffectInstance(kind_id, dict(ref.get("parameters") or {})))
                if c.kind == "media" and kind == "subtitle":
                    c = replace(c, kind="subtitle", text=name)
                elif c.kind == "media":
                    self.warn.add("Clips without a media file came in as offline media.")
                    c = replace(c, media_id=self.book.get(name or "Missing media").id)
        else:
            self.warn.add(f"Something of the kind {schema or 'unknown'} was left out.")
            return None
        if c.kind in ("media", "compound"):
            src = c.source_in if begin is None and base else max(Fraction(0), (begin if begin is not None else zero) - zero)
            if base is not None and abs(src - base.source_in) < Fraction(1, 1000):
                src = base.source_in  # the exact fraction behind the rounded number
            old = constant_speed(base, self.fps, Warnings()) if base is not None else None
            c = replace(c, source_in=src, speed=c.speed if old is not None and abs(old - speed) < Fraction(1, 10000) else float(speed))
        marks = c.markers if base is not None and len(base.markers) == len(o.get("markers") or []) else tuple(
            self.marker(m, round((begin or 0) * self.fps)) for m in o.get("markers") or [] if isinstance(m, dict))
        return clamp_fades(replace(c, id=new_id(), name=name or c.name, start=start, duration=n, enabled=o.get("enabled") is not False, markers=marks))

    def media(self, ref: dict, name: str, kind: str) -> MediaItem:
        rng = ref.get("available_range") or {}
        start = rng.get("start_time") if isinstance(rng, dict) else None
        path = url_to_path(str(ref.get("target_url") or ref.get("target_url_base") or ""), self.path)
        own = _own(ref).get("media")
        if isinstance(own, dict):
            try:
                m = from_data(MediaItem, own)
                if path and m.path != path:
                    m = replace(m, path=path)
                if m.path not in self.book.items:
                    self.book.items[m.path] = m
                return self.book.items[m.path]
            except Exception:  # noqa: BLE001
                self.warn.add("Some of Splicewell's own settings in this file could not be read.")
        fps = exact_fps(float((start or {}).get("rate") or 0) or float(self.fps))
        tc = format_tc(round(_secs(start) * fps), fps)
        info = (VideoInfo(1920, 1080, fps), None) if kind == "video" else (None, AudioInfo(48000, 2))
        return self.book.get(str(ref.get("name") or "") or name, path, _secs(rng.get("duration")) if isinstance(rng, dict) else Fraction(0),
                             *info, start_timecode=tc)

    def compound(self, o: dict, c: Clip, foreign: bool) -> Clip | None:
        key = c.timeline_id if not foreign and c.timeline_id else new_id()
        if key not in self.inner:
            fps = self.fps
            own = {**o, "markers": []} if _schema(o) == "Stack" else {"OTIO_SCHEMA": "Stack.1", "children": [o]}
            ours = _own(o).get("timeline")
            tl = self.timeline(own, fps)
            if isinstance(ours, dict):
                marks = from_data(Timeline, {k: ours[k] for k in ("id", "name", "markers") if k in ours}).markers
                tl = replace(tl, markers=marks)
            self.fps = fps
            self.inner[key] = replace(tl, id=key, name=str(o.get("name") or c.name or "Compound clip"))
        return replace(c, kind="compound", timeline_id=key)


def read(data: bytes, path: Path | None = None) -> Imported:
    try:
        o = json.loads(data.decode("utf-8-sig"))
    except (ValueError, RecursionError) as e:
        raise InterchangeError("This is not a readable OpenTimelineIO file.") from e
    r = _Reader(path)
    if _schema(o) == "SerializableCollection":
        roots = [k for k in o.get("children") or [] if _schema(k) == "Timeline"]
    else:
        roots = [o] if _schema(o) in ("Timeline", "Stack", "Track") else []
    if not roots:
        raise InterchangeError("There is no timeline in this OpenTimelineIO file.")
    try:
        tls = [r.timeline(x if _schema(x) != "Track" else {"OTIO_SCHEMA": "Stack.1", "name": x.get("name"), "children": [x]}) for x in roots]
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError) as e:
        raise InterchangeError("This OpenTimelineIO file has parts that cannot be read.") from e
    # A compound clip's picture and sound name the same timeline; ids stay as they are.
    return Imported((*tls, *r.inner.values()), tuple(r.book.items.values()), tuple(r.warn))
