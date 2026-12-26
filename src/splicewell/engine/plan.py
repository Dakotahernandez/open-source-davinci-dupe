"""Turns a project and a frame number into a FramePlan: what to draw, with plain numbers only.

The planner knows the model and no pixels. The renderers know pixels and no model. Both the
CPU and the GPU renderer take the same plan, and so do the preview and the export.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from fractions import Fraction
from math import floor
from typing import Any

from ..effects import registry
from ..media.sequence import reader_kind
from ..media.tags import read_path
from ..model.params import evaluate
from ..model.types import (
    GRADE_INPUT,
    Clip,
    EffectInstance,
    Grade,
    GradeNode,
    Project,
    Timeline,
    Track,
    source_time,
)


@dataclass(frozen=True, slots=True)
class FxPlan:
    type: str
    params: dict[str, Any]  # plain values


@dataclass(frozen=True, slots=True)
class NodePlan:
    id: str
    effects: tuple[FxPlan, ...]
    matte: tuple[FxPlan, ...]
    invert_matte: bool
    inputs: tuple[str, ...]
    mix: str
    opacity: float
    base: str = GRADE_INPUT  # "parallel": the picture the inputs have in common, a node id or GRADE_INPUT


@dataclass(frozen=True, slots=True)
class TransformPlan:
    x: float = 0.0
    y: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    rotation: float = 0.0
    anchor_x: float = 0.0
    anchor_y: float = 0.0
    crop: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # left right top bottom
    crop_soft: float = 0.0
    flip_h: bool = False
    flip_v: bool = False
    fit: str = "fit"


@dataclass(frozen=True, slots=True)
class LayerPlan:
    clip_id: str
    source: str  # "media" | "generator" | "adjustment" | "group"
    path: str = ""
    media_id: str = ""
    media_kind: str = ""
    time: Fraction = Fraction(0)  # source seconds
    native: tuple[int, int] = (0, 0)  # upright size of the source file's picture
    source_fps: Fraction = Fraction(0)  # of the source file, 0 when it does not matter (stills)
    speed: float = 1.0  # source seconds passing in one timeline second, right here
    opaque: bool = False  # the source file has no transparency
    retime: str = "nearest"  # "nearest" | "blend" | "flow"
    generator: FxPlan | None = None
    group: FramePlan | None = None
    effects: tuple[FxPlan, ...] = ()
    grade: tuple[NodePlan, ...] = ()
    transform: TransformPlan = field(default_factory=TransformPlan)
    opacity: float = 1.0
    blend: str = "normal"
    frame: float = 0.0  # frames since the clip's start
    duration: int = 1
    seed: int = 0


@dataclass(frozen=True, slots=True)
class TransitionPlan:
    type: str
    params: dict[str, Any]
    progress: float
    a: LayerPlan | None
    b: LayerPlan | None
    frame: int = 0  # frames since the transition's start
    duration: int = 1
    seed: int = 0


@dataclass(frozen=True, slots=True)
class FramePlan:
    width: int  # timeline size; a renderer may draw it smaller
    height: int
    fps: Fraction
    frame: int
    items: tuple[LayerPlan | TransitionPlan, ...] = ()  # bottom to top
    grade: tuple[NodePlan, ...] = ()
    background: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    start_timecode: str = "00:00:00:00"
    drop_frame: bool = False


def fx_plans(effects: tuple[EffectInstance, ...], frame: float) -> tuple[FxPlan, ...]:
    out = []
    for e in effects:
        d = registry.get(e.type)
        if not e.enabled or d is None:
            continue
        params = registry.resolve(e, frame)
        if d.identity and d.identity(params):
            continue
        out.append(FxPlan(e.type, params))
    return tuple(out)


def _shared_input(nodes: dict[str, tuple[str, ...]], inputs: tuple[str, ...]) -> str:
    """The last picture every one of ``inputs`` was made from. ``nodes`` maps earlier ids to their inputs."""
    order = [GRADE_INPUT, *nodes]
    common = None
    for i in inputs:
        seen, todo = {GRADE_INPUT}, [i]
        while todo:
            n = todo.pop()
            if n not in seen and n in nodes:
                seen.add(n)
                todo.extend(nodes[n])
        common = seen if common is None else common & seen
    return max(common or {GRADE_INPUT}, key=order.index)


def grade_plan(grade: Grade, frame: float) -> tuple[NodePlan, ...]:
    if not grade.enabled:
        return ()
    nodes: list[NodePlan] = []
    wires: dict[str, tuple[str, ...]] = {}
    for n in grade.nodes:
        inputs = _inputs(n, nodes)
        base = _shared_input(wires, inputs) if n.mix == "parallel" else GRADE_INPUT
        # A switched-off node passes its input on, and at opacity 0 a layer below it shows.
        nodes.append(NodePlan(
            n.id, fx_plans(n.effects, frame) if n.enabled else (), fx_plans(n.matte, frame) if n.enabled else (),
            n.invert_matte, inputs, n.mix, n.opacity if n.enabled else 0.0, base,
        ))
        wires[n.id] = inputs
    return tuple(nodes) if any(n.effects or n.matte or n.mix != "serial" for n in nodes) else ()


def _inputs(n: GradeNode, before: list[NodePlan]) -> tuple[str, ...]:
    return n.inputs or ((before[-1].id,) if before else (GRADE_INPUT,))


def _transform(clip: Clip, f: float) -> TransformPlan:
    t = clip.transform
    ev = evaluate
    return TransformPlan(
        ev(t.x, f), ev(t.y, f), ev(t.scale_x, f), ev(t.scale_y, f), ev(t.rotation, f), ev(t.anchor_x, f),
        ev(t.anchor_y, f), (ev(t.crop_left, f), ev(t.crop_right, f), ev(t.crop_top, f), ev(t.crop_bottom, f)),
        ev(t.crop_soft, f), t.flip_h, t.flip_v, t.fit,
    )


def _seed(id: str) -> int:
    try:
        return int(id[:8], 16)
    except ValueError:
        return 0


def layer_plan(project: Project, tl: Timeline, clip: Clip, frame: int, use_proxies: bool = False, depth: int = 0) -> LayerPlan | None:
    """The layer for ``clip`` at absolute timeline ``frame``, which may lie in its handles."""
    f = frame - clip.start
    opacity = float(evaluate(clip.opacity, f))
    if clip.fade_in and f < clip.fade_in:
        opacity *= max(0.0, (f + 1) / (clip.fade_in + 1))
    if clip.fade_out and f >= clip.duration - clip.fade_out:
        opacity *= max(0.0, (clip.duration - f) / (clip.fade_out + 1))
    common = dict(
        clip_id=clip.id, effects=fx_plans(clip.effects, f), grade=grade_plan(clip.grade, f),
        transform=_transform(clip, f), opacity=opacity, blend=clip.blend_mode, frame=f, duration=clip.duration,
        seed=_seed(clip.id),
    )
    if clip.kind == "adjustment":
        return LayerPlan(source="adjustment", **common)
    if clip.kind in ("title", "generator"):
        if clip.generator is None:
            return None
        return LayerPlan(source="generator", generator=FxPlan(clip.generator.type, registry.resolve(clip.generator, f)), **common)
    if clip.kind == "compound":
        inner = project.timeline(clip.timeline_id)
        if inner is None or depth > 8:
            return None
        t = source_time(clip, f, tl.fps)
        return LayerPlan(source="group", group=plan_frame(project, inner.id, floor(t * inner.fps + Fraction(1, 1000)), use_proxies, depth + 1, clip.angle), **common)
    item = project.media_item(clip.media_id)
    if item is None or item.video is None:
        return None
    path = read_path(item)
    proxy = use_proxies and item.proxy_path and path == item.path  # a proxy was made with the file's own colour tags
    if proxy:
        path = item.proxy_path
    moving = item.kind != "image"
    return LayerPlan(source="media", path=path, media_id=item.id, media_kind="video" if proxy else reader_kind(item),
                     native=(item.video.width, item.video.height), time=source_time(clip, f, tl.fps) if moving else Fraction(0),
                     source_fps=item.video.fps if moving else Fraction(0), speed=float(evaluate(clip.speed, f)),
                     opaque=not item.video.has_alpha, retime=clip.retime_quality if moving else "nearest", **common)


def _track_item(project, tl, track: Track, frame: int, use_proxies: bool, depth: int):
    for tr in track.transitions:
        if tr.start <= frame < tr.end:
            a = next((c for c in track.clips if c.id == tr.clip_a and c.enabled), None)
            b = next((c for c in track.clips if c.id == tr.clip_b and c.enabled), None)
            pa = layer_plan(project, tl, a, frame, use_proxies, depth) if a else None
            pb = layer_plan(project, tl, b, frame, use_proxies, depth) if b else None
            inst = EffectInstance(tr.type, tr.params)
            if pa is None and pb is None:
                return None
            f = frame - tr.start
            return TransitionPlan(tr.type, registry.resolve(inst, f), (f + 1) / (tr.duration + 1), pa, pb, f, tr.duration, _seed(tr.id))
    i = bisect_right(track.clips, frame, key=lambda c: c.start) - 1
    if i < 0 or frame >= track.clips[i].end or not track.clips[i].enabled:
        return None
    return layer_plan(project, tl, track.clips[i], frame, use_proxies, depth)


def _subtitles(tl: Timeline, frame: int) -> list[LayerPlan]:
    """What the subtitle tracks draw, over everything else. Track.meta: "style" holds params of
    title.subtitle, and "burn_in" False keeps a track for files only.

    Tracks that look alike share one block of text, so two people speaking at once do not overprint.
    """
    d = registry.get("title.subtitle")
    blocks: list[tuple[dict[str, Any], Clip, list[str]]] = []
    for t in tl.tracks:
        if t.kind != "subtitle" or t.muted or not t.meta.get("burn_in", True) or d is None:
            continue
        clip = next((c for c in t.clips if c.start <= frame < c.end), None)
        if clip is None or not clip.enabled or not clip.text.strip():
            continue
        style = {k: evaluate(v, frame) for k, v in t.meta.get("style", {}).items() if d.param(k)}
        for other, _c, words in blocks:
            if other == style:
                words.append(clip.text.strip())
                break
        else:
            blocks.append((style, clip, [clip.text.strip()]))
    return [LayerPlan(c.id, "generator", generator=FxPlan(d.id, d.defaults() | style | {"text": "\n".join(words)}),
                      frame=frame - c.start, duration=c.duration) for style, c, words in blocks]


def plan_frame(project: Project, timeline_id: str, frame: int, use_proxies: bool = False, depth: int = 0, angle: int = 0) -> FramePlan:
    """``angle`` 1 and up draws only that video track, for a multicam clip."""
    tl = project.timeline(timeline_id)
    if tl is None:
        raise KeyError(timeline_id)
    tracks = tl.video_tracks()
    if angle:
        tracks = tracks[angle - 1:angle]
    solo = any(t.solo for t in tracks)
    items = []
    for t in tracks:
        if t.muted or (solo and not t.solo):
            continue
        item = _track_item(project, tl, t, frame, use_proxies, depth)
        if item is not None:
            items.append(item)
    items += _subtitles(tl, frame)
    bg = tl.background if depth == 0 else (0.0, 0.0, 0.0, 0.0)
    return FramePlan(tl.width, tl.height, tl.fps, frame, tuple(items), grade_plan(tl.grade, frame), bg,
                     tl.start_timecode, tl.drop_frame)


__all__ = ["FramePlan", "FxPlan", "LayerPlan", "NodePlan", "TransformPlan", "TransitionPlan", "plan_frame", "layer_plan",
           "grade_plan", "fx_plans"]
