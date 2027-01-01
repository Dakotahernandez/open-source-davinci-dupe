"""The project data model.

Everything here is immutable. An edit builds a new object that shares what did not
change, so undo is a list of old projects, the render threads can read a snapshot with
no lock, and ``old is new`` tells you that nothing changed. Treat dict fields as frozen
too: copy, change the copy, ``replace``.

Time: timeline positions are ints in timeline frames. Source positions are Fractions in
seconds, so clips of any frame rate mix without drift.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from math import floor
from typing import Any

from .params import Animated, Param, evaluate


def new_id() -> str:
    return uuid.uuid4().hex[:12]


# ---------------------------------------------------------------- media library


@dataclass(frozen=True, slots=True)
class VideoInfo:
    """``width`` and ``height`` are of the picture as shown: turned upright, with square pixels."""

    width: int
    height: int
    fps: Fraction
    codec: str = ""
    pix_fmt: str = ""
    bit_depth: int = 8
    has_alpha: bool = False
    rotation: int = 0  # degrees clockwise the stored picture is turned by; width and height already count it
    pixel_aspect: Fraction = Fraction(1)
    primaries: str = "bt709"
    transfer: str = "bt709"
    matrix: str = "bt709"
    full_range: bool = False
    nb_frames: int = 0


@dataclass(frozen=True, slots=True)
class AudioInfo:
    sample_rate: int
    channels: int
    codec: str = ""
    layout: str = ""


@dataclass(frozen=True, slots=True)
class MediaItem:
    id: str
    name: str
    path: str  # absolute while loaded; projectio stores it relative as well
    kind: str  # "video" | "audio" | "image" | "sequence"
    duration: Fraction = Fraction(0)  # seconds; 0 for stills
    video: VideoInfo | None = None
    audio: AudioInfo | None = None
    bin_id: str = ""  # "" is the root bin
    proxy_path: str = ""
    start_timecode: str = "00:00:00:00"
    rating: int = 0
    color_tag: str = ""
    keywords: tuple[str, ...] = ()
    file_size: int = 0
    file_mtime: float = 0.0
    mark_in: Fraction | None = None
    mark_out: Fraction | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Bin:
    id: str
    name: str
    parent_id: str = ""


# ---------------------------------------------------------------- effects and grades


@dataclass(frozen=True, slots=True)
class EffectInstance:
    """One use of a registered effect. ``type`` is an id in ``effects.registry``."""

    type: str
    params: dict[str, Param] = field(default_factory=dict)  # only values that differ from defaults
    enabled: bool = True
    id: str = field(default_factory=new_id)


GRADE_INPUT = "input"  # stands for the clip's own picture in GradeNode.inputs


@dataclass(frozen=True, slots=True)
class GradeNode:
    """A grading node: colour effects, limited by an optional matte.

    ``inputs`` names the node ids feeding this one, or ``GRADE_INPUT`` for the clip's own picture.
    Empty means the node before it in the list, and the clip's picture for the first node.
    ``mix`` says how two or more inputs join: "serial" (one input), "parallel" (the changes
    each made to the picture they share, added up) or "layer" (later inputs over earlier ones
    through their mattes).
    """

    id: str = field(default_factory=new_id)
    label: str = ""
    enabled: bool = True
    effects: tuple[EffectInstance, ...] = ()
    matte: tuple[EffectInstance, ...] = ()  # category "matte" effects, multiplied together
    invert_matte: bool = False
    inputs: tuple[str, ...] = ()
    mix: str = "serial"
    opacity: float = 1.0
    x: float = 0.0
    y: float = 0.0


@dataclass(frozen=True, slots=True)
class Grade:
    nodes: tuple[GradeNode, ...] = ()  # in evaluation order; the last node is the output
    enabled: bool = True


# ---------------------------------------------------------------- timeline


@dataclass(frozen=True, slots=True)
class Transform:
    x: Param = 0.0  # offset from centre, in timeline pixels, right is positive
    y: Param = 0.0  # down is positive
    scale_x: Param = 1.0
    scale_y: Param = 1.0
    rotation: Param = 0.0  # degrees clockwise
    anchor_x: Param = 0.0  # pixels from the layer centre
    anchor_y: Param = 0.0
    crop_left: Param = 0.0  # each 0..1 of the source picture
    crop_right: Param = 0.0
    crop_top: Param = 0.0
    crop_bottom: Param = 0.0
    crop_soft: Param = 0.0  # softness in pixels
    flip_h: bool = False
    flip_v: bool = False
    fit: str = "fit"  # "fit" | "fill" | "stretch" | "none"


@dataclass(frozen=True, slots=True)
class ClipAudio:
    gain_db: Param = 0.0
    pan: Param = 0.0  # -1 left .. 1 right
    fade_in: int = 0  # timeline frames
    fade_out: int = 0
    fade_shape: str = "equal_power"  # "linear" | "equal_power" | "s_curve"
    channel_map: str = "auto"  # "auto" | "left" | "right" | "mono" | "swap"
    preserve_pitch: bool = True


@dataclass(frozen=True, slots=True)
class Clip:
    id: str
    kind: str  # "media" | "title" | "generator" | "adjustment" | "compound" | "subtitle"
    name: str
    start: int  # timeline frame of the first frame shown
    duration: int  # timeline frames, >= 1
    media_id: str = ""
    timeline_id: str = ""  # for "compound"
    source_in: Fraction = Fraction(0)  # seconds in the source at the clip's first frame
    speed: Param = 1.0  # 1 is normal, negative plays backwards, Animated gives speed ramps
    enabled: bool = True
    link_id: str = ""  # clips sharing one (picture and its sound) move together
    color_tag: str = ""
    transform: Transform = field(default_factory=Transform)
    opacity: Param = 1.0
    fade_in: int = 0  # picture fade from/to transparent, timeline frames
    fade_out: int = 0
    blend_mode: str = "normal"
    effects: tuple[EffectInstance, ...] = ()
    grade: Grade = field(default_factory=Grade)
    audio: ClipAudio = field(default_factory=ClipAudio)
    generator: EffectInstance | None = None  # for "title" and "generator": what draws the picture
    text: str = ""  # for "subtitle"
    retime_quality: str = "nearest"  # "nearest" | "blend" | "flow"
    markers: tuple[Marker, ...] = ()
    angle: int = 0  # for "compound": 1 and up plays only that track of its kind (multicam), 0 all of them

    @property
    def end(self) -> int:
        """Timeline frame just after the clip."""
        return self.start + self.duration


@dataclass(frozen=True, slots=True)
class Transition:
    """Joins two touching clips (or fades one clip's edge when a side is "").

    It covers timeline frames ``[start, start + duration)`` around the cut.
    """

    id: str
    type: str  # id of an effect in the category "transition"
    clip_a: str  # outgoing clip id, or ""
    clip_b: str  # incoming clip id, or ""
    start: int
    duration: int
    params: dict[str, Param] = field(default_factory=dict)

    @property
    def end(self) -> int:
        return self.start + self.duration


@dataclass(frozen=True, slots=True)
class Track:
    id: str
    kind: str  # "video" | "audio" | "subtitle"
    name: str
    clips: tuple[Clip, ...] = ()  # sorted by start, never overlapping
    transitions: tuple[Transition, ...] = ()
    muted: bool = False  # audio: silent, video: hidden
    solo: bool = False
    locked: bool = False
    sync_lock: bool = True  # follows ripple edits made on other tracks
    height: int = 56
    color_tag: str = ""
    gain_db: Param = 0.0  # keys here are in absolute timeline frames
    pan: Param = 0.0
    effects: tuple[EffectInstance, ...] = ()  # audio effects on audio tracks
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Marker:
    frame: int
    name: str = ""
    note: str = ""
    color: str = "teal"
    duration: int = 0
    id: str = field(default_factory=new_id)


@dataclass(frozen=True, slots=True)
class Timeline:
    id: str
    name: str
    width: int = 1920
    height: int = 1080
    fps: Fraction = Fraction(24)
    sample_rate: int = 48000
    tracks: tuple[Track, ...] = ()  # video tracks bottom to top, then audio, then subtitle
    markers: tuple[Marker, ...] = ()
    start_timecode: str = "01:00:00:00"
    drop_frame: bool = False
    in_point: int | None = None
    out_point: int | None = None  # exclusive
    master_gain_db: Param = 0.0
    master_effects: tuple[EffectInstance, ...] = ()
    grade: Grade = field(default_factory=Grade)  # timeline-wide look
    background: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    @property
    def duration(self) -> int:
        """Frames up to the end of the last clip."""
        return max((t.clips[-1].end for t in self.tracks if t.clips), default=0)

    def video_tracks(self) -> tuple[Track, ...]:
        return tuple(t for t in self.tracks if t.kind == "video")

    def audio_tracks(self) -> tuple[Track, ...]:
        return tuple(t for t in self.tracks if t.kind == "audio")

    def track(self, track_id: str) -> Track | None:
        return next((t for t in self.tracks if t.id == track_id), None)

    def find_clip(self, clip_id: str) -> tuple[Track, Clip] | None:
        for t in self.tracks:
            for c in t.clips:
                if c.id == clip_id:
                    return t, c
        return None


@dataclass(frozen=True, slots=True)
class Still:
    """A saved look with its reference picture, a small JPEG as a data address (data:image/jpeg;base64,...)."""

    id: str
    name: str
    grade: Grade
    image: str = ""


@dataclass(frozen=True, slots=True)
class Project:
    id: str = field(default_factory=new_id)
    name: str = "Untitled"
    media: tuple[MediaItem, ...] = ()
    bins: tuple[Bin, ...] = ()
    timelines: tuple[Timeline, ...] = ()
    stills: tuple[Still, ...] = ()
    settings: dict[str, Any] = field(default_factory=dict)

    def media_item(self, media_id: str) -> MediaItem | None:
        return next((m for m in self.media if m.id == media_id), None)

    def timeline(self, timeline_id: str) -> Timeline | None:
        return next((t for t in self.timelines if t.id == timeline_id), None)

    def with_timeline(self, tl: Timeline) -> Project:
        """Replace the timeline with the same id, or add it."""
        if self.timeline(tl.id) is None:
            return replace(self, timelines=self.timelines + (tl,))
        return replace(self, timelines=tuple(tl if t.id == tl.id else t for t in self.timelines))


# ---------------------------------------------------------------- helpers


def new_timeline(name: str = "Timeline 1", video: int = 2, audio: int = 2, **kw: Any) -> Timeline:
    tracks = tuple(Track(new_id(), "video", f"V{i + 1}") for i in range(video))
    tracks += tuple(Track(new_id(), "audio", f"A{i + 1}") for i in range(audio))
    return Timeline(new_id(), name, tracks=tracks, **kw)


def new_project(name: str = "Untitled", **timeline_kw: Any) -> Project:
    return Project(name=name, timelines=(new_timeline(**timeline_kw),))


def replace_track(tl: Timeline, track: Track) -> Timeline:
    return replace(tl, tracks=tuple(track if t.id == track.id else t for t in tl.tracks))


def replace_clip(tl: Timeline, clip: Clip) -> Timeline:
    """Swap in a clip with the same id, keeping its track sorted."""
    for t in tl.tracks:
        if any(c.id == clip.id for c in t.clips):
            clips = tuple(sorted((clip if c.id == clip.id else c for c in t.clips), key=lambda c: c.start))
            return replace_track(tl, replace(t, clips=clips))
    return tl


@lru_cache(4096)
def _speed_block(speed: Animated, block: int) -> tuple[float, tuple[float, ...]]:
    """Sum of the speeds before the block of 256 frames, and the running sums inside it."""
    before = 0.0
    if block > 0:
        prev, inside = _speed_block(speed, block - 1)
        before = prev + inside[-1]
    acc, sums = 0.0, [0.0]
    for f in range(block * 256, block * 256 + 256):
        acc += evaluate(speed, f)
        sums.append(acc)
    if block < 0:
        after = 0.0 if block == -1 else _speed_block(speed, block + 1)[0]
        before = after - acc
    return before, tuple(sums)


def _speed_sum(speed: Animated, frame: int) -> float:
    """Source frames passed from the clip's start to ``frame``. Remembered, since a ramp is asked for every frame."""
    block = frame // 256
    # Walk up in steps, so that a jump far into a long clip does not nest too deep.
    for b in range(200, block, 200):
        _speed_block(speed, b)
    for b in range(-200, block, -200):
        _speed_block(speed, b)
    before, sums = _speed_block(speed, block)
    return before + sums[frame - block * 256]


def source_time(clip: Clip, frame: float, fps: Fraction) -> Fraction:
    """Source seconds shown at ``frame`` frames after the clip's start.

    ``frame`` may be negative or past the end: transitions read the clip's handles.
    """
    if not isinstance(clip.speed, Animated):
        return clip.source_in + Fraction(frame).limit_denominator(1000000) / fps * Fraction(
            clip.speed
        ).limit_denominator(100000)
    whole = floor(frame)
    acc = _speed_sum(clip.speed, whole)
    acc += (frame - whole) * evaluate(clip.speed, whole)
    return clip.source_in + Fraction(acc).limit_denominator(1000000) / fps
