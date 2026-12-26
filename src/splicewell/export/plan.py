"""Works out what an export will write before any of it is made: sizes, frames, checks and estimates."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np

from ..model.types import Project, Timeline
from ..projectio.store import media_exists
from . import encoders as enc
from .convert import LAYOUTS


class ExportError(Exception):
    """Its text is for the person: what went wrong and what to do."""


class ExportCancelled(Exception):
    pass


@dataclass(frozen=True, slots=True)
class ExportSettings:
    path: str
    container: str = "mp4"
    video_codec: str = "libx264"  # an id in encoders.CODECS, or one encoder's own id. "" for sound only
    audio_codec: str = "aac"  # an id in encoders.SOUND. "" for picture only
    width: int = 0  # 0 is the timeline's own size; one of the two alone keeps the shape
    height: int = 0
    fps: Fraction | None = None  # None is the timeline's rate
    pix_fmt: str = ""  # "" picks one from bit_depth, chroma and alpha
    video_options: dict[str, str] = field(default_factory=dict)  # raw encoder options, over everything else
    video_bitrate: int = 0  # bits a second; 0 goes by quality
    audio_bitrate: int = 0  # 0 is the codec's usual rate
    start: int | None = None  # timeline frames; None uses the whole timeline
    end: int | None = None
    short_side: int = 0  # with no width and height: scale so that the shorter side is this
    fit: str = "fit"  # "fit" adds bars, "fill" cuts the edges, when the shape differs
    bit_depth: int = 8
    chroma: str = "420"
    alpha: bool = False
    full_range: bool = False
    dither: bool = False
    profile: str = ""  # for codecs with profiles, such as "hq"
    hardware: bool = True  # may use a graphics chip when video_codec names a codec and not an encoder
    quality: str = "high"  # encoders.QUALITIES
    level: float | None = None  # exact quality in the encoder's own scale
    speed: str = "balanced"
    keyframe_seconds: float = 0.0  # 0 leaves it to the encoder
    sample_rate: int = 0  # 0 is the timeline's
    channels: int = 2
    loudness: float | None = None  # target in LUFS
    peak: float = -1.0  # highest true peak in dBTP when loudness is set
    subtitles: str = ""  # "" in the picture as on the timeline, "none", "soft" a track in the file, "srt" or "vtt" a file beside it
    title: str = ""
    chapters: bool = False  # from the timeline's markers
    timecode: bool = False
    skip_missing: bool = False  # go on when media files are missing


def timeline_range(tl: Timeline, s: ExportSettings) -> tuple[int, int]:
    return max(0, s.start or 0), tl.duration if s.end is None else s.end


def picked_format(codec: enc.Codec, s: ExportSettings, container: str = "mkv") -> tuple[int, str, bool]:
    """The (bits, chroma, alpha) nearest to the settings that this codec has."""
    for pid, _l, _o, key in codec.profiles:
        if pid == s.profile:
            return key
    if codec.profiles:
        return codec.profiles[min(2, len(codec.profiles) - 1)][3]
    keys = {k for e in codec.encoders for k in e.formats}
    if not enc.keeps_alpha(codec.id, container):
        keys = {k for k in keys if not k[2]}
    order = {"420": 0, "422": 1, "444": 2}
    return min(keys, key=lambda k: (k[2] != s.alpha, abs(k[0] - s.bit_depth), abs(order[k[1]] - order.get(s.chroma, 0)), k))


def output_size(tl: Timeline, s: ExportSettings, sx: int = 2, sy: int = 2) -> tuple[int, int]:
    tw, th = tl.width, tl.height
    if s.width and s.height:
        w, h = s.width, s.height
    elif s.width:
        w, h = s.width, round(s.width * th / tw)
    elif s.height:
        w, h = round(s.height * tw / th), s.height
    elif s.short_side:
        w, h = round(tw * s.short_side / min(tw, th)), round(th * s.short_side / min(tw, th))
    else:
        w, h = tw, th
    return max(sx, w // sx * sx), max(sy, h // sy * sy)


@dataclass(frozen=True, slots=True)
class Framing:
    """How the rendered picture lands in the output: rendered at (rw, rh), then cut or given bars."""

    w: int
    h: int
    rw: int
    rh: int

    def place(self, img: np.ndarray, bars: tuple[float, float, float, float]) -> np.ndarray:
        if (self.rw, self.rh) == (self.w, self.h):
            return img
        x, y = (self.rw - self.w) // 2, (self.rh - self.h) // 2
        img = img[max(0, y) : max(0, y) + self.h, max(0, x) : max(0, x) + self.w]
        if img.shape[:2] == (self.h, self.w):
            return img
        out = np.empty((self.h, self.w, 4), img.dtype)
        out[...] = np.multiply(bars, {"u1": 255, "u2": 65535}.get(img.dtype.str[1:], 1))
        oy, ox = (self.h - img.shape[0]) // 2, (self.w - img.shape[1]) // 2
        out[oy : oy + img.shape[0], ox : ox + img.shape[1]] = img
        return out


def framing(tl: Timeline, w: int, h: int, fit: str) -> Framing:
    tw, th = tl.width, tl.height
    if 0 <= tw - w <= 1 and 0 <= th - h <= 1:
        return Framing(w, h, tw, th)  # an odd size loses one line, better than resampling it all
    if abs(w * th / tw - h) < 1.01 or abs(h * tw / th - w) < 1.01:
        return Framing(w, h, w, h)
    k = (max if fit == "fill" else min)(w / tw, h / th)
    rw, rh = max(1, round(tw * k)), max(1, round(th * k))
    if fit == "fill":
        rw, rh = max(rw, w), max(rh, h)
    else:
        rw, rh = min(rw, w), min(rh, h)
    return Framing(w, h, rw, rh)


@dataclass(frozen=True, slots=True)
class Job:
    """Everything decided. Made by ``prepare``."""

    timeline: Timeline
    settings: ExportSettings
    container: enc.Container
    start: int
    end: int
    fps: Fraction
    frames: tuple[int, ...]  # the timeline frame behind each output frame
    codec: enc.Codec | None = None
    encoder: enc.Encoder | None = None
    key: tuple[int, str, bool] = (8, "420", False)
    pix_fmt: str = ""
    framing: Framing | None = None
    profile_options: dict[str, str] = field(default_factory=dict)
    sound: enc.SoundCodec | None = None
    sample_rate: int = 48000

    @property
    def seconds(self) -> float:
        return float(len(self.frames) / self.fps)


def missing_media(project: Project, tl: Timeline, start: int, end: int, _seen: frozenset[str] = frozenset()) -> list[str]:
    """Paths of files the range needs that are not there, in order, once each."""
    out: list[str] = []
    for t in tl.tracks:
        if t.muted:
            continue
        for c in t.clips:
            if not c.enabled or c.end <= start or c.start >= end:
                continue
            if c.kind == "compound" and c.timeline_id not in _seen:
                inner = project.timeline(c.timeline_id)
                if inner is not None:
                    out += missing_media(project, inner, 0, inner.duration, _seen | {c.timeline_id})
            elif c.kind == "media":
                m = project.media_item(c.media_id)
                if m is None:
                    out.append(c.name)
                elif not media_exists(m.path):
                    out.append(m.path)
    return list(dict.fromkeys(out))


def grades_off(project: Project, tl: Timeline, start: int, end: int, _seen: frozenset[str] = frozenset()) -> list[str]:
    """Names of what has a grade that is turned off and so exports without it. Compounds are looked into."""
    out = [f"the timeline {tl.name}"] if tl.grade.nodes and not tl.grade.enabled else []
    for t in tl.video_tracks():
        if t.muted:
            continue
        for c in t.clips:
            if not c.enabled or c.end <= start or c.start >= end:
                continue
            if c.grade.nodes and not c.grade.enabled:
                out.append(c.name)
            inner = project.timeline(c.timeline_id) if c.kind == "compound" else None
            if inner is not None and inner.id not in _seen:
                out += grades_off(project, inner, 0, inner.duration, _seen | {tl.id, inner.id})
    return out


def prepare(project: Project, timeline_id: str, s: ExportSettings, allow_missing: bool = False) -> Job:
    """Check everything that can be checked now. Raises ExportError (or ValueError for an empty timeline)."""
    tl = project.timeline(timeline_id)
    if tl is None:
        raise ExportError("That timeline is no longer in the project.")
    start, end = timeline_range(tl, s)
    if end <= start:
        raise ValueError("There is nothing on the timeline to export.")
    try:
        cont = enc.container(s.container)
    except KeyError:
        raise ExportError(f"Unknown file format: {s.container}") from None
    fps = Fraction(s.fps or tl.fps)
    codec = encoder = sound = frame = None
    key, pix_fmt, profile = (8, "420", False), "", {}
    if s.video_codec and cont.video:
        try:
            codec, encoder = enc.find(s.video_codec)
        except KeyError:
            raise ExportError(f"Unknown video format: {s.video_codec}") from None
        if codec.id not in cont.video:
            names = ", ".join(enc.CODECS[c].label for c in cont.video)
            raise ExportError(f"{cont.label} files cannot hold {codec.label}. Choose one of: {names}.")
        key = picked_format(codec, s, cont.id)
        profile = next((o for pid, _l, o, _k in codec.profiles if pid == s.profile), None)
        if profile is None:
            profile = codec.profiles[min(2, len(codec.profiles) - 1)][2] if codec.profiles else {}
        if encoder is not None and (key not in encoder.formats or not enc.works(encoder, encoder.formats.get(key, ""))):
            encoder = None
        encoder = encoder or enc.choose(codec, key, s.hardware)
        if encoder is None or key not in encoder.formats:
            raise ExportError(f"This computer has no encoder for {codec.label}. Choose another video format.")
        pix_fmt = s.pix_fmt or encoder.formats[key]
        if pix_fmt not in LAYOUTS:
            raise ExportError(f"Unknown pixel format: {pix_fmt}")
        lay = LAYOUTS[pix_fmt]
        if codec.id == "gif":
            fps = min(fps, Fraction(50))
        w, h = output_size(tl, s, lay.sx, lay.sy)
        if codec.id == "dnxhr" and (w < 256 or h < 120):
            raise ExportError(f"DNxHR needs a picture of at least 256 x 120, not {w} x {h}.")
        if codec.id in ("h264", "hevc", "av1") and (w > 8192 or h > 8192) and encoder.hardware:
            encoder = enc.software(codec) or encoder
            pix_fmt = s.pix_fmt or encoder.formats[key]
        frame = framing(tl, w, h, s.fit)
    if s.audio_codec and cont.sound:
        try:
            sound = enc.find_sound(s.audio_codec)
        except KeyError:
            raise ExportError(f"Unknown sound format: {s.audio_codec}") from None
        if sound.id not in cont.sound:
            names = ", ".join(enc.SOUND[c].label for c in cont.sound)
            raise ExportError(f"{cont.label} files cannot hold {sound.label} sound. Choose one of: {names}.")
        if not enc.present(sound.encoder):
            raise ExportError(f"This computer has no encoder for {sound.label}. Choose another sound format.")
    if codec is None and sound is None:
        raise ExportError("Turn on picture or sound: there is nothing to write.")
    missing = [] if allow_missing or s.skip_missing else missing_media(project, tl, start, end)
    if missing:
        shown = "\n".join(missing[:10]) + (f"\nand {len(missing) - 10} more" if len(missing) > 10 else "")
        raise ExportError(f"{len(missing)} media file{'s are' if len(missing) > 1 else ' is'} missing. Relink or remove:\n{shown}")
    out = os.path.realpath(s.path)
    if any(m.path and os.path.realpath(m.path) == out for m in project.media):
        raise ExportError(f"{os.path.basename(s.path)} is one of the project's own media files. Choose another name.")
    total = max(1, round(Fraction(end - start) / tl.fps * fps))
    ratio = tl.fps / fps
    frames = tuple(min(end - 1, start + i * ratio.numerator // ratio.denominator) for i in range(total))
    rate = s.sample_rate or tl.sample_rate
    if sound is not None and sound.rates and rate not in sound.rates:
        rate = min((r for r in sound.rates if r >= rate), default=max(sound.rates))
    return Job(tl, s, cont, start, end, fps, frames, codec, encoder, key, pix_fmt, frame, dict(profile), sound, rate)


def check_destination(job: Job) -> None:
    folder = os.path.dirname(os.path.abspath(job.settings.path))
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as e:
        raise ExportError(f"Could not make the folder {folder}: {e.strerror}") from e
    if not os.access(folder, os.W_OK):
        raise ExportError(f"You may not write in {folder}. Choose another folder.")
    if os.path.isdir(job.settings.path):
        raise ExportError(f"{job.settings.path} is a folder. Give the file a name.")
    free, need = shutil.disk_usage(folder).free, estimate_bytes(job)
    if free < max(1_000_000, need * 0.5):  # the guess can be twice too high
        raise ExportError(f"The disk is too full: this needs about {size_text(need)} and {size_text(free)} is free.")


def estimate_bytes(job: Job) -> int:
    """A guess before the first frame. The queue corrects it from what is really written."""
    s, bits = job.settings, 0.0
    if job.codec is not None:
        f = job.framing
        bits += s.video_bitrate or enc.video_bits_per_second(job.codec, f.w, f.h, float(job.fps), s.quality, s.profile or "standard", job.key)
    if job.sound is not None:
        a = job.sound
        raw = job.sample_rate * s.channels * a.bits * (0.6 if a.id in ("flac", "alac") else 1)
        bits += (s.audio_bitrate or a.bit_rate) if a.lossy else raw
    return int(bits * job.seconds / 8 * 1.01) + 2000


def size_text(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" or n >= 100 else f"{n:.1f} {unit}"
        n /= 1000
    return ""


def duration_text(seconds: float) -> str:
    s = max(0, round(seconds))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


def split_ranges(tl: Timeline, mode: str) -> list[tuple[str, int, int]]:
    """(name, first frame, end) of each file to write. ``mode``: "all", "marks", "clips" or "sections"."""
    total = tl.duration
    if mode == "marks":
        a, b = tl.in_point or 0, tl.out_point if tl.out_point is not None else total
        return [("", a, min(b, total))] if min(b, total) > a else []
    if mode == "clips":
        tracks = [t for t in tl.video_tracks() if t.clips and not t.muted]
        out, used = [], {}
        for c in (tracks[0].clips if tracks else ()):
            if not c.enabled:
                continue
            n = used[c.name] = used.get(c.name, 0) + 1
            stem = os.path.splitext(c.name)[0] or "Clip"
            out.append((stem if n == 1 else f"{stem} {n}", c.start, c.end))
        return out
    if mode == "sections":
        cuts = sorted({m.frame: m.name for m in reversed(tl.markers) if 0 <= m.frame < total}.items())
        if not cuts or cuts[0][0] > 0:
            cuts.insert(0, (0, ""))
        ends = [f for f, _ in cuts[1:]] + [total]
        return [(name or f"Section {i + 1}", f, e) for i, ((f, name), e) in enumerate(zip(cuts, ends, strict=True)) if e > f]
    return [("", 0, total)] if total else []


def with_range(s: ExportSettings, start: int, end: int, path: str) -> ExportSettings:
    return replace(s, start=start, end=end, path=path)
