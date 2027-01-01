"""Reads what a media file holds. Decodes one picture, to be sure that it can and to see its real format."""

from __future__ import annotations

import os
import re
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import av

from ..model.types import AudioInfo, MediaItem, VideoInfo, new_id
from .convert import (
    MATRIX_NAMES,
    PRIMARIES_NAMES,
    TRANSFER_NAMES,
    Converter,
    Orientation,
    frame_turns,
    guess_matrix,
    is_rgb,
)
from .reader import VideoReader, load_still
from .sequence import DEFAULT_RATE, IMAGE_SUFFIXES, sequence_files, split_number
from .timing import audio_stream, rate_of, start_of, time_zero, video_stream

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mxf", ".mts", ".m2ts", ".ts", ".mpg", ".mpeg", ".wmv", ".flv",
                  ".gif", ".3gp", ".ogv", ".vob", ".dv"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".aif", ".aiff", ".wma", ".ac3", ".caf"}
MEDIA_SUFFIXES = VIDEO_SUFFIXES | AUDIO_SUFFIXES | IMAGE_SUFFIXES
RATES = [Fraction(n * 1000, 1001) for n in (24, 30, 48, 60, 120)] + [Fraction(n) for n in (10, 12, 15, 24, 25, 30, 48, 50, 60, 90, 100, 120, 240)]
_TIMECODE = re.compile(r"^\d\d:\d\d:\d\d[:;.]\d\d$")


def tidy_rate(average: Fraction | None, base: Fraction | None) -> tuple[Fraction, bool]:
    """The rate to call the file, and whether its frames are unevenly spaced (phones and screen recorders)."""
    avg = Fraction(average or base or 24)
    if avg <= 0 or avg > 1000:
        avg = Fraction(24)
    near = min(RATES, key=lambda r: abs(r - avg))
    if abs(near - avg) / near < Fraction(1, 2500):
        uneven = bool(base) and abs(Fraction(base) - avg) / avg > Fraction(1, 200) and abs(Fraction(base) / avg - round(Fraction(base) / avg)) > Fraction(1, 100)
        return near, uneven
    if base and Fraction(base) in RATES and abs(Fraction(base) - avg) / avg < Fraction(3, 100):
        return Fraction(base), True
    if abs(near - avg) / near < Fraction(3, 100):
        return near, True
    exact = avg.limit_denominator(1001)
    return exact, bool(base) and abs(Fraction(base) - avg) / avg > Fraction(1, 200)


def _picture_info(frame: av.VideoFrame, orientation: Orientation, codec: str, fps: Fraction, frames: int) -> VideoInfo:
    fmt = frame.format
    w, h = orientation.size(frame.width, frame.height)
    rgb = is_rgb(fmt.name)
    matrix = 0 if rgb else guess_matrix(frame.colorspace, frame.width, frame.height, codec)
    return VideoInfo(
        w, h, fps, codec, fmt.name, max((c.bits for c in fmt.components), default=8),
        any(c.is_alpha for c in fmt.components) or fmt.name == "pal8", orientation.turns * 90, orientation.pixel_aspect,
        PRIMARIES_NAMES.get(frame.color_primaries, "bt709"),
        TRANSFER_NAMES.get(frame.color_trc, "bt709"), MATRIX_NAMES[matrix],
        rgb or frame.color_range == 2 or fmt.name.startswith("yuvj"), frames,
    )


def _video_length(c, v) -> Fraction:
    """Seconds from the first picture to the end of the last."""
    if c.format.name.startswith("mov") and v.duration:
        return Fraction(v.duration) * Fraction(v.time_base)
    # Other containers give a rounded length, or one that counts from zero or belongs to the sound. Look at the last packets.
    tb, start = Fraction(v.time_base), start_of(v)
    total = Fraction(c.duration, av.time_base) if c.duration else Fraction(0)
    step = 1 / (rate_of(c, v) or Fraction(24))
    for back in (3, 30, None):
        try:
            c.seek(v.start_time or 0 if back is None else max(int((start + total - back) / tb), v.start_time or 0), stream=v)
            end = max((Fraction(p.pts + (p.duration or 0)) * tb if p.duration else Fraction(p.pts) * tb + step
                       for p in c.demux(v) if p.pts is not None and p.size), default=None)
        except av.error.FFmpegError:
            break
        if end is not None and end > start:
            return end - start
    if not v.duration and not total:  # a bare stream with no times in it
        with av.open(c.name) as again:
            return sum(1 for p in again.demux(video_stream(again)) if p.size) * step
    return Fraction(v.duration) * tb if v.duration else total


def _timecode(c) -> str:
    for meta in (c.metadata, *(s.metadata for s in c.streams)):
        for k in ("timecode", "TIMECODE"):
            if _TIMECODE.match(meta.get(k, "")):
                return meta[k]
    return "00:00:00:00"


def _reason(e: Exception, name: str, size: int) -> str:
    if size == 0:
        return f"{name} is empty. The copy may not have finished."
    if isinstance(e, PermissionError):
        return f"You do not have permission to open {name}."
    text = str(e).lower()
    if "moov" in text or isinstance(e, av.error.InvalidDataError):
        return f"{name} is damaged or is not a media file."
    if isinstance(e, av.error.DecoderNotFoundError):
        return f"{name} uses a format that Splicewell cannot decode."
    return f"{name} could not be read ({getattr(e, 'strerror', None) or e})."


def probe(path: str | Path) -> MediaItem:
    """A new MediaItem for ``path``. Raises ValueError with a reason that can be shown as it is."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise ValueError(f"{p.name} was not found in {p.parent}.")
    st = p.stat()
    try:
        item = _probe_image(p) if p.suffix.lower() in IMAGE_SUFFIXES else _probe_stream(p)
    except (av.error.FFmpegError, OSError) as e:
        raise ValueError(_reason(e, p.name, st.st_size)) from e
    return replace(item, file_size=st.st_size, file_mtime=st.st_mtime)


def _probe_image(p: Path) -> MediaItem:
    try:
        frame, look = load_still(os.fspath(p))
    except ValueError as e:
        raise ValueError(f"{p.name} is damaged or is not a picture.") from e
    info = _picture_info(frame, look[0], look[1], Fraction(24), 1)
    if info.has_alpha:  # many PNGs carry an alpha channel that is all solid
        a = Converter(*look)(frame, (256, 256))[..., 3]
        info = replace(info, has_alpha=bool(a.min() < (255 if a.dtype.itemsize == 1 else 65535)))
    return MediaItem(new_id(), p.name, os.fspath(p), "image", Fraction(0), info)


def _probe_stream(p: Path) -> MediaItem:
    name = p.name
    with av.open(os.fspath(p)) as c:
        v, a = video_stream(c), audio_stream(c)
        unknown = [s for s in c.streams if s.type in ("video", "audio") and s.codec_context is None]
        if v is None and a is None:
            if unknown:
                raise ValueError(f"{name} uses a format that Splicewell cannot decode.")
            raise ValueError(f"{name} has no picture or sound in it.")
        meta = {}
        for key, names in {"created": ("creation_time", "com.apple.quicktime.creationdate"),
                           "camera": ("com.apple.quicktime.model", "model")}.items():
            found = next((c.metadata[n] for n in names if c.metadata.get(n)), None)
            if found:
                meta[key] = found
        timecode = _timecode(c)
        ai = None
        if a is not None:
            cc = a.codec_context
            ai = AudioInfo(cc.sample_rate, cc.channels, cc.name, cc.layout.name)
            tracks = len(c.streams.audio)
            if tracks > 1:
                meta["audio_streams"] = tracks
        vi, duration = None, Fraction(0)
        if v is not None:
            fps, uneven = tidy_rate(rate_of(c, v, count=True), v.base_rate)
            if uneven:
                meta["variable_rate"] = True
            duration = _video_length(c, v)
            count, sar = v.frames, v.sample_aspect_ratio
        else:
            duration = Fraction(a.duration) * Fraction(a.time_base) if a.duration else (
                Fraction(c.duration, av.time_base) - (time_zero(c) if "matroska" in c.format.name else 0) if c.duration else Fraction(0))
    if v is not None:
        r = VideoReader(os.fspath(p))
        try:
            got = r.locate(Fraction(0))
            if got is not None:
                turns, mirror = frame_turns(got[0])
                o = Orientation(turns, mirror, Fraction(sar) if sar else Fraction(1))
                vi = _picture_info(got[0], o, r.ctx.name, fps, count or max(1, round(duration * fps)))
        finally:
            r.close()
        if vi is None and ai is None:
            raise ValueError(f"{name} holds a picture stream, but no picture could be decoded from it.")
    if vi is not None and vi.nb_frames == 1 and ai is None:  # a one-picture GIF or MP4
        return MediaItem(new_id(), name, os.fspath(p), "image", Fraction(0), vi, meta=meta)
    return MediaItem(new_id(), name, os.fspath(p), "video" if vi else "audio", duration, vi, ai, start_timecode=timecode, meta=meta)


def probe_sequence(first: str | Path, fps: Fraction = DEFAULT_RATE) -> MediaItem:
    """Numbered pictures from ``first`` on, as one item. A missing number holds the picture before it."""
    one = probe(first)
    lo, hi, files = sequence_files(one.path)
    if len(files) < 2 or one.video is None:
        return one
    prefix, _n, width, suffix = split_number(one.name)
    n = hi - lo + 1
    meta = dict(one.meta)
    if len(files) < n:
        meta["missing_frames"] = n - len(files)
    return replace(one, name=f"{prefix}[{lo:0{width}d}-{hi:0{width}d}]{suffix}", kind="sequence", duration=n / Fraction(fps),
                   video=replace(one.video, fps=Fraction(fps), nb_frames=n), meta=meta)
