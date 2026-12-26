"""Reads what a media file holds, without decoding all of it."""

from __future__ import annotations

import os
from fractions import Fraction
from pathlib import Path

import av

from ..model.types import AudioInfo, MediaItem, VideoInfo, new_id

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".exr", ".dpx", ".tga"}


def probe(path: str | Path) -> MediaItem:
    """A new MediaItem for ``path``. Raises ValueError with a readable reason."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise ValueError(f"File not found: {p}")
    st = p.stat()
    try:
        with av.open(str(p)) as c:
            v = next((s for s in c.streams.video if not s.disposition & 0x400), None)
            a = c.streams.audio[0] if c.streams.audio else None
            image = p.suffix.lower() in IMAGE_SUFFIXES
            dur = Fraction(c.duration, av.time_base) if c.duration else Fraction(0)
            vi = ai = None
            if v is not None:
                fps = v.average_rate or v.base_rate or Fraction(24)
                fmt = v.codec_context.format
                vi = VideoInfo(
                    v.width, v.height, Fraction(fps), v.codec_context.name, fmt.name if fmt else "",
                    max((x.bits for x in fmt.components), default=8) if fmt else 8,
                    any(x.is_alpha for x in fmt.components) if fmt else False, nb_frames=v.frames,
                )
                if v.duration and v.time_base and not image:
                    dur = Fraction(v.duration) * v.time_base
            if a is not None:
                ai = AudioInfo(a.rate, a.channels, a.codec_context.name, a.layout.name)
    except (av.error.FFmpegError, OSError) as e:
        raise ValueError(f"Could not read {p.name}: {e}") from e
    if vi is None and ai is None:
        raise ValueError(f"{p.name} has no picture or sound in it")
    kind = "image" if image and vi else "video" if vi else "audio"
    return MediaItem(new_id(), p.name, os.fspath(p), kind, Fraction(0) if kind == "image" else dur, vi, ai,
                     file_size=st.st_size, file_mtime=st.st_mtime)
