"""Where a file's time zero is. Picture, sound and waveforms must all use this one answer."""

from __future__ import annotations

from fractions import Fraction


def video_stream(container):
    """The first real moving picture stream, skipping cover art. None when there is none."""
    return next((s for s in container.streams.video if s.codec_context is not None
                 and not s.disposition & (type(s.disposition).attached_pic | type(s.disposition).timed_thumbnails)), None)


def audio_stream(container):
    return next((s for s in container.streams.audio if s.codec_context is not None), None)


def start_of(stream) -> Fraction:
    return Fraction(stream.start_time) * Fraction(stream.time_base) if stream is not None and stream.start_time else Fraction(0)


def time_zero(container) -> Fraction:
    """The container time that the app calls 0 s: the first picture, or the first sound when there is no picture."""
    v = video_stream(container)
    return start_of(v if v is not None else audio_stream(container))
