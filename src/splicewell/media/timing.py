"""Where a file's time zero is. Picture, sound and waveforms must all use this one answer."""

from __future__ import annotations

from fractions import Fraction

import av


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


def rate_of(container, stream, count: bool = False) -> Fraction | None:
    """Pictures a second as the file says, or as counted when what it says cannot be true.

    Matroska files without a stated rate are given the rate of their clock, 1000, by FFmpeg. Counting reads on,
    so seek before decoding from the same container. ``count`` also checks a believable rate, for importing.
    """
    said = stream.average_rate or stream.base_rate
    if said and said <= 120 and not (count and "matroska" in container.format.name):
        return Fraction(said)
    most = 300 if not said or said > 120 else 90
    times = []
    try:
        for p in container.demux(stream):
            if p.pts is not None and p.size:
                times.append(p.pts)
            if len(times) >= most:
                break
        container.seek(stream.start_time or 0, stream=stream)
    except (av.error.FFmpegError, OSError):
        pass
    # Pictures are stored out of order, so the last few read may have neighbours still to come.
    times = sorted(set(times))[:-4] if len(times) >= most else sorted(set(times))
    if len(times) < 2:
        return Fraction(said) if said else None
    span = (times[-1] - times[0]) * Fraction(stream.time_base)
    counted = (len(times) - 1) / span
    # Times are rounded to the file's clock, so a small difference says nothing against the stated rate.
    return Fraction(said) if said and said <= 120 and abs(counted - said) / said < Fraction(1, 20) else counted
