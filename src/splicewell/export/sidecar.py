"""What goes along with picture and sound: subtitles, chapters and the start timecode."""

from __future__ import annotations

import os
from fractions import Fraction

import av

from .plan import Job

MS = Fraction(1, 1000)


def cues(job: Job) -> list[tuple[Fraction, Fraction, str]]:
    """(start, end, text) in seconds from the start of the file, from every subtitle track that is on."""
    fps, out = job.timeline.fps, []
    for t in job.timeline.tracks:
        if t.kind != "subtitle" or t.muted:
            continue
        for c in t.clips:
            a, b = max(c.start, job.start), min(c.end, job.end)
            if c.enabled and b > a and c.text.strip():
                out.append(((a - job.start) / fps, (b - job.start) / fps, c.text.strip()))
    return sorted(out, key=lambda c: (c[0], c[1]))


def _stamp(t: Fraction, dot: str) -> str:
    ms = round(t * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{dot}{ms % 1000:03d}"


def text(job: Job, kind: str) -> str:
    dot = "," if kind == "srt" else "."
    head = "" if kind == "srt" else "WEBVTT\n\n"
    # A blank line would end the cue early.
    clean = ("\n".join(x for x in t.splitlines() if x.strip()) for _, _, t in cues(job))
    return head + "".join(
        f"{i + 1}\n{_stamp(a, dot)} --> {_stamp(b, dot)}\n{t}\n\n" for i, ((a, b, _), t) in enumerate(zip(cues(job), clean, strict=True))
    )


def write(job: Job, path: str, kind: str) -> str:
    tmp = path + ".partial"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text(job, kind))
    os.replace(tmp, path)
    return path


class SoftTrack:
    """A subtitle stream the viewer can switch on, muxed by hand: these codecs are plain text in packets."""

    def __init__(self, out, job: Job):
        self.out, self.kind = out, job.container.subtitles
        self.stream = out.add_mux_stream(self.kind)
        self.stream.time_base = MS
        self.stream.metadata["language"] = "und"
        self.cues = cues(job)

    def until(self, t: Fraction | None) -> None:
        while self.cues and (t is None or self.cues[0][0] <= t):
            a, b, words = self.cues.pop(0)
            data = words.encode()
            if self.kind == "mov_text":
                data = len(data).to_bytes(2, "big") + data
            p = av.Packet(data)
            p.stream, p.time_base = self.stream, MS
            p.pts = p.dts = round(a * 1000)
            p.duration = max(1, round((b - a) * 1000))
            p.is_keyframe = True
            self.out.mux_one(p)


def chapters(job: Job) -> list[dict]:
    """From the timeline's markers. The first chapter always starts at the beginning."""
    marks: dict[int, str] = {}
    for m in job.timeline.markers:
        if job.start <= m.frame < job.end:
            marks.setdefault(m.frame - job.start, m.name)
    if not marks:
        return []
    marks.setdefault(0, "Start")
    at = sorted(marks)
    ends = at[1:] + [job.end - job.start]
    ms = [round(f / job.timeline.fps * 1000) for f in at + ends]
    return [dict(id=i + 1, start=ms[i], end=ms[len(at) + i], time_base=MS, metadata={"title": marks[f] or f"Chapter {i + 1}"})
            for i, f in enumerate(at)]


# ---------------------------------------------------------------- timecode


def _nominal(fps: Fraction) -> int:
    return max(1, round(fps))


def _tc_to_frames(tc: str, fps: Fraction, drop: bool) -> int:
    try:
        h, m, s, f = (int(x) for x in tc.replace(";", ":").split(":"))
    except ValueError:
        return 0
    n = _nominal(fps)
    count = (h * 3600 + m * 60 + s) * n + f
    if drop:
        minutes = h * 60 + m
        count -= (n // 15) * (minutes - minutes // 10)
    return count


def _frames_to_tc(frame: int, fps: Fraction, drop: bool) -> str:
    n = _nominal(fps)
    if drop:
        d = n // 15  # 2 numbers at 29.97, 4 at 59.94
        ten = n * 600 - 9 * d
        tens, rest = divmod(frame, ten)
        frame += 9 * d * tens + (d * ((rest - d) // (n * 60 - d)) if rest > d else 0)
    s, f = divmod(frame, n)
    return f"{s // 3600 % 24:02d}:{s // 60 % 60:02d}:{s % 60:02d}{';' if drop else ':'}{f:02d}"


def start_timecode(job: Job) -> str:
    """Timecode of the first frame written, at the output's own rate."""
    tl = job.timeline
    can_drop = lambda r: r in (Fraction(30000, 1001), Fraction(60000, 1001))  # noqa: E731
    first = _tc_to_frames(tl.start_timecode, tl.fps, tl.drop_frame and can_drop(tl.fps)) + job.start
    drop = tl.drop_frame and can_drop(job.fps)
    if job.fps != tl.fps:
        first = round(Fraction(first) / _nominal(tl.fps) * _nominal(job.fps))
    return _frames_to_tc(first, job.fps, drop)
