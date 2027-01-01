"""What goes along with picture and sound: subtitles, chapters and the start timecode."""

from __future__ import annotations

import os
from fractions import Fraction

import av

from ..model.timecode import format_clock, format_tc, nominal, parse_tc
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


def text(job: Job, kind: str) -> str:
    dot = "," if kind == "srt" else "."
    head = "" if kind == "srt" else "WEBVTT\n\n"
    # A blank line would end the cue early.
    clean = ("\n".join(x for x in t.splitlines() if x.strip()) for _, _, t in cues(job))
    return head + "".join(
        f"{i + 1}\n{format_clock(a, dot)} --> {format_clock(b, dot)}\n{t}\n\n" for i, ((a, b, _), t) in enumerate(zip(cues(job), clean, strict=True))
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


def start_timecode(job: Job) -> str:
    """Timecode of the first frame written, at the output's own rate."""
    tl = job.timeline
    try:
        first = parse_tc(tl.start_timecode, tl.fps, tl.drop_frame) + job.start
    except ValueError:
        first = job.start
    if job.fps != tl.fps:
        first = round(Fraction(first) / nominal(tl.fps) * nominal(job.fps))
    return format_tc(first, job.fps, tl.drop_frame)
