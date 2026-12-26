"""FCPXML 1.9: cuts on every track, transitions, volume, picture placement, plain titles and markers.

The lowest video track becomes the main storyline and all other clips hang on it, each on a lane.
On the way in, lanes become tracks again.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from ...model.ops_core import Work
from ...model.timecode import can_drop, exact_fps, format_tc, parse_tc
from ...model.types import (
    AudioInfo,
    Clip,
    Marker,
    MediaItem,
    Project,
    Timeline,
    Track,
    Transform,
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
    flat,
    path_to_url,
    start_seconds,
    still_value,
    title_clip,
    title_text,
    url_to_path,
)

BLENDS = {"normal": "0", "subtract": "2", "darken": "3", "multiply": "4", "color_burn": "5", "linear_burn": "6", "add": "8",
          "lighten": "9", "screen": "10", "color_dodge": "11", "linear_dodge": "12", "overlay": "14", "soft_light": "15",
          "hard_light": "16", "vivid_light": "17", "linear_light": "18", "pin_light": "19", "hard_mix": "20", "difference": "22",
          "exclusion": "23"}
UNBLEND = {v: k for k, v in BLENDS.items()}
DISSOLVE_UID = "FxPlug:4731E73A-8DAC-4113-9A30-AE85B1761265"
TITLE_UID = ".../Titles.localized/Bumper:Opener.localized/Basic Title.localized/Basic Title.moti"


def _t(x: Fraction) -> str:
    x = Fraction(x)
    return f"{x.numerator}s" if x.denominator == 1 else f"{x.numerator}/{x.denominator}s"


def _num(x: float) -> str:
    return f"{x:.6f}".rstrip("0").rstrip(".") if abs(x) > 5e-7 else "0"


# ---------------------------------------------------------------- writing


class _Writer:
    def __init__(self, project: Project, tl: Timeline, warn: Warnings):
        self.project, self.tl, self.warn, self.fps = project, tl, warn, tl.fps
        self.root = ET.Element("fcpxml", version="1.9")
        self.res = ET.SubElement(self.root, "resources")
        self.ids: dict = {}
        self.n = 0
        self.texts = 0

    def rid(self) -> str:
        self.n += 1
        return f"r{self.n}"

    def format(self, w: int, h: int, fps: Fraction | None) -> str:
        key = ("format", w, h, fps)
        if key not in self.ids:
            self.ids[key] = i = self.rid()
            a = {"id": i, "name": "FFVideoFormatRateUndefined"} if fps is None else {"id": i, "frameDuration": _t(1 / fps)}
            ET.SubElement(self.res, "format", **a, width=str(w), height=str(h), colorSpace="1-1-1 (Rec. 709)")
        return self.ids[key]

    def effect(self, name: str, uid: str) -> str:
        if uid not in self.ids:
            self.ids[uid] = i = self.rid()
            ET.SubElement(self.res, "effect", id=i, name=name, uid=uid)
        return self.ids[uid]

    def asset(self, m: MediaItem) -> str:
        if m.id not in self.ids:
            still = m.kind == "image"
            fmt = self.format(m.video.width, m.video.height, None if still else m.video.fps) if m.video else None
            self.ids[m.id] = i = self.rid()
            a = {"id": i, "name": m.name, "start": _t(0 if still else start_seconds(m, self.fps)), "duration": _t(m.duration)}
            if m.video:
                a |= {"hasVideo": "1", "videoSources": "1", "format": fmt}
            if m.audio:
                a |= {"hasAudio": "1", "audioSources": "1", "audioChannels": str(m.audio.channels), "audioRate": str(m.audio.sample_rate)}
            e = ET.SubElement(self.res, "asset", a)
            ET.SubElement(e, "media-rep", kind="original-media", src=path_to_url(m.path))
        return self.ids[m.id]

    def write(self) -> str:
        tl, fps = self.tl, self.fps
        fmt = self.format(tl.width, tl.height, fps)
        drop = tl.drop_frame and can_drop(fps)
        self.t0 = Fraction(parse_tc(tl.start_timecode, fps, drop)) / fps
        total = max(tl.duration, 1)
        lib = ET.SubElement(self.root, "library")
        proj = ET.SubElement(ET.SubElement(lib, "event", name=self.project.name), "project", name=tl.name)
        seq = ET.SubElement(proj, "sequence", format=fmt, duration=_t(total / fps), tcStart=_t(self.t0), tcFormat="DF" if drop else "NDF",
                            audioLayout="stereo", audioRate=f"{tl.sample_rate / 1000:g}k")
        spine = ET.SubElement(seq, "spine")
        videos = list(tl.video_tracks()) or [Track("", "video", "V1")]
        main, audios = videos[0], tl.audio_tracks()
        paired = self._pairs(main, audios)
        # The storyline: what is on V1, with gaps between.
        anchors: list[tuple[int, int, ET.Element, Fraction]] = []  # frames covered, element, its local start
        pos = 0
        trans = sorted(main.transitions, key=lambda x: x.start)
        for c in (*main.clips, None):
            start = c.start if c else total
            if start > pos:
                gap = ET.SubElement(spine, "gap", name="Gap", offset=_t(self.t0 + pos / fps), start="3600s", duration=_t((start - pos) / fps))
                anchors.append((pos, start, gap, Fraction(3600)))
            if c is None:
                break
            for x in trans:
                if x.clip_b == c.id:
                    self.transition(spine, x, self.t0)
            el, local = self.clip(spine, c, self.t0, None, "all" if c.id in paired else "video", paired.get(c.id))
            anchors.append((c.start, c.end, el, local))
            for x in trans:
                if x.clip_a == c.id and not x.clip_b:
                    self.transition(spine, x, self.t0)
            pos = c.end

        def hang(frame: int) -> tuple[ET.Element, Fraction]:
            """The storyline item under a frame, and what to add to a timeline time to get its local time."""
            a = next((a for a in anchors if a[0] <= frame < a[1]), anchors[-1])
            return a[2], a[3] - Fraction(a[0]) / fps

        for lane, t in [*enumerate(videos[1:], 1), *((-i, t) for i, t in enumerate(audios, 1))]:
            skip = {a.id for a in paired.values()} if lane < 0 else set()
            joined = {i for x in t.transitions for i in (x.clip_a, x.clip_b) if i}
            run: list[Clip] = []
            for c in t.clips:
                if c.id in skip and c.id not in joined:
                    continue
                if run and run[-1].end == c.start and any(x.clip_a == run[-1].id and x.clip_b == c.id for x in t.transitions):
                    run.append(c)
                    continue
                self._hang_run(run, t, lane, hang)
                run = [c]
            self._hang_run(run, t, lane, hang)
        for m in tl.markers:
            el, add = hang(m.frame)
            a = {"start": _t(m.frame / fps + add), "duration": _t(Fraction(max(m.duration, 1)) / fps), "value": m.name or m.note or "Marker"}
            if m.note and m.name:
                a["note"] = m.note
            ET.SubElement(el, "marker", a)
        if any(t.kind == "subtitle" and t.clips for t in tl.tracks):
            self.warn.add("Subtitles are not in the FCPXML. Export them as SRT or VTT.")
        for el in self.root.iter():
            _in_order(el)
        ET.indent(self.root, "  ")
        return '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n\n' + ET.tostring(self.root, encoding="unicode") + "\n"

    def _pairs(self, main: Track, audios) -> dict[str, Clip]:
        """Sound that can travel inside its picture clip: linked, on the first sound track and just as long."""
        first = audios[0] if audios else None
        if first is None:
            return {}
        by = {c.link_id: c for c in first.clips if c.link_id}
        out = {}
        for c in main.clips:
            a = by.get(c.link_id) if c.link_id else None
            if a and (a.start, a.duration, a.source_in, a.speed, a.media_id, a.enabled) == (c.start, c.duration, c.source_in, c.speed, c.media_id, c.enabled) \
                    and not any(a.id in (x.clip_a, x.clip_b) for x in first.transitions):
                out[c.id] = a
        return out

    def _hang_run(self, run: list[Clip], t: Track, lane: int, hang) -> None:
        if not run:
            return
        el, add = hang(run[0].start)
        xs = [x for x in t.transitions if any(c.id in (x.clip_a, x.clip_b) for c in run)]
        kind = "audio" if lane < 0 else "video"
        if not xs:
            self.clip(el, run[0], add, lane, kind)
            return
        spine = ET.SubElement(el, "spine", lane=str(lane), offset=_t(run[0].start / self.fps + add))
        base = -Fraction(run[0].start) / self.fps
        for c in run:
            for x in xs:
                if x.clip_b == c.id:
                    self.transition(spine, x, base)
            self.clip(spine, c, base, None, kind)
        for x in xs:
            if x.clip_a == run[-1].id and not x.clip_b:
                self.transition(spine, x, base)

    def transition(self, parent: ET.Element, x: Transition, add: Fraction) -> None:
        if x.type != DISSOLVE:
            self.warn.add("Every transition is written as a cross dissolve.")
        e = ET.SubElement(parent, "transition", name="Cross Dissolve", offset=_t(x.start / self.fps + add), duration=_t(x.duration / self.fps))
        ET.SubElement(e, "filter-video", ref=self.effect("Cross Dissolve", DISSOLVE_UID), name="Cross Dissolve")

    def clip(self, parent: ET.Element, c: Clip, add: Fraction, lane: int | None, part: str, sound: Clip | None = None) -> tuple[ET.Element, Fraction]:
        """Write one clip. ``add`` turns timeline seconds into the parent's time."""
        fps, warn = self.fps, self.warn
        a = {"name": c.name, "offset": _t(c.start / fps + add), "duration": _t(c.duration / fps)}
        if lane is not None:
            a["lane"] = str(lane)
        if not c.enabled:
            a["enabled"] = "0"
        m = self.project.media_item(c.media_id) if c.kind == "media" else None
        if m is None:
            if c.kind != "title":
                warn.add({"adjustment": "Adjustment clips are left out.", "generator": "Generators are left out."}.get(c.kind, "Clips with missing media are left out."))
                a["start"] = "3600s"
                if lane is not None:  # only a storyline needs something in the place
                    return parent, Fraction(0)
                a.pop("enabled", None)
                return ET.SubElement(parent, "gap", a), Fraction(3600)
            a |= {"ref": self.effect("Basic Title", TITLE_UID), "start": "3600s"}
            e = ET.SubElement(parent, "title", a)
            self._title(e, c)
            self._look(e, c, None)
            return e, Fraction(3600)
        a["ref"] = self.asset(m)
        base = start_seconds(m, fps) if m.kind != "image" else Fraction(0)
        v = constant_speed(c, fps, warn) if m.kind != "image" else Fraction(1)
        local = base + c.source_in
        if v == 0:
            local = base
        elif v != 1:
            local = base + (c.source_in / v if v > 0 else (m.duration - (c.source_in + abs(v) / fps)) / -v)
        a["start"] = _t(local)
        if m.video and m.audio and part != "all":
            a["srcEnable"] = part
        e = ET.SubElement(parent, "video" if m.kind == "image" else "asset-clip", a)
        if m.kind != "image" and m.video:
            e.set("format", self.format(m.video.width, m.video.height, m.video.fps))
            e.set("tcFormat", "NDF")
        if v != 1:
            tm = ET.SubElement(e, "timeMap")
            if v == 0:
                pts = ((base, base + c.source_in), (base + Fraction(c.duration) / fps, base + c.source_in))
            elif v > 0:
                pts = ((base, base), (base + m.duration / v, base + m.duration))
            else:
                pts = ((base, base + m.duration), (base - m.duration / v, base))
            for t, value in pts:
                ET.SubElement(tm, "timept", time=_t(t), value=_t(value), interp="linear")
        if part != "audio":
            self._look(e, c, m)
        heard = sound if part == "all" else c if part == "audio" else None
        if heard is not None:
            g = still_value(heard.audio.gain_db, 0, "volume", warn)
            if g or heard.audio.fade_in or heard.audio.fade_out:
                vol = ET.SubElement(e, "adjust-volume", amount=f"{_num(g)}dB")
                if heard.audio.fade_in or heard.audio.fade_out:
                    p = ET.SubElement(vol, "param", name="amount")
                    if heard.audio.fade_in:
                        ET.SubElement(p, "fadeIn", type="easeIn", duration=_t(heard.audio.fade_in / fps))
                    if heard.audio.fade_out:
                        ET.SubElement(p, "fadeOut", type="easeOut", duration=_t(heard.audio.fade_out / fps))
            pan = still_value(heard.audio.pan, 0, "pan", warn)
            if pan:
                ET.SubElement(e, "adjust-panner", mode="1 (Stereo Left/Right)", amount=_num(pan * 100))
        if c.effects or c.grade.nodes or (part == "audio" and c.effects):
            warn.add("Effects and grades are left out.")
        for k in c.markers:
            if 0 <= k.frame < c.duration:
                ET.SubElement(e, "marker", start=_t(local + k.frame / fps), duration=_t(1 / fps), value=k.name or k.note or "Marker")
        return e, local

    def _look(self, e: ET.Element, c: Clip, m: MediaItem | None) -> None:
        t, tl, warn = c.transform, self.tl, self.warn
        val = lambda k: still_value(getattr(t, k), 0, "position and scale", warn)  # noqa: E731
        crop = [val(k) for k in ("crop_left", "crop_top", "crop_right", "crop_bottom")]
        if any(crop):
            # Percent of the picture's height, for all four sides.
            wide = m.video.width / m.video.height if m and m.video and m.video.height else tl.width / tl.height
            box = ET.SubElement(e, "adjust-crop", mode="trim")
            ET.SubElement(box, "trim-rect", left=_num(crop[0] * wide * 100), top=_num(crop[1] * 100),
                          right=_num(crop[2] * wide * 100), bottom=_num(crop[3] * 100))
        if t.fit != "fit":
            ET.SubElement(e, "adjust-conform", type="fill" if t.fit == "fill" else "none")
            if t.fit == "stretch":
                warn.add("Stretched clips are written at their own size.")
        x, y, sx, sy, r, ax, ay = (val(k) for k in ("x", "y", "scale_x", "scale_y", "rotation", "anchor_x", "anchor_y"))
        sx, sy = (-sx if t.flip_h else sx), (-sy if t.flip_v else sy)
        if (x, y, sx, sy, r, ax, ay) != (0, 0, 1, 1, 0, 0, 0):
            k = 100 / tl.height
            ET.SubElement(e, "adjust-transform", position=f"{_num(x * k)} {_num(-y * k)}", scale=f"{_num(sx)} {_num(sy)}",
                          rotation=_num(-r), anchor=f"{_num(ax * k)} {_num(-ay * k)}")
        o = still_value(c.opacity, 0, "opacity", warn)
        if o != 1 or c.blend_mode != "normal" or c.fade_in or c.fade_out:
            b = ET.SubElement(e, "adjust-blend", amount=_num(o))
            if c.blend_mode in BLENDS and c.blend_mode != "normal":
                b.set("mode", BLENDS[c.blend_mode])
            elif c.blend_mode != "normal":
                warn.add(f"The blend mode {c.blend_mode.replace('_', ' ')} is left out.")
            if c.fade_in or c.fade_out:
                p = ET.SubElement(b, "param", name="amount")
                if c.fade_in:
                    ET.SubElement(p, "fadeIn", type="easeIn", duration=_t(c.fade_in / self.fps))
                if c.fade_out:
                    ET.SubElement(p, "fadeOut", type="easeOut", duration=_t(c.fade_out / self.fps))

    def _title(self, e: ET.Element, c: Clip) -> None:
        self.texts += 1
        sid = f"ts{self.texts}"
        p = c.generator.params if c.generator else {}
        if c.generator and c.generator.type != "title.text":
            self.warn.add("Styled titles are written as plain text.")
        ET.SubElement(ET.SubElement(e, "text"), "text-style", ref=sid).text = title_text(c)
        size, color = p.get("size", 110.0), p.get("color", (1, 1, 1, 1))
        size = still_value(size, 0, "titles", self.warn)
        color = color if isinstance(color, tuple) and len(color) >= 3 else (1, 1, 1, 1)
        d = ET.SubElement(e, "text-style-def", id=sid)
        ET.SubElement(d, "text-style", font="Helvetica", fontSize=_num(size), alignment=str(p.get("align", "center")),
                      fontColor=" ".join(_num(float(v)) for v in (*color[:3], color[3] if len(color) > 3 else 1)))


# The document type fixes the order of what is inside a clip.
_ORDER = ("note", "text", "text-style-def", "adjust-conform", "timeMap", "adjust-crop", "adjust-transform", "adjust-blend",
          "adjust-volume", "adjust-panner")
_LAST = ("marker", "chapter-marker", "keyword", "filter-video", "filter-audio")


def _in_order(e: ET.Element) -> None:
    if e.tag in ("asset-clip", "video", "title", "gap"):
        rank = {t: i for i, t in enumerate(("conform-rate", "timeMap", *(_ORDER if e.tag != "title" else ("text", "text-style-def", *_ORDER[3:]))))}
        e[:] = sorted(e, key=lambda k: rank.get(k.tag, 50 + (10 + _LAST.index(k.tag) if k.tag in _LAST else 0)))


def write(project: Project, tl: Timeline) -> tuple[str, list[str]]:
    warn = Warnings()
    return _Writer(project, flat(project, tl, warn), warn).write(), list(warn)


# ---------------------------------------------------------------- reading


def _time(s: str | None, default: Fraction = Fraction(0)) -> Fraction:
    if not s:
        return default
    try:
        return Fraction(s.strip().removesuffix("s"))
    except (ValueError, ZeroDivisionError) as e:
        raise InterchangeError(f"The file has a time that cannot be read: {s}") from e


def _pair(s: str | None, default: tuple[float, float]) -> tuple[float, float]:
    try:
        a, b = (s or "").split()[:2]
        return float(a), float(b)
    except ValueError:
        return default


@dataclass(slots=True)
class _Placed:
    kind: str  # "video" | "audio"
    lane: int
    clip: Clip
    group: int  # clips of one storyline stay on one track
    transitions: list[Transition] | None = None


class _Reader:
    def __init__(self, root: ET.Element, path: Path | None):
        self.root, self.path, self.warn, self.book = root, path, Warnings(), MediaBook()
        self.res = {e.get("id"): e for e in root.iterfind("resources/*") if e.get("id")}
        self.timelines: list[Timeline] = []
        self.media_tl: dict[str, str] = {}
        self.groups = 0

    # ---- resources
    def format(self, fid: str | None) -> tuple[int, int, Fraction]:
        e = self.res.get(fid or "")
        if e is None:
            return 1920, 1080, Fraction(24)
        fd = _time(e.get("frameDuration"))
        fps = 1 / fd if fd else Fraction(24)
        if not fd and (m := _rate_in_name(e.get("name", ""))):
            fps = m
        w, h = int(float(e.get("width") or 0)), int(float(e.get("height") or 0))
        if not (w and h):
            w, h = _size_in_name(e.get("name", ""))
        return w, h, fps

    def asset(self, ref: str | None, name: str) -> tuple[MediaItem, Fraction] | None:
        e = self.res.get(ref or "")
        if e is None or e.tag != "asset":
            return None
        rep = e.find("media-rep")
        path = url_to_path((rep.get("src") if rep is not None else None) or e.get("src") or "", self.path)
        start, dur = _time(e.get("start")), _time(e.get("duration"))
        w, h, fps = self.format(e.get("format"))
        fmt = self.res.get(e.get("format") or "")
        still = dur == 0 or (fmt is not None and "RateUndefined" in fmt.get("name", ""))
        video = VideoInfo(w, h, fps) if e.get("hasVideo") == "1" or (e.get("hasVideo") is None and e.get("hasAudio") is None) else None
        audio = AudioInfo(int(float(e.get("audioRate") or 48000)), int(e.get("audioChannels") or 2)) if e.get("hasAudio") == "1" else None
        tc = format_tc(round(start * fps), fps)
        m = self.book.get(Path(path).name or e.get("name") or name, path, Fraction(0) if still else dur, video, audio, tc,
                          "image" if still and video else "")
        return m, Fraction(0) if still else start

    # ---- timelines
    def sequence(self, seq: ET.Element, name: str) -> Timeline:
        w, h, fps = self.format(seq.get("format"))
        drop = seq.get("tcFormat") == "DF"
        t0 = _time(seq.get("tcStart"))
        self.fps = fps
        placed: list[_Placed] = []
        marks: list[Marker] = []
        spine = seq.find("spine")
        if spine is not None:
            self.spine(spine, -t0, 0, placed, marks)
        tracks = _assign(placed)
        tl = Timeline(new_id(), name, w, h, fps, _rate(seq.get("audioRate")), tuple(tracks), tuple(sorted(marks, key=lambda m: m.frame)),
                      start_timecode=format_tc(round(t0 * fps), fps, drop), drop_frame=drop)
        return Work(tl).done()  # settles transitions that do not fit their clips

    def frame(self, t: Fraction) -> int:
        return round(t * self.fps)

    def spine(self, spine: ET.Element, add: Fraction, lane: int, placed: list[_Placed], marks: list[Marker]) -> None:
        """Items in a row. ``add`` turns times in this spine into timeline seconds."""
        self.groups += 1
        group, pos = self.groups, None
        row: list[tuple[Fraction, Fraction, list[_Placed]]] = []
        between: list[tuple[Fraction, Fraction]] = []
        for e in spine:
            if e.tag == "transition":
                at = _time(e.get("offset"), pos if pos is not None else Fraction(0))
                between.append((at + add, at + add + _time(e.get("duration"))))
                name = (e.get("name") or "").lower()
                if "dissolve" not in name and "fade" not in name:
                    self.warn.add("Transitions of other kinds were read as dissolves.")
                continue
            off = _time(e.get("offset"), pos if pos is not None else -add if lane == 0 else Fraction(0))
            mine: list[_Placed] = []
            dur = self.item(e, off + add, lane, group, mine, marks)
            if dur is None:
                continue
            pos = off + dur
            placed += mine
            row.append((off + add, pos + add, [p for p in mine if p.group == group]))
        for t0, t1 in between:
            f0, f1 = self.frame(t0), self.frame(t1)
            for kind in ("video", "audio"):
                a = [p.clip for _, _, ps in row for p in ps if p.kind == kind and f0 <= p.clip.end <= f1]
                b = [p.clip for _, _, ps in row for p in ps if p.kind == kind and f0 <= p.clip.start <= f1]
                pa = next((x for x in a if any(y.start == x.end for y in b)), None)
                pb = next((y for y in b if pa and y.start == pa.end), None)
                if pa is None:  # a fade at the start or end of a row
                    pb = b[0] if b and f0 == b[0].start else None
                    pa = a[-1] if a and pb is None and f1 == a[-1].end else None
                if (pa or pb) and f1 > f0:
                    x = Transition(new_id(), DISSOLVE, pa.id if pa else "", pb.id if pb else "", f0, f1 - f0)
                    next(p for _, _, ps in row for p in ps if p.clip is (pa or pb)).transitions = [
                        *(next(p for _, _, ps in row for p in ps if p.clip is (pa or pb)).transitions or []), x]

    def item(self, e: ET.Element, at: Fraction, lane: int, group: int, placed: list[_Placed], marks: list[Marker]) -> Fraction | None:
        """One storyline element at ``at`` seconds. Returns its length, or None when it is not a clip."""
        if e.tag == "audition":
            return self.item(e[0], at, lane, group, placed, marks) if len(e) else None
        if e.tag not in ("asset-clip", "clip", "video", "audio", "title", "gap", "ref-clip", "sync-clip", "mc-clip"):
            return None
        src = self.res.get(e.get("ref") or "")
        dur = _time(e.get("duration"), _time(src.get("duration")) if src is not None else Fraction(0))
        start = _time(e.get("start"), _time(src.get("start")) if src is not None and e.tag == "asset-clip" else Fraction(0))
        f0 = self.frame(at)
        n = self.frame(at + dur) - f0
        inside = e if e.tag not in ("clip", "sync-clip") else None
        if n > 0 and f0 + n > 0 and e.tag != "gap":
            placed += self._clip(e, f0, n, start, lane, group)
        add = at - start  # local time to timeline seconds
        for k in e:
            if k.tag in ("marker", "chapter-marker"):
                mark = Marker(max(0, self.frame(_time(k.get("start")) + add)), k.get("value") or "", k.get("note") or "",
                              duration=0 if self.frame(_time(k.get("duration"))) <= 1 else self.frame(_time(k.get("duration"))))
                if at - Fraction(1, 1000) <= _time(k.get("start")) + add < at + dur:
                    marks.append(mark)
            elif k.tag == "spine" and k.get("lane"):
                self.spine(k, _time(k.get("offset")) + add, int(k.get("lane")), placed, marks)
            elif k.tag in ("asset-clip", "clip", "video", "audio", "title", "ref-clip", "sync-clip", "mc-clip", "audition"):
                if inside is None and not k.get("lane"):
                    continue  # the media this clip is made of
                self.groups += 1
                self.item(k, _time(k.get("offset"), start) + add, int(k.get("lane") or 0), self.groups, placed, marks)
        return dur

    def _clip(self, e: ET.Element, f0: int, n: int, start: Fraction, lane: int, group: int) -> list[_Placed]:
        name = e.get("name") or ""
        on = e.get("enabled") != "0"
        if e.tag == "title":
            text = "".join("".join(t.itertext()) for t in e.iterfind("text")).strip()
            c = title_clip(name, text or name, f0, n)
            style = e.find("text-style-def/text-style")
            if style is not None and c.generator:
                p = dict(c.generator.params)
                if style.get("fontSize"):
                    p["size"] = float(style.get("fontSize"))
                rgba = [float(v) for v in (style.get("fontColor") or "").split()]
                if len(rgba) >= 3:
                    p["color"] = tuple((rgba + [1.0])[:4])
                if style.get("alignment") in ("left", "center", "right"):
                    p["align"] = style.get("alignment")
                c = replace(c, generator=replace(c.generator, params=p))
            return [_Placed("video", max(lane, 0), replace(self._looks(e, c, None), enabled=on), group)]
        if e.tag == "ref-clip":
            return self._ref(e, f0, n, start, lane, group, on)
        body, srcs = e, [e]
        if e.tag in ("clip", "sync-clip"):
            srcs = [k for k in e.iter() if k.tag in ("video", "audio", "asset-clip") and k is not e and not k.get("lane")] or \
                   [k for k in e.iter() if k.tag in ("video", "audio", "asset-clip") and k is not e]
        got = next((g for s in srcs if (g := self.asset(s.get("ref"), name))), None)
        if got is None:
            self.warn.add("Multicam clips were left out." if e.tag == "mc-clip" else "Generators and clips without a media file were left out.")
            return []
        m, base = got
        src, speed = start - base, Fraction(1)
        tm = body.find("timeMap")
        if tm is not None and m.kind != "image":
            src, speed = self._retime(tm, start, base)
        src = max(Fraction(0), src)
        part = e.get("srcEnable") or "all"
        if e.tag == "video":
            part = "video"
        elif e.tag == "audio":
            part = "audio"
        elif e.tag == "clip" and part == "all":
            tags = {s.tag for s in e.iter() if s.tag in ("video", "audio", "asset-clip") and s is not e}
            part = "video" if tags == {"video"} else "audio" if tags == {"audio"} else "all"
        link = new_id() if m.video and m.audio and part == "all" else ""
        c = Clip(new_id(), "media", name or m.name, f0, n, media_id=m.id, source_in=Fraction(0) if m.kind == "image" else src,
                 speed=float(speed), link_id=link, enabled=on)
        out = []
        if m.video and part != "audio":
            out.append(_Placed("video", lane, self._looks(e, c, m), group))
        if m.audio and part != "video":
            out.append(_Placed("audio", lane, self._sound(e, replace(c, id=new_id())), group))
        return out

    def _retime(self, tm: ET.Element, start: Fraction, base: Fraction) -> tuple[Fraction, Fraction]:
        pts = sorted((_time(p.get("time")), _time(p.get("value"))) for p in tm.iterfind("timept"))
        if len(pts) < 2:
            return start - base, Fraction(1)
        if len(pts) > 2:
            self.warn.add("Speed ramps were read as one speed.")
        i = next((i for i in range(len(pts) - 1) if start < pts[i + 1][0]), len(pts) - 2)
        (t0, v0), (t1, v1) = pts[i], pts[i + 1]
        speed = (v1 - v0) / (t1 - t0) if t1 != t0 else Fraction(1)
        src = v0 + (start - t0) * speed - base
        if speed < 0:
            src += speed / self.fps  # the first frame shown is the one that ends here
        return src, speed.limit_denominator(100000)

    def _ref(self, e, f0, n, start, lane, group, on) -> list[_Placed]:
        r = self.res.get(e.get("ref") or "")
        seq = r.find("sequence") if r is not None else None
        if seq is None:
            self.warn.add("Clips without a media file were left out.")
            return []
        rid = r.get("id")
        if rid not in self.media_tl:
            self.media_tl[rid] = ""  # guards against a compound clip that holds itself
            fps = self.fps
            inner = self.sequence(seq, r.get("name") or "Compound clip")
            self.fps = fps
            self.timelines.append(inner)
            self.media_tl[rid] = inner.id
        inner = next((t for t in self.timelines if t.id == self.media_tl[rid]), None)
        if inner is None:
            return []
        kinds = {t.kind for t in inner.tracks if t.clips}
        part = e.get("srcEnable") or "all"
        t0 = _time(seq.get("tcStart"))
        c = Clip(new_id(), "compound", e.get("name") or inner.name, f0, n, timeline_id=inner.id, source_in=max(Fraction(0), start - t0 if e.get("start") else Fraction(0)),
                 link_id=new_id() if len(kinds & {"video", "audio"}) == 2 and part == "all" else "", enabled=on)
        out = []
        if "video" in kinds and part != "audio":
            out.append(_Placed("video", lane, self._looks(e, c, None), group))
        if "audio" in kinds and part != "video":
            out.append(_Placed("audio", lane, self._sound(e, replace(c, id=new_id())), group))
        return out

    def _fades(self, e: ET.Element | None) -> tuple[int, int]:
        if e is None:
            return 0, 0
        a, b = e.find("param/fadeIn"), e.find("param/fadeOut")
        return tuple(self.frame(_time(x.get("duration"))) if x is not None else 0 for x in (a, b))

    def _sound(self, e: ET.Element, c: Clip) -> Clip:
        v = e.find("adjust-volume")
        au = c.audio
        if v is not None:
            try:
                au = replace(au, gain_db=max(-96.0, float((v.get("amount") or "0").lower().removesuffix("db"))))
            except ValueError:
                pass
            i, o = self._fades(v)
            au = replace(au, fade_in=min(i, c.duration), fade_out=min(o, max(0, c.duration - i)))
            if v.find("param/keyframeAnimation") is not None:
                self.warn.add("Volume keyframes were left out.")
        p = e.find("adjust-panner")
        if p is not None and p.get("amount"):
            au = replace(au, pan=max(-1.0, min(1.0, float(p.get("amount")) / 100)))
        return replace(c, audio=au)

    def _looks(self, e: ET.Element, c: Clip, m: MediaItem | None) -> Clip:
        t = Transform()
        x = e.find("adjust-transform")
        k = self.height / 100
        if x is not None:
            px, py = _pair(x.get("position"), (0, 0))
            sx, sy = _pair(x.get("scale"), (1, 1))
            ax, ay = _pair(x.get("anchor"), (0, 0))
            t = Transform(px * k, -py * k, abs(sx), abs(sy), -float(x.get("rotation") or 0), ax * k, -ay * k, flip_h=sx < 0, flip_v=sy < 0)
        if e.find(".//adjust-transform/param/keyframeAnimation") is not None:
            self.warn.add("Movement keyframes were left out.")
        r = e.find("adjust-crop/trim-rect")
        if r is None:
            r = e.find("adjust-crop/crop-rect")
        if r is not None:
            wide = m.video.width / m.video.height if m and m.video and m.video.height else 16 / 9
            val = lambda a, by=1.0: max(0.0, min(1.0, float(r.get(a) or 0) / 100 / by))  # noqa: E731
            t = replace(t, crop_left=val("left", wide), crop_right=val("right", wide), crop_top=val("top"), crop_bottom=val("bottom"))
        f = e.find("adjust-conform")
        if f is not None and f.get("type") in ("fill", "none"):
            t = replace(t, fit=f.get("type"))
        c = replace(c, transform=t)
        b = e.find("adjust-blend")
        if b is not None:
            i, o = self._fades(b)
            c = replace(c, opacity=float(b.get("amount") or 1), blend_mode=UNBLEND.get(b.get("mode") or "0", "normal"),
                        fade_in=min(i, c.duration), fade_out=min(o, max(0, c.duration - i)))
        if e.find("filter-video") is not None:
            self.warn.add("Effects were left out.")
        return c

    def read(self) -> Imported:
        out = []
        for p in self.root.iter("project"):
            seq = p.find("sequence")
            if seq is not None:
                self.height = self.format(seq.get("format"))[1] or 1080
                out.append(self.sequence(seq, p.get("name") or "Timeline"))
        if not out:
            for r in self.root.iterfind("resources/media"):
                seq = r.find("sequence")
                if seq is not None and r.get("id") not in self.media_tl:
                    self.height = self.format(seq.get("format"))[1] or 1080
                    out.append(self.sequence(seq, r.get("name") or "Timeline"))
        if not out:
            raise InterchangeError("There is no timeline in this FCPXML file.")
        return Imported((*out, *self.timelines), tuple(self.book.items.values()), tuple(self.warn))


def _rate(s: str | None) -> int:
    try:
        return round(float((s or "48k").lower().removesuffix("k")) * 1000)
    except ValueError:
        return 48000


def _rate_in_name(name: str) -> Fraction | None:
    """FFVideoFormat1080p2997 and the like."""
    m = re.search(r"[pi](\d{2,5})$", name)
    if not m:
        return None
    d = m.group(1)
    return exact_fps(float(d) / 100 if len(d) == 4 else float(d) / 100 if d == "11988" else float(d))


def _size_in_name(name: str) -> tuple[int, int]:
    if m := re.search(r"(\d{3,5})x(\d{3,5})", name):
        return int(m.group(1)), int(m.group(2))
    if m := re.search(r"Format(\d{3,4})[pi]", name):
        h = int(m.group(1))
        return {480: 720, 486: 720, 576: 720}.get(h, h * 16 // 9), h
    return 1920, 1080


def _assign(placed: list[_Placed]) -> list[Track]:
    """Lanes to tracks. Rows that overlap on one lane get a track each."""
    tracks: list[Track] = []
    for kind, letter in (("video", "V"), ("audio", "A")):
        mine = [p for p in placed if p.kind == kind]
        rows: dict[int, list[_Placed]] = {}
        for p in mine:
            rows.setdefault(p.group, []).append(p)
        # Sound of the storyline goes first, then what hangs under it, then the sound of clips above.
        order = sorted(rows.values(), key=lambda r: ((r[0].lane, 0) if kind == "video" else (r[0].lane > 0, abs(r[0].lane)), r[0].clip.start))
        made: list[tuple[int, list[_Placed]]] = []
        for r in order:
            lane = r[0].lane if kind == "video" else max(0, -r[0].lane - 1)  # for sound, the track it would like
            while kind == "audio" and len(made) < lane:
                made.append((len(made), []))
            for at, held in made:
                if (at == lane if kind == "video" else at >= lane) and all(
                        p.clip.end <= q.clip.start or p.clip.start >= q.clip.end for p in r for q in held):
                    held += r
                    break
            else:
                made.append((lane if kind == "video" else len(made), list(r)))
        made = [m for m in made if m[1]]
        for i, (_, held) in enumerate(made or [(0, [])], 1):
            clips, end = [], 0
            for c in sorted((p.clip for p in held), key=lambda c: c.start):
                if c.start < end:
                    if c.end <= end:
                        continue
                    d = end - c.start
                    c = replace(c, start=end, duration=c.duration - d, source_in=c.source_in)
                clips.append(c)
                end = c.end
            tr = sorted((x for p in held for x in p.transitions or ()), key=lambda x: x.start)
            tracks.append(Track(new_id(), kind, f"{letter}{i}", tuple(clips), tuple(tr)))
    return tracks


def read(data: bytes, path: Path | None = None) -> Imported:
    if b"<!ENTITY" in data:
        raise InterchangeError("This file defines its own entities, which Splicewell does not open.")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as e:
        raise InterchangeError(f"This is not a complete XML file ({e}).") from e
    if root.tag != "fcpxml":
        raise InterchangeError("This XML file is not FCPXML." + (" It looks like the older XML interchange format, which Splicewell cannot open." if root.tag == "xmeml" else ""))
    return _Reader(root, path).read()

