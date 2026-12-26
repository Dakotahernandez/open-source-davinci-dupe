"""Pages for effects, titles, transitions, captions, tracks, files and the timeline itself."""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import QInputDialog, QLabel, QMenu, QSizePolicy, QWidget

from ...effects import registry
from ...effects.presets import presets_of
from ...effects.registry import ParamDef
from ...media import tags
from ...model import ops
from ...model.timecode import can_drop, format_tc, parse_tc, rate_label
from ...model.types import Clip, Track, Transition
from ..theme import TAGS
from ..widgets import ChoiceField, EffectEditor, PairRow, ParamRow, Section
from ..widgets.paths import find_owner, update_owner
from . import edits, presets
from .clip_pages import PAN, VOLUME, write_duration
from .common import OpBinding, Page, PlainRow, frames, note, num, time_field
from .stack import EffectStack

SIZES = ((3840, 2160, "4K UHD"), (1920, 1080, "Full HD"), (1280, 720, "HD"), (1080, 1920, "Vertical"), (1080, 1080, "Square"),
         (1080, 1350, "Portrait 4:5"), (4096, 2160, "4K DCI"), (2048, 858, "2K wide"))
TAG_CHOICES = (("", "None"), *((k, k.capitalize()) for k in TAGS))


class EffectsPage(Page):
    def build(self) -> None:
        self.stack = self.add(EffectStack(self.session, self.services, lambda: self.t.picture))

    def retarget(self) -> None:
        self.stack.refresh()


class GeneratorPage(Page):
    """What a title or generator draws."""

    def build(self) -> None:
        s = self.session
        self.editor = EffectEditor(s, lambda: self.t.generator, ("generator",))
        self.main = self.add(Section("Title", key="generator", reset=True, menu=self._menu))
        self.main.add(self.editor)
        self.main.reset_requested.connect(self.editor.reset)
        timing = self.add(Section("Timing", key="generator_time"))
        timing.add(ParamRow(s, frames("duration", "Length", lo=1),
                            OpBinding(s, lambda: self.t.generator, ("duration",), lambda tl, i, v: write_duration(tl, i, v, False)),
                            make=time_field(s), resettable=False))

    def apply_look(self, name: str, params: dict[str, Any]) -> None:
        """Take over every setting of a look except the words. Settings it leaves out go back to their defaults."""
        d = self.editor.definition()
        if d is None:
            return
        words = {p.id for p in d.params if p.kind == "text"}
        known = {p.id for p in d.params} - words
        ids = self.t.generator

        def look(g):
            return replace(g, params={**{k: v for k, v in params.items() if k in known}, **{k: v for k, v in g.params.items() if k in words}})

        def go(tl):
            for i in ids:
                tl = update_owner(tl, i, lambda c: replace(c, generator=look(c.generator)))
            return tl

        self.session.edit_timeline(f"Apply {name}", go)

    def _menu(self, m: QMenu) -> None:
        g, d = self.editor.effect(), self.editor.definition()
        if g is None or d is None:
            return
        ready = presets_of(g.type)
        mine = [(n, fx[0], f) for n, fx, f in presets.load_all("title") if fx[0].type == g.type]
        if ready or mine:
            sub = m.addMenu("Use a look")
            for p in ready:
                sub.addAction(p.name, lambda p=p: self.apply_look(p.name, p.params))
            if ready and mine:
                sub.addSeparator()
            for n, e, _f in mine:
                sub.addAction(n, lambda n=n, e=e: self.apply_look(n, e.params))
        m.addAction("Save this look...", lambda: self._save(g))
        if mine:
            gone = m.addMenu("Delete a look")
            for n, _e, f in mine:
                gone.addAction(n, lambda f=f: presets.delete(f))

    def _save(self, g) -> None:
        name, ok = QInputDialog.getText(self, "Save look", "Name")
        if ok and name.strip():
            try:
                presets.save(name, [g], "title")
                self.session.status.emit(f"Saved the look {name.strip()}")
            except OSError as e:
                self.session.status.emit(f"The look was not saved: {e.strerror or e}")

    def retarget(self) -> None:
        d = self.editor.definition()
        self.main.set_title(d.name if d else "Title")
        self.editor.refresh()


class CaptionPage(Page):
    def build(self) -> None:
        s = self.session
        sec = self.add(Section("Subtitle", key="caption"))
        sec.add(ParamRow(s, ParamDef("text", "Text", "text", "", animatable=False), self.bind("captions", "text")))
        sec.add(ParamRow(s, frames("duration", "Length", lo=1),
                         OpBinding(s, lambda: self.t.captions, ("duration",), lambda tl, i, v: write_duration(tl, i, v, False)),
                         make=time_field(s), resettable=False))


ALIGN = (("center", "Across the cut"), ("start", "Starts at the cut"), ("end", "Ends at the cut"))


class TransitionPage(Page):
    def build(self) -> None:
        s = self.session
        ids = lambda: (self.t.other,)  # noqa: E731
        sec = self.add(Section("Transition", key="transition"))
        self.type = ChoiceField()
        self.type.edited.connect(self._type)
        sec.add(PlainRow(s, "Look", self.type, on_refresh=self._show))
        sec.add(ParamRow(s, frames("duration", "Length", lo=1),
                         OpBinding(s, ids, ("duration",), self._length, read=lambda o: o.duration), soft=(1, 10_000), slider=False, resettable=False))
        self.align = ChoiceField(ALIGN)
        self.align.edited.connect(self._align)
        self.align_row = sec.add(PlainRow(s, "Position", self.align))
        look = self.settings = self.add(Section("Settings", key="transition_settings", reset=True))
        self.editor = look.add(EffectEditor(s, ids, ()))
        look.reset_requested.connect(self.editor.reset)

    def _found(self) -> tuple[Track, Transition] | tuple[None, None]:
        track, tr = find_owner(self.session.timeline, self.t.other)
        return (track, tr) if isinstance(tr, Transition) else (None, None)

    def _length(self, tl, i: str, v: Any):
        return ops.set_transition_duration(tl, i, int(v), source_len=self.session.project)

    def _show(self) -> None:
        track, tr = self._found()
        if tr is None:
            return
        sound = track.kind == "audio"
        self.type.set_choices((d.id, d.name) for d in registry.all_effects("transition") if d.id.startswith("audio.") == sound)
        self.type.set_value(tr.type)
        self.align_row.setVisible(bool(tr.clip_a and tr.clip_b))
        a = edits.alignment(track, tr)
        self.align.set_choices(ALIGN + ((("custom", "Set by hand"),) if a == "custom" else ()))
        self.align.set_value(a)

    def _type(self, v, _done) -> None:
        self.session.edit_timeline("Change transition", lambda tl: update_owner(tl, self.t.other, lambda x: edits.set_transition_type(x, v)))
        self.retarget()

    def _align(self, v, _done) -> None:
        _track, tr = self._found()
        if tr is not None and v != "custom":
            self.session.edit_timeline("Move transition", lambda tl: ops.set_transition_duration(tl, tr.id, tr.duration, v, self.session.project))

    def retarget(self) -> None:
        self._show()
        self.editor.refresh()
        self.settings.setVisible(bool(self.editor.rows))


class TrackPage(Page):
    def build(self) -> None:
        s = self.session
        ids = lambda: (self.t.other,)  # noqa: E731
        sec = self.add(Section("Track", key="track"))
        sec.add(ParamRow(s, ParamDef("name", "Name", "text", "", animatable=False), self._path("name"), make=_line, resettable=False))
        sec.add(ParamRow(s, ParamDef("color_tag", "Colour", "choice", "", choices=TAG_CHOICES, animatable=False), self._path("color_tag")))
        self.level = self.add(Section("Level", key="track_level"))
        self.level.add(ParamRow(s, VOLUME, self._path("gain_db"), soft=(-60.0, 12.0)))
        self.level.add(ParamRow(s, PAN, self._path("pan")))
        self.stack = self.add(EffectStack(s, self.services, ids, sound=True))

    def _path(self, *path):
        from ..widgets import PathBinding

        return PathBinding(self.session, lambda: (self.t.other,), path)

    def retarget(self) -> None:
        _t, track = find_owner(self.session.timeline, self.t.other)
        sound = isinstance(track, Track) and track.kind == "audio"
        self.level.setVisible(sound)
        self.stack.setVisible(sound and self.stack.has_any())
        if sound:
            self.stack.refresh()


def _line(d: ParamDef):
    from ..widgets import TextField

    return TextField(d.default, live=False)


class _Value(QLabel):
    """Read-only text that can be selected and is shortened in the middle when it does not fit."""

    def __init__(self):
        super().__init__()
        self.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumHeight(20)
        self.full = ""

    def set(self, text: str) -> None:
        self.full = text
        self.setToolTip(text if len(text) > 24 else "")
        self._fit()

    def _fit(self) -> None:
        self.setText(self.fontMetrics().elidedText(self.full, Qt.ElideMiddle, max(10, self.width())))

    def event(self, e) -> bool:
        if e.type() == QEvent.Resize:
            QTimer.singleShot(0, self._fit)
        return super().event(e)


def size_text(n: int) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1000
    return ""


class FactsSection(Section):
    """Label and value lines that hide when they have nothing to say."""

    def __init__(self, session, title: str, key: str, labels):
        super().__init__(title, key=key)
        self.rows.setSpacing(0)
        self.lines = {}
        for label in labels:
            v = _Value()
            row = self.add(PlainRow(session, label, v, tail=8))
            self.lines[label] = (row, v)

    def fill(self, facts: dict[str, str]) -> None:
        for label, (row, v) in self.lines.items():
            text = facts.get(label, "")
            row.setVisible(bool(text))
            if text:
                v.set(text)
        self.setVisible(any(facts.values()))


COLOUR_NAMES = {"bt709": "Rec. 709", "bt601": "Rec. 601", "bt601-625": "Rec. 601", "bt601-525": "Rec. 601", "bt2020": "Rec. 2020", "pq": "HDR, PQ",
                "hlg": "HDR, HLG", "display-p3": "Display P3", "dci-p3": "DCI-P3", "srgb": "sRGB", "rgb": "RGB", "linear": "Linear light",
                "smpte240m": "SMPTE 240M", "fcc": "FCC"}
READINGS = {  # key: (label, choices, tooltip)
    "space": ("Colour space", (("bt709", "Rec. 709"), ("p3", "Display P3"), ("bt2020", "Rec. 2020"), ("pq", "HDR, PQ"), ("hlg", "HDR, HLG")),
              "Set this when the file has no colour tags or wrong ones"),
    "matrix": ("Matrix", (("bt601", "Rec. 601"), ("bt709", "Rec. 709"), ("bt2020", "Rec. 2020")),
               "Greens and reds that are slightly off often mean the wrong matrix"),
    "range": ("Levels", (("video", "Video (16 to 235)"), ("full", "Full (0 to 255)")),
              "Washed out or crushed blacks often mean the wrong levels"),
}
SOUND_LAYOUT = {1: "Mono", 2: "Stereo", 6: "5.1", 8: "7.1"}


class FilePage(Page):
    """What is known about the file behind a clip."""

    def build(self) -> None:
        s = self.session
        self.missing = self.add(note(""))
        self.file = self.add(FactsSection(s, "File", "file", ("Name", "Folder", "Size", "Length", "Starts at", "Used from", "Used to")))
        self.picture = self.add(FactsSection(s, "Picture", "file_picture", ("Codec", "Frame size", "Frame rate", "Pixels", "Rotation", "Transparency")))
        self.colour = self.add(Section("Colour", key="file_colour", reset=True))
        self.colour.reset_requested.connect(lambda: self._read_as(None, ""))
        self.reading: dict[str, tuple[QWidget, ChoiceField]] = {}
        for key, (label, _options, tip) in READINGS.items():
            f = ChoiceField()
            f.edited.connect(lambda v, _d, key=key: self._read_as(key, v))
            self.reading[key] = self.colour.add(PlainRow(s, label, f, tooltip=tip)), f
        self.sound = self.add(FactsSection(s, "Sound", "file_sound", ("Codec", "Channels", "Rate")))

    def retarget(self) -> None:
        tl, p = self.session.timeline, self.session.project
        clips = [c for i in self.t.clips if isinstance(c := find_owner(tl, i)[1], Clip)]
        item = p.media_item(clips[0].media_id) if clips else None
        if item is None:
            return
        gone = not os.path.exists(item.path)
        self.missing.setVisible(gone)
        self.missing.setText("This file is missing. Relink it from the library.")
        v, a, c = item.video, item.audio, clips[0]
        fps = v.fps if v else tl.fps
        n0 = float(c.source_in)
        used = c.duration / float(tl.fps) * abs(edits.mean_speed(c.speed, min(c.duration, 2000)))
        still = item.kind == "image"

        def at(sec: float) -> str:
            return format_tc(round(sec * float(fps)), fps)

        self.file.fill({
            "Name": item.name, "Folder": os.path.dirname(item.path), "Size": size_text(item.file_size) if item.file_size else "",
            "Length": "" if still else at(float(item.duration)), "Starts at": "" if still else item.start_timecode,
            "Used from": "" if still else at(n0 - used if edits.is_reversed(c.speed) else n0),
            "Used to": "" if still else at(n0 if edits.is_reversed(c.speed) else n0 + used),
        })
        par = f", pixels {float(v.pixel_aspect):.3g} wide" if v and v.pixel_aspect != 1 else ""
        self.picture.fill({
            "Codec": v.codec.upper(), "Frame size": f"{v.width} x {v.height}{par}", "Frame rate": "" if still else f"{rate_label(v.fps)} fps",
            "Pixels": f"{v.bit_depth} bit, {v.pix_fmt}" if v.pix_fmt else "", "Rotation": f"{v.rotation}\u00b0" if v.rotation else "",
            "Transparency": "Yes" if v.has_alpha else "",
        } if v else {})
        self._show_reading(item)
        self.sound.fill({"Codec": a.codec.upper(), "Channels": SOUND_LAYOUT.get(a.channels, str(a.channels)), "Rate": f"{a.sample_rate / 1000:g} kHz"} if a else {})


    def _item(self):
        c = find_owner(self.session.timeline, self.t.clips[0])[1] if self.t.clips else None
        return self.session.project.media_item(c.media_id) if isinstance(c, Clip) else None

    def _show_reading(self, item) -> None:
        v = item.video
        self.colour.setVisible(v is not None)
        if v is None:
            return
        now = tags.choices(item)
        found = {"space": f"{COLOUR_NAMES.get(v.transfer, v.transfer)}" if v.transfer in ("pq", "hlg", "linear") else COLOUR_NAMES.get(v.primaries, v.primaries),
                 "matrix": COLOUR_NAMES.get(v.matrix, v.matrix), "range": "full" if v.full_range else "video"}
        for key, (_label, options, _tip) in READINGS.items():
            row, f = self.reading[key]
            row.setVisible(key == "space" or v.matrix not in ("rgb", "gbr"))
            f.set_choices((("", f"From the file ({found[key]})"), *options))
            f.set_value(now.get(key, ""))

    def _read_as(self, key: str | None, value: str) -> None:
        """Believe the person rather than the file's colour tags. It changes every clip made from the file."""
        item = self._item()
        if item is None:
            return
        c = {**tags.choices(item), key: value} if key else {}
        c = {k: x for k, x in c.items() if x}
        meta = {k: x for k, x in item.meta.items() if k != tags.META} | ({tags.META: c} if c else {})
        new = replace(item, meta=meta)
        self.session.apply("Change how colours are read", lambda p: replace(p, media=tuple(new if m.id == new.id else m for m in p.media)))


class TimelinePage(Page):
    """Shown while nothing is selected."""

    def build(self) -> None:
        s = self.session
        here = lambda *path: _Here(s, path)  # noqa: E731
        sec = self.add(Section("Timeline", key="timeline"))
        sec.add(ParamRow(s, ParamDef("name", "Name", "text", "", animatable=False), here("name"), make=_line, resettable=False))
        size = lambda n, v: num(n, "Frame size", v, 16, 16384, 2, "", kind="int", animatable=False)  # noqa: E731
        self.preset = ChoiceField()
        self.preset.edited.connect(self._size)
        sec.add(PlainRow(s, "Format", self.preset, on_refresh=self._show))
        sec.add(PairRow(s, "Frame size", [(size("width", 1920), here("width")), (size("height", 1080), here("height"))], ("W", "H"), resettable=False))
        self.rate, self.length, self.count = _Value(), _Value(), _Value()
        sec.add(PlainRow(s, "Frame rate", self.rate))
        sec.add(PlainRow(s, "Length", self.length))
        sec.add(PlainRow(s, "Clips", self.count))
        more = self.add(Section("Start and background", key="timeline_more"))
        more.add(ParamRow(s, ParamDef("start", "Starts at", "text", "01:00:00:00", animatable=False), _StartTime(s, ("start_timecode",)), make=_line))
        self.drop = more.add(ParamRow(s, ParamDef("drop_frame", "Drop frame", "bool", False, animatable=False,
                                                  tooltip="Timecode that keeps up with the clock at 29.97 and 59.94"), here("drop_frame")))
        more.add(ParamRow(s, ParamDef("background", "Background", "color", (0.0, 0.0, 0.0, 1.0), animatable=False), here("background")))
        out = self.add(Section("Output level", key="timeline_level"))
        out.add(ParamRow(s, VOLUME, here("master_gain_db"), soft=(-60.0, 12.0)))

    def _show(self) -> None:
        tl = self.session.timeline
        if tl is None:
            return
        sizes = tuple((f"{w}x{h}", f"{name}, {w} x {h}") for w, h, name in SIZES)
        now = f"{tl.width}x{tl.height}"
        self.preset.set_choices(sizes if any(now == k for k, _l in sizes) else ((now, "Own size"), *sizes))
        self.preset.set_value(now)
        self.rate.set(f"{rate_label(tl.fps)} fps")
        self.length.set(format_tc(tl.duration, tl.fps, tl.drop_frame))
        self.count.set(str(sum(len(t.clips) for t in tl.tracks)))
        self.drop.setVisible(can_drop(tl.fps))

    def _size(self, v: str, _done) -> None:
        w, h = (int(x) for x in v.split("x"))
        self.session.edit_timeline("Change frame size", lambda tl: replace(tl, width=w, height=h))

    def retarget(self) -> None:
        self._show()


class _Here(OpBinding):
    """A field of the active timeline."""

    def __init__(self, session, path):
        super().__init__(session, ("",), path, self._put)

    def _put(self, tl, _i, v):
        name = self.path[0]
        return tl if getattr(tl, name) == v else replace(tl, **{name: v})


class _StartTime(_Here):
    def _put(self, tl, _i, v):
        try:
            text = format_tc(parse_tc(str(v), tl.fps, tl.drop_frame), tl.fps, tl.drop_frame)
        except ValueError:
            self.session.status.emit("That is not a timecode. Use hours:minutes:seconds:frames.")
            return tl
        return tl if text == tl.start_timecode else replace(tl, start_timecode=text)


__all__ = ["CaptionPage", "EffectsPage", "FilePage", "GeneratorPage", "TimelinePage", "TrackPage", "TransitionPage"]
