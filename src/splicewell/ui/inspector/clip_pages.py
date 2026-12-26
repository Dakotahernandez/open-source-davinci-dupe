"""Pages for picture and sound clips: placement, opacity, speed, volume, fades and channels."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from PySide6.QtCore import QPoint, QSettings
from PySide6.QtWidgets import QMenu, QPushButton

from ...effects.registry import ParamDef
from ...engine.blend import BLEND_MODES
from ...model import ops
from ...model.params import Animated
from ...model.types import Clip, ClipAudio, Timeline
from ..widgets import BoolField, PairRow, ParamRow, Section
from ..widgets.paths import find_owner, update_owner
from . import edits
from .common import OpBinding, Page, PlainRow, frames, num, time_field, tool, write_fade
from .stack import EffectStack

FAR = 100_000.0
X = num("x", "Position", 0.0, -FAR, FAR, 1.0, "px")
SCALE = num("scale", "Scale", 1.0, -100.0, 100.0, 0.01, "%")
ROTATION = num("rotation", "Rotation", 0.0, -36000.0, 36000.0, 0.1, "deg")
ANCHOR = num("anchor", "Anchor", 0.0, -FAR, FAR, 1.0, "px")
FIT = ParamDef("fit", "Fit", "choice", "fit", choices=(("fit", "Fit inside the frame"), ("fill", "Fill the frame"), ("stretch", "Stretch to the frame"),
                                                       ("none", "Original size")), animatable=False)
CROPS = tuple(num(f"crop_{s}", s.capitalize(), 0.0, 0.0, 1.0, 0.005, "%") for s in ("left", "right", "top", "bottom"))
SOFT = num("crop_soft", "Softness", 0.0, 0.0, 2000.0, 1.0, "px")
OPACITY = num("opacity", "Opacity", 1.0, 0.0, 1.0, 0.01, "%")
BLEND = ParamDef("blend_mode", "Blend mode", "choice", "normal", choices=tuple((m[0], m[1]) for m in BLEND_MODES), animatable=False)
SPEED = num("speed", "Speed", 1.0, -100.0, 100.0, 0.01, "%", "Below zero plays backwards. The clip gets shorter or longer to match")
RETIME = ParamDef("retime_quality", "Smoothing", "choice", "nearest", animatable=False, choices=(
    ("nearest", "Repeat or skip frames"), ("blend", "Blend frames"), ("flow", "Follow the motion")),
    tooltip="How frames in between are made when the speed is not 100%")
VOLUME = num("gain_db", "Volume", 0.0, -100.0, 24.0, 0.1, "dB")
PAN = num("pan", "Pan", 0.0, -1.0, 1.0, 0.01, "%", "Below zero is left, above zero is right")
SHAPE = ParamDef("fade_shape", "Curve", "choice", "equal_power", animatable=False, choices=(
    ("equal_power", "Equal power"), ("linear", "Straight"), ("s_curve", "Smooth")))
PITCH = ParamDef("preserve_pitch", "Keep the pitch", "bool", True, animatable=False, tooltip="Voices stay natural when the speed changes")
CHANNELS = (("auto", "As recorded"), ("mono", "Mix to mono"), ("left", "Left on both sides"), ("right", "Right on both sides"), ("swap", "Swap left and right"))


def write_speed(tl: Timeline, i: str, v: Any, ripple: bool) -> Timeline:
    """Constant speeds change the clip's length. Moving one key of a ramp leaves it alone."""
    _t, c = find_owner(tl, i)
    if not isinstance(c, Clip):
        return tl
    if isinstance(v, Animated):
        ids = [i] + [x.id for t in tl.tracks for x in t.clips if c.link_id and x.link_id == c.link_id and x.id != i]
        for k in ids:
            tl = update_owner(tl, k, lambda o: o if o.speed == v else replace(o, speed=v))
        return tl
    return ops.set_speed(tl, i, v, ripple)


def write_duration(tl: Timeline, i: str, v: Any, ripple: bool, still: bool = False) -> Timeline:
    """Footage is sped up or slowed down to last this long. Titles and stills are simply trimmed."""
    _t, c = find_owner(tl, i)
    v = max(1, int(v))
    if not isinstance(c, Clip) or v == c.duration:
        return tl
    if still or c.kind not in ("media", "compound"):
        return ops.trim(tl, i, "out", v - c.duration, ripple=ripple)
    if isinstance(c.speed, Animated):
        k = c.duration / v
        ramp = Animated(tuple(replace(x, frame=round(x.frame / k), value=x.value * k) for x in c.speed.keys))
        return ops.set_speed(tl, i, ramp, ripple)
    if c.speed == 0:
        return ops.trim(tl, i, "out", v - c.duration, ripple=ripple)
    speed = float(c.speed) * c.duration / v
    return ops.set_speed(tl, i, speed, ripple)


class SpeedSection(Section):
    """Speed, direction, length and ramps for every selected clip that plays a source."""

    def __init__(self, page: Page, sound: bool):
        super().__init__("Speed", key="speed", reset=True, open_=True)
        self.page, s = page, page.session
        self.sound = sound
        self.ripple = QSettings().value("inspector/ripple_speed", True, bool)
        ids = lambda: page.t.retime  # noqa: E731
        self.binding = OpBinding(s, ids, ("speed",), lambda tl, i, v: write_speed(tl, i, v, self.ripple), "Speed")
        self.speed = self.add(ParamRow(s, SPEED, self.binding, soft=(-10.0, 10.0), slider=False))
        self.length = self.add(ParamRow(s, frames("duration", "Length", "Changes the speed so that the same footage lasts this long", lo=1),
                                        OpBinding(s, ids, ("duration",), lambda tl, i, v: write_duration(tl, i, v, self.ripple, self.is_still(i))),
                                        make=time_field(s), resettable=False))
        self.reverse = BoolField()
        self.reverse.edited.connect(self._reverse)
        self.ramp = QPushButton("Add a ramp")
        self.ramp.clicked.connect(self._ramp_menu)
        push = BoolField(self.ripple)
        push.edited.connect(self._set_ripple)
        self.add(PlainRow(s, "Backwards", self.reverse, stretch=False, on_refresh=self._show))
        self.add(PlainRow(s, "Ramp", self.ramp))
        self.push_row = self.add(PlainRow(s, "Push later clips", push, stretch=False, tooltip="Clips after this one move when its length changes"))
        if sound:
            self.add(ParamRow(s, PITCH, page.bind("sound", "audio", "preserve_pitch")))
        else:
            self.add(ParamRow(s, RETIME, page.bind("picture", "retime_quality")))
        self.moving = [w for w in (self.rows.itemAt(i).widget() for i in range(self.rows.count())) if w not in (self.length, self.push_row)]
        self.reset_requested.connect(lambda: self._apply("Reset speed", lambda _p: 1.0))

    def _set_ripple(self, on: bool, _done: bool) -> None:
        self.ripple = on
        QSettings().setValue("inspector/ripple_speed", on)

    def is_still(self, clip_id: str) -> bool:
        _t, c = find_owner(self.page.session.timeline, clip_id)
        item = self.page.session.project.media_item(c.media_id) if isinstance(c, Clip) else None
        return item is not None and item.kind == "image"

    def retarget(self) -> None:
        """A still picture has a length but no speed."""
        ids = self.page.t.retime
        self.setVisible(bool(ids))
        still = bool(ids) and all(self.is_still(i) for i in ids)
        self.set_title("Length" if still else "Speed")
        self.reset_button.setVisible(not still)
        for w in self.moving:
            w.setVisible(not still)

    def _show(self) -> None:
        speeds = [p for p, _f in self.binding.items()]
        back = {edits.is_reversed(p) for p in speeds}
        self.reverse.set_mixed(True) if len(back) > 1 else self.reverse.set_value(bool(back) and back.pop())
        self.ramp.setText("Change the ramp" if any(isinstance(p, Animated) for p in speeds) else "Add a ramp")

    def _apply(self, label: str, fn) -> None:
        ids, s = self.page.t.retime, self.page.session

        def go(tl):
            for i in ids:
                _t, c = find_owner(tl, i)
                if isinstance(c, Clip) and not self.is_still(i):
                    tl = ops.set_speed(tl, i, fn(c), self.ripple)
            return tl

        s.edit_timeline(label, go)

    def _reverse(self, on: bool, _done: bool) -> None:
        self._apply("Play backwards" if on else "Play forwards",
                    lambda c: c.speed if edits.is_reversed(c.speed) == on or c.speed == 0 else edits.reversed_speed(c.speed))

    def set_ramp(self, kind: str) -> None:
        self._apply("Add a speed ramp", lambda c: edits.ramp(kind, c.duration, edits.mean_speed(c.speed, c.duration) or 1.0))

    def _ramp_menu(self) -> None:
        m = QMenu(self)
        for kind, label in edits.RAMPS:
            m.addAction(label, lambda kind=kind: self.set_ramp(kind))
        if any(isinstance(p, Animated) for p, _f in self.binding.items()):
            m.addSeparator()
            m.addAction("Remove the ramp", lambda: self._apply(
                "Remove the speed ramp", lambda c: round(edits.mean_speed(c.speed, c.duration), 4) or 1.0))
        m.exec(self.ramp.mapToGlobal(QPoint(0, self.ramp.height())))
        m.deleteLater()


class VideoPage(Page):
    def build(self) -> None:
        s, b = self.session, self.bind
        pic = "picture"
        place = self.transform = self.add(Section("Transform", key="transform", reset=True, menu=self._transform_menu))
        place.add(PairRow(s, "Position", [(X, b(pic, "transform", a)) for a in ("x", "y")]))
        place.add(PairRow(s, "Scale", [(SCALE, b(pic, "transform", f"scale_{a}")) for a in "xy"], linkable=True))
        place.add(ParamRow(s, ROTATION, b(pic, "transform", "rotation"), soft=(-180.0, 180.0)))
        place.add(PairRow(s, "Anchor", [(ANCHOR, b(pic, "transform", f"anchor_{a}")) for a in "xy"],
                          tooltip="The point that scaling and rotation turn around, from the middle of the picture"))
        place.add(ParamRow(s, FIT, b(pic, "transform", "fit")))
        self.flips = [tool("flip_h", "Mirror left to right", True), tool("flip_v", "Mirror top to bottom", True)]
        for w, name in zip(self.flips, ("flip_h", "flip_v"), strict=True):
            w.clicked.connect(lambda on, name=name: self._flip(name, on))
        place.add(PlainRow(s, "Mirror", *self.flips, on_refresh=self._show_flips, stretch=False))
        place.reset_requested.connect(lambda: self.reset_transform(edits.TRANSFORM, "Reset transform"))

        crop = self.add(Section("Crop", key="crop", reset=True, open_=False))
        for d in CROPS:
            crop.add(ParamRow(s, d, b(pic, "transform", d.id)))
        crop.add(ParamRow(s, SOFT, b(pic, "transform", "crop_soft"), soft=(0.0, 200.0)))
        crop.reset_requested.connect(lambda: self.reset_transform(edits.CROP, "Reset crop"))

        mix = self.add(Section("Opacity", key="opacity", reset=True))
        mix.add(ParamRow(s, OPACITY, b(pic, "opacity")))
        mix.add(ParamRow(s, BLEND, b(pic, "blend_mode")))
        for name, label in (("fade_in", "Fade in"), ("fade_out", "Fade out")):
            mix.add(ParamRow(s, frames(name, label), OpBinding(s, lambda: self.t.picture, (name,), write_fade(name, False)),
                             soft=(0, 10_000), slider=False))
        mix.reset_requested.connect(self._reset_mix)

        self.speed = self.add(SpeedSection(self, sound=False))

    def retarget(self) -> None:
        self.speed.retarget()

    def _each(self, label: str, fn) -> None:
        ids = self.t.picture

        def go(tl):
            for i in ids:
                tl = update_owner(tl, i, fn)
            return tl

        self.session.edit_timeline(label, go)

    def reset_transform(self, names, label: str) -> None:
        self._each(label, lambda c: edits.reset_transform(c, names))

    def _reset_mix(self) -> None:
        self._each("Reset opacity", lambda c: edits.reset_fields(c, ("opacity", "blend_mode", "fade_in", "fade_out")))

    def _flip(self, name: str, on: bool) -> None:
        self._each("Mirror picture", lambda c: replace(c, transform=replace(c.transform, **{name: on})))

    def _show_flips(self) -> None:
        for w, name in zip(self.flips, ("flip_h", "flip_v"), strict=True):
            vals = [p for p, _f in self.bind("picture", "transform", name).items()]
            w.setChecked(bool(vals) and all(vals))

    def _transform_menu(self, m: QMenu) -> None:
        def scaled(k):
            return lambda: self._each("Change scale", lambda c: replace(c, transform=replace(c.transform, scale_x=k, scale_y=k)))

        m.addAction("Centre in the frame", lambda: self._each("Centre picture", lambda c: replace(c, transform=replace(c.transform, x=0.0, y=0.0))))
        for pct in (50, 100, 200):
            m.addAction(f"Scale to {pct}%", scaled(pct / 100))


class AudioPage(Page):
    def build(self) -> None:
        s, b = self.session, self.bind
        level = self.add(Section("Level", key="level", reset=True))
        level.add(ParamRow(s, VOLUME, b("sound", "audio", "gain_db"), soft=(-60.0, 12.0)))
        level.add(ParamRow(s, PAN, b("sound", "audio", "pan")))
        self.channels = ParamRow(s, ParamDef("channel_map", "Channels", "choice", "auto", choices=CHANNELS, animatable=False),
                                 b("sound", "audio", "channel_map"))
        level.add(self.channels)
        level.reset_requested.connect(lambda: self._reset(("gain_db", "pan", "channel_map"), "Reset level"))
        fades = self.add(Section("Fades", key="sound_fades", reset=True))
        for name, label in (("fade_in", "Fade in"), ("fade_out", "Fade out")):
            fades.add(ParamRow(s, frames(name, label), OpBinding(s, lambda: self.t.sound, ("audio", name), write_fade(name, True)),
                               soft=(0, 10_000), slider=False))
        fades.add(ParamRow(s, SHAPE, b("sound", "audio", "fade_shape")))
        fades.reset_requested.connect(lambda: self._reset(("fade_in", "fade_out", "fade_shape"), "Reset fades"))
        self.speed = self.add(SpeedSection(self, sound=True))
        self.stack = self.add(EffectStack(self.session, self.services, lambda: self.t.sound, sound=True))

    def retarget(self) -> None:
        self.speed.retarget()
        n = 0
        for i in self.t.sound:
            _t, c = find_owner(self.session.timeline, i)
            item = self.session.project.media_item(c.media_id) if isinstance(c, Clip) else None
            n = max(n, item.audio.channels if item and item.audio else 0)
        extra = tuple((f"ch{k}", f"Channel {k} on both sides") for k in range(1, n + 1)) if n > 2 else ()
        self.channels.field.set_choices(CHANNELS + extra)
        self.stack.setVisible(bool(self.t.sound) and self.stack.has_any())
        self.stack.refresh()

    def _reset(self, names, label: str) -> None:
        ids, blank = self.t.sound, ClipAudio()

        def go(tl):
            for i in ids:
                tl = update_owner(tl, i, lambda c: replace(c, audio=replace(c.audio, **{n: getattr(blank, n) for n in names})))
            return tl

        self.session.edit_timeline(label, go)


__all__ = ["AudioPage", "SpeedSection", "VideoPage", "write_duration", "write_speed"]
