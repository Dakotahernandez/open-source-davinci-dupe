"""Ready-made looks: an effect with some of its params set. The browser shows them beside the plain effects.

A look's id is the effect's id, "@" and a name, such as ``title.lower_third@slab``. Projects never
store it: they store the effect and the params.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .titles import CORAL, INK, LOWER, PAPER, TEAL


@dataclass(frozen=True, slots=True)
class Preset:
    """A starting point shown beside the plain effect. ``id`` is the effect's id, "@" and a name."""

    id: str
    name: str
    params: dict[str, Any]

    @property
    def type(self) -> str:
        return self.id.partition("@")[0]


_TITLES: tuple[Preset, ...] = (
    Preset("title.text@headline", "Headline", dict(text="Big news\ntravels far", weight="900", size=170.0, tracking=-28.0, leading=0.98, align="left", caps=False,
                                                     in_anim="words", out_anim="fade", in_time=0.8)),
    Preset("title.text@outline", "Outline", dict(text="OPEN AIR", weight="900", size=190.0, color=(0, 0, 0, 0.0), stroke=3.0, stroke_color=PAPER, tracking=20.0,
                                                   shadow=0.0, in_anim="letters", out_anim="fade", in_time=0.9)),
    Preset("title.text@typed", "Typed", dict(text="Harbour log, day 41", family="Mono", weight="400", size=64.0, tracking=0.0, align="left", box="box",
                                               box_radius=4.0, in_anim="type", out_anim="fade", in_time=1.6, ease="linear")),
    Preset("title.text@social", "Social caption", dict(text="Wait for the\nsecond wave", weight="800", size=92.0, color=INK, box="lines", box_color=PAPER, box_pad=24.0,
                                                          box_radius=16.0, leading=1.42, shadow=0.0, in_anim="zoom", out_anim="fade", in_time=0.3, ease="overshoot")),
    Preset("title.text@elegant", "Quiet serif", dict(text="An evening in June", family="Serif", weight="400", size=104.0, tracking=0.0, in_anim="letters",
                                                       out_anim="fade", in_time=1.8, ease="gentle")),
    Preset("title.text@glow", "Glow", dict(text="after dark", weight="800", size=180.0, color=(1.0, 0.93, 0.8, 1.0), shadow=1.0, shadow_color=(0.98, 0.42, 0.2, 1.0),
                                             shadow_blur=70.0, shadow_distance=0.0, in_anim="fade", out_anim="fade", in_time=0.8)),
    *(Preset(f"title.lower_third@{k}", f"Lower third, {n.lower()}", {"style": k, **extra}) for (k, n), extra in zip(LOWER[1:], (
        {}, {}, {}, {"accent": TEAL}, {"accent": CORAL}), strict=True)),
    Preset("title.callout@card", "Callout card", {"style": "card"}),
    Preset("title.countdown@sweep", "Countdown, sweep", {"style": "sweep"}),
    Preset("title.countdown@plain", "Countdown, number only", {"style": "plain", "size": 420.0}),
    Preset("title.timer@down", "Time left", {"mode": "down", "start": 90.0, "format": "auto", "label": "TIME LEFT", "accent": CORAL}),
    Preset("title.quote@center", "Quote, centred", {"align": "center", "italic": True}),
    Preset("title.chapter@center", "Chapter card, centred", {"style": "center"}),
    Preset("title.chapter@big", "Chapter card, big number", {"style": "big", "accent": TEAL}),
)

_CLEAR = (0.0, 0.0, 0.0, 0.0)
_GENERATORS: tuple[Preset, ...] = (
    Preset("generator.particles@snow", "Snow", dict(look="soft", count=420, size=15.0, vary=0.7, speed=130.0, angle=97.0, spread=16.0, sway=34.0, twinkle=0.0,
                                                    a=(1.0, 1.0, 1.0, 0.95), b=(0.86, 0.92, 1.0, 0.8))),
    Preset("generator.particles@embers", "Embers", dict(look="soft", count=130, size=11.0, vary=0.9, speed=210.0, angle=-82.0, spread=34.0, sway=46.0, twinkle=0.8,
                                                        a=(1.0, 0.72, 0.30, 1.0), b=(1.0, 0.30, 0.08, 1.0))),
    Preset("generator.particles@bokeh", "Soft lights", dict(look="disc", count=26, size=230.0, vary=0.6, soft=0.12, speed=16.0, angle=-60.0, spread=120.0, sway=20.0,
                                                            twinkle=0.7, a=(1.0, 0.70, 0.36, 0.30), b=(0.40, 0.72, 0.85, 0.26))),
    Preset("generator.particles@confetti", "Confetti", dict(look="paper", count=230, size=34.0, vary=0.35, speed=430.0, angle=90.0, spread=20.0, sway=60.0,
                                                            twinkle=0.0, a=(0.98, 0.72, 0.24, 1.0), b=(0.30, 0.52, 0.86, 1.0))),
    Preset("generator.clouds@smoke", "Drifting smoke", dict(kind="smoke", scale=1.6, contrast=1.3, level=0.45, rough=0.55, a=(0.7, 0.7, 0.72, 0.0), b=(0.86, 0.85, 0.84, 0.75),
                                                            drift=(0.12, -0.18))),
    Preset("generator.clouds@ridges", "Ridges", dict(kind="ridges", scale=1.6, contrast=1.1, level=0.35, rough=0.42, detail=5, a=(0.05, 0.09, 0.12, 1.0), b=(0.30, 0.78, 0.72, 1.0))),
    Preset("generator.clouds@static", "Screen static", dict(kind="static", a=(0.03, 0.03, 0.04, 1.0), b=(0.92, 0.94, 0.96, 1.0))),
    Preset("generator.gradient@spot", "Spotlight", dict(shape="radial", count=2, a=(0.98, 0.93, 0.80, 1.0), d=(0.09, 0.08, 0.11, 1.0), smooth=True, center=(0.5, 0.42), size=0.95)),
    Preset("generator.gradient@sweep", "Colour sweep", dict(shape="sweep", count=4, a=(0.92, 0.36, 0.30, 1.0), b=(0.95, 0.72, 0.30, 1.0), c=(0.25, 0.66, 0.62, 1.0),
                                                            d=(0.92, 0.36, 0.30, 1.0), mid1=0.33, mid2=0.67)),
    Preset("generator.gradient@fade", "Dark floor", dict(shape="linear", count=2, a=_CLEAR, d=(0.0, 0.0, 0.0, 0.85), size=0.6, center=(0.5, 0.78))),
    Preset("generator.grid@dots", "Dot grid", dict(dots=True, size=48.0, line=2.0, color=(0.30, 0.31, 0.34, 1.0), back=(0.955, 0.945, 0.915, 1.0))),
    Preset("generator.grid@guide", "Clear grid", dict(back=_CLEAR, color=(1.0, 1.0, 1.0, 0.3), major_color=(1.0, 1.0, 1.0, 0.65), size=90.0)),
    Preset("generator.black_hole@debris", "Black hole with debris", dict(objects=40, seed=4)),
    Preset("generator.gradient_cycle@smooth", "Gradient waves, soft", dict(wrap=False, cycles=0.5, speed=0.25, seed=7)),
    Preset("generator.abstract_flow@bent", "Abstract flow, bent", dict(bend=1.4, scale=0.6, speed=0.4, seed=5)),
)
PRESETS: tuple[Preset, ...] = _TITLES + _GENERATORS
_BY_ID = {p.id: p for p in PRESETS}


def split_id(effect_id: str) -> tuple[str, dict[str, Any]]:
    """The registered effect and the params to start with, for a plain id or a look's id."""
    p = _BY_ID.get(effect_id)
    return (p.type, dict(p.params)) if p else (effect_id.partition("@")[0], {})


def presets_of(effect_type: str) -> tuple[Preset, ...]:
    return tuple(p for p in PRESETS if p.type == effect_type)
