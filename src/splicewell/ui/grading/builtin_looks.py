"""The looks that come with the app, made from the app's own colour effects.

Each is a short recipe: node after node, effect id to params. ``grade_of`` turns one into a Grade.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...effects import registry
from ...model.types import GRADE_INPUT, EffectInstance, Grade, GradeNode
from . import graph

Recipe = dict[str, dict[str, Any]]


@dataclass(frozen=True)
class Look:
    id: str
    name: str
    about: str
    nodes: tuple[tuple[str, Recipe], ...]  # (label, effects and mattes)


def _wheel(r: float, g: float, b: float, m: float) -> tuple[float, float, float, float]:
    return (r, g, b, m)


LOOKS = (
    Look("dusty_noon", "Dusty noon", "Warm, dry and a little faded, with soft shadows", (
        ("Balance", {"color.primaries": {"temperature": 16.0, "tint": -2.0, "contrast": 1.06, "saturation": 0.82, "lift": _wheel(0.012, 0.004, -0.012, 0.015)}}),
        ("Tone", {"color.split_tone": {"shadow_color": (0.42, 0.40, 0.30, 1.0), "highlight_color": (0.66, 0.52, 0.34, 1.0), "amount": 0.35},
                  "color.film": {"contrast": 0.35, "fade": 0.12, "shadow_desat": 0.2, "highlight_desat": 0.35}}),
    )),
    Look("cold_harbour", "Cold harbour", "Steel blue shadows, quiet colours and firm contrast", (
        ("Balance", {"color.primaries": {"temperature": -16.0, "tint": 1.0, "contrast": 1.14, "saturation": 0.72, "offset": _wheel(0.0, 0.0, 0.0, -0.015)}}),
        ("Tone", {"color.split_tone": {"shadow_color": (0.16, 0.36, 0.50, 1.0), "highlight_color": (0.50, 0.54, 0.56, 1.0), "amount": 0.32, "balance": 0.45}}),
    )),
    Look("lantern_street", "Lantern street", "Night streets: teal shadows under amber lights", (
        ("Balance", {"color.primaries": {"contrast": 1.16, "pivot": 0.36, "saturation": 0.98, "shadows": -14.0, "temperature": -5.0}}),
        ("Tone", {"color.split_tone": {"shadow_color": (0.08, 0.42, 0.46, 1.0), "highlight_color": (0.78, 0.50, 0.22, 1.0), "amount": 0.36, "balance": 0.42}}),
        ("Greens", {"color.hue_curves": {"hue_sat": ((0.07, 0.45), (0.24, 0.40), (0.36, 0.30), (0.50, 0.50), (0.90, 0.48))}}),
    )),
    Look("garden_tea", "Garden tea", "Bright and airy, soft greens and clean skin", (
        ("Lift", {"color.primaries": {"contrast": 0.94, "gamma": _wheel(1.0, 1.0, 1.0, 1.14), "shadows": 14.0, "highlights": -12.0, "color_boost": 14.0, "temperature": 3.0}}),
        ("Greens", {"color.hue_curves": {"hue_hue": ((0.12, 0.5), (0.28, 0.47), (0.44, 0.5)), "hue_sat": ((0.12, 0.5), (0.28, 0.40), (0.44, 0.47), (0.75, 0.47))},
                    "color.film": {"contrast": 0.1, "fade": 0.08, "shadow_desat": 0.1, "highlight_desat": 0.2}}),
    )),
    Look("old_postcard", "Old postcard", "Faded print colours with cream whites", (
        ("Fade", {"color.primaries": {"saturation": 0.74, "contrast": 0.92, "temperature": 7.0},
                  "color.curves": {"red": ((0.0, 0.05), (0.5, 0.53), (1.0, 0.97)), "green": ((0.0, 0.035), (0.5, 0.505), (1.0, 0.94)),
                                   "blue": ((0.0, 0.10), (0.5, 0.48), (1.0, 0.82))}}),
        ("Print", {"color.film": {"contrast": 0.3, "fade": 0.28, "shadow_desat": 0.25, "highlight_desat": 0.15}}),
    )),
    Look("copper_and_sea", "Copper and sea", "Skin turns to copper while the rest leans to sea blue", (
        ("Base", {"color.primaries": {"contrast": 1.1, "saturation": 1.05}}),
        ("Hues", {"color.hue_curves": {"hue_hue": ((0.02, 0.51), (0.08, 0.5), (0.20, 0.44), (0.34, 0.60), (0.50, 0.52), (0.62, 0.45), (0.85, 0.5)),
                                       "hue_sat": ((0.07, 0.58), (0.22, 0.42), (0.36, 0.38), (0.52, 0.56), (0.66, 0.46), (0.86, 0.40))},
                  "color.split_tone": {"shadow_color": (0.10, 0.40, 0.48, 1.0), "highlight_color": (0.62, 0.52, 0.42, 1.0), "amount": 0.25}}),
    )),
    Look("first_snow", "First snow", "Cool, pale and clean, with gentle blacks", (
        ("Cool", {"color.primaries": {"temperature": -8.0, "gamma": _wheel(0.99, 1.0, 1.02, 1.12), "saturation": 0.78, "contrast": 0.98, "highlights": 8.0}}),
        ("Tone", {"color.film": {"contrast": 0.2, "fade": 0.14, "shadow_desat": 0.35, "highlight_desat": 0.5}}),
    )),
    Look("late_orchard", "Late orchard", "Golden evening light and deep, warm greens", (
        ("Warm", {"color.primaries": {"temperature": 22.0, "tint": 3.0, "contrast": 1.08, "gain": _wheel(1.02, 1.0, 0.95, 1.02), "color_boost": 12.0}}),
        ("Greens", {"color.hue_curves": {"hue_hue": ((0.12, 0.5), (0.27, 0.42), (0.44, 0.48), (0.7, 0.5)), "hue_lum": ((0.12, 0.5), (0.30, 0.44), (0.48, 0.5))},
                    "color.split_tone": {"shadow_color": (0.36, 0.30, 0.34, 1.0), "highlight_color": (0.74, 0.54, 0.26, 1.0), "amount": 0.24}}),
    )),
    Look("quiet_archive", "Quiet archive", "Black and white with a full, even scale", (
        ("Mix", {"color.black_white": {"red": 0.42, "green": 0.46, "blue": 0.12}}),
        ("Tone", {"color.film": {"contrast": 0.45, "fade": 0.05}}),
    )),
    Look("ink_and_silver", "Ink and silver", "Hard black and white: dark skies, bright skin", (
        ("Mix", {"color.black_white": {"red": 0.78, "green": 0.36, "blue": -0.14}}),
        ("Tone", {"color.primaries": {"contrast": 1.2, "pivot": 0.52, "midtone_detail": 25.0, "highlights": -14.0},
                  "color.split_tone": {"shadow_color": (0.40, 0.44, 0.50, 1.0), "highlight_color": (0.52, 0.50, 0.47, 1.0), "amount": 0.2}}),
    )),
    Look("neon_rain", "Neon rain", "Violet shadows, cyan highlights and strong colour", (
        ("Base", {"color.primaries": {"contrast": 1.18, "pivot": 0.38, "saturation": 1.18, "temperature": -6.0}}),
        ("Tone", {"color.split_tone": {"shadow_color": (0.36, 0.14, 0.62, 1.0), "highlight_color": (0.30, 0.62, 0.72, 1.0), "amount": 0.36, "balance": 0.5},
                  "color.soft_clip": {"high_knee": 0.82, "high_peak": 1.4, "low_knee": 0.05, "low_floor": -0.12}}),
    )),
    Look("paper_moon", "Paper moon", "A dreamy edge fall-off around a soft, rosy middle", (
        ("Rose", {"color.primaries": {"temperature": 5.0, "tint": 7.0, "contrast": 0.95, "saturation": 0.88, "midtone_detail": -30.0},
                  "color.film": {"contrast": 0.25, "fade": 0.16, "shadow_desat": 0.1, "highlight_desat": 0.3}}),
        ("Edges", {"color.exposure": {"stops": -0.75},
                   "matte.shape": {"width": 0.95, "height": 1.05, "soft_in": 0.32, "soft_out": 0.28, "invert": True}}),
    )),
)


def grade_of(look: Look) -> Grade:
    """The look as a grade. Ids are fixed, so take ``graph.fresh`` of it before it goes into a project."""
    nodes, prev = [], GRADE_INPUT
    for i, (label, recipe) in enumerate(look.nodes):
        nid = f"{look.id}.{i}"
        fx = [EffectInstance(t, p, id=f"{nid}.{t}") for t, p in recipe.items() if registry.get(t)]
        nodes.append(GradeNode(nid, label, effects=tuple(e for e in fx if not e.type.startswith("matte.")),
                               matte=tuple(e for e in fx if e.type.startswith("matte.")), inputs=(prev,)))
        prev = nid
    return graph.auto_layout(Grade(tuple(nodes)))
