"""Titles: text, lower thirds, credits, callouts, timers and cards.

A title is a function that draws on a :class:`Stage` from its params and a :class:`Phase`, which
says how far the entry and the exit have come. When both are at rest the picture is made once and
handed out again for every frame.

Type sizes are for a frame whose short side is 1080 and scale with the timeline.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainterPath, QPen, QPolygonF

from ..text import fonts
from ..text.layout import REF, Block, Glyph, layout
from ..text.stage import (
    PictureCache,
    Shadow,
    Stage,
    Unit,
    fill_rect,
    freeze,
    line,
    paint_block,
    pictures,
    qcolor,
)
from .registry import EffectDef, ParamDef, register

PAPER = (0.965, 0.95, 0.915, 1.0)
INK = (0.075, 0.08, 0.09, 1.0)
MARIGOLD = (0.925, 0.64, 0.235, 1.0)
TEAL = (0.24, 0.68, 0.63, 1.0)
CORAL = (0.89, 0.37, 0.29, 1.0)


# ---------------------------------------------------------------- time


def _overshoot(t: float) -> float:
    c = 1.4
    return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2


EASES: dict[str, Callable[[float], float]] = {
    "smooth": lambda t: 1 - (1 - t) ** 3,
    "snappy": lambda t: 1.0 if t >= 1 else (1 - 2 ** (-10 * t)) / (1 - 2**-10),
    "gentle": lambda t: 0.5 - 0.5 * math.cos(math.pi * t),
    "overshoot": _overshoot,
    "linear": lambda t: t,
}
EASE_CHOICES = (("smooth", "Smooth"), ("snappy", "Snappy"), ("gentle", "Gentle"), ("overshoot", "Overshoot"), ("linear", "Even"))


def clamp(t: float) -> float:
    return min(max(t, 0.0), 1.0)


@dataclass(frozen=True, slots=True)
class Phase:
    """Entry and exit, each 0 (gone) to 1 (at rest), before easing."""

    a: float
    b: float
    ease: Callable[[float], float]
    seconds: float
    total: float  # clip length in seconds
    frame: float
    duration: int

    @property
    def rest(self) -> bool:
        return self.a >= 1 and self.b >= 1

    def part(self, start: float = 0.0, end: float = 1.0) -> float:
        """Eased progress of one piece that moves during ``start..end`` of the entry.

        On the way out the pieces leave in the opposite order.
        """
        def seg(t):
            return self.ease(clamp((t - start) / max(end - start, 1e-6)))

        return seg(self.a) if self.b >= 1 else min(seg(self.a), seg(self.b))

    def fade(self, start: float = 0.0, end: float = 1.0) -> float:
        return clamp(min(clamp((t - start) / max(end - start, 1e-6)) for t in (self.a, self.b)))


def phase(p: dict[str, Any], ctx) -> Phase:
    fps = float(ctx.fps)
    dur = max(int(ctx.duration), 1)
    f = min(max(float(ctx.frame), 0.0), dur - 1)
    n_in, n_out = max(p.get("in_time", 0.0), 0.0) * fps, max(p.get("out_time", 0.0), 0.0) * fps
    if n_in + n_out > dur:
        n_in, n_out = n_in * dur / (n_in + n_out), n_out * dur / (n_in + n_out)
    a = clamp((f + 1) / (n_in + 1)) if n_in >= 0.5 and f < n_in else 1.0
    b = clamp((dur - f) / (n_out + 1)) if n_out >= 0.5 and f >= dur - n_out else 1.0
    return Phase(a, b, EASES.get(p.get("ease", "smooth"), EASES["smooth"]), f / fps, dur / fps, f, dur)


_moving = PictureCache(64 << 20)


def title(id: str, name: str, params: tuple[ParamDef, ...], description: str = "", tags: tuple[str, ...] = (),
          always_moves: bool = False):
    """Register ``draw(stage, p, phase)`` as a title."""
    def wrap(draw):
        def cpu(_img, p, ctx):
            if not fonts.ready():
                return np.zeros((ctx.height, ctx.width, 4), np.float32)
            ph = phase(p, ctx)
            still = ph.rest and not always_moves
            key = (id, freeze(p), ctx.width, ctx.height, round(ctx.scale, 6), None if still else (ph.frame, ph.duration, ctx.fps))

            def make():
                st = Stage(ctx)
                draw(st, p, ph)
                return st.result()

            return (pictures if still else _moving).get(key, make)

        register(EffectDef(id, name, "title", params, cpu=cpu, description=description, tags=("text", *tags)))
        return draw

    return wrap


# ---------------------------------------------------------------- params

ALIGN = (("left", "Left"), ("center", "Centre"), ("right", "Right"))
MOTIONS = (("none", "None"), ("fade", "Fade"), ("slide_left", "Slide from the left"), ("slide_right", "Slide from the right"),
           ("rise", "Rise"), ("drop", "Drop"), ("zoom", "Zoom"), ("wipe", "Wipe"), ("type", "Typewriter"),
           ("words", "Word by word"), ("letters", "Letter by letter"))
SIZE_TIP = "Measured on a frame 1080 lines high, so it looks the same at any timeline size"


def text(id: str, label: str, default: str, group: str = "Text") -> ParamDef:
    return ParamDef(id, label, "text", default, animatable=False, group=group)


def choice(id: str, label: str, default: str, choices, group: str = "", tip: str = "") -> ParamDef:
    return ParamDef(id, label, "choice", default, choices=tuple(choices), animatable=False, group=group, tooltip=tip)


def font(id: str = "family", label: str = "Font", default: str = "Sans", group: str = "Type") -> ParamDef:
    return ParamDef(id, label, "font", default, animatable=False, group=group)


def size(id: str, label: str, default: float, group: str = "Type", hi: float = 600.0) -> ParamDef:
    return ParamDef(id, label, "float", default, 1.0, hi, 1.0, "pt", group=group, tooltip=SIZE_TIP)


def colour(id: str, label: str, default, group: str = "Colours") -> ParamDef:
    return ParamDef(id, label, "color", default, group=group)


def switch(id: str, label: str, default: bool, group: str = "") -> ParamDef:
    return ParamDef(id, label, "bool", default, animatable=False, group=group)


def number(id, label, default, lo, hi, step=0.01, unit="", group="", tip="", anim=True) -> ParamDef:
    return ParamDef(id, label, "float", default, lo, hi, step, unit, animatable=anim, group=group, tooltip=tip)


def timing(in_time: float = 0.8, out_time: float = 0.5, ease: str = "smooth") -> tuple[ParamDef, ...]:
    return (
        number("in_time", "Entry", in_time, 0, 10, 0.05, "s", "Animation", "Seconds it takes to come in. 0 for none.", False),
        number("out_time", "Exit", out_time, 0, 10, 0.05, "s", "Animation", "Seconds it takes to leave. 0 for none.", False),
        choice("ease", "Easing", ease, EASE_CHOICES, "Animation"),
    )


POS = "Position"


# ---------------------------------------------------------------- shared drawing


def _sh(st: Stage, strength: float = 0.55, blur: float = 14, dy: float = 3) -> Shadow:
    """A quiet shadow that keeps text readable over a busy picture."""
    return Shadow((0, 0, 0, strength), 0, dy * st.u, blur * st.u)


def _balanced(txt: str, size_px: float, width: float, even: bool = True, **font_kw) -> Block:
    """Wrap to ``width``, then narrow the box as far as the same number of lines allows."""
    wrap = max(width / max(size_px, 1e-3), 0.2)
    block = layout(txt, wrap=wrap, **font_kw)
    if not even or len(block.lines) < 2 or len(block.lines) == txt.count("\n") + 1:
        return block
    lo, hi, n = wrap / 2, wrap, len(block.lines)
    for _ in range(6):
        mid = (lo + hi) / 2
        if len(layout(txt, wrap=mid, **font_kw).lines) > n:
            lo = mid
        else:
            hi = mid
    return layout(txt, wrap=hi, **font_kw)


def _fit(block: Block, size_px: float, room: float) -> float:
    """The size, made smaller where the text would not fit in ``room``."""
    w = block.width * size_px / REF
    return size_px if w <= room or w <= 0 else size_px * room / w


def _units(p, ph: Phase, block: Block, size_px: float):
    """The movement of single letters or words, or None when the block moves as one."""
    kinds = {"type", "words", "letters"}
    moves = [(k, t) for k, t in ((p["in_anim"], ph.a), (p["out_anim"], ph.b)) if k in kinds and t < 1]
    if not moves:
        return None

    def unit(g: Glyph) -> Unit:
        alpha, dy, scale = 1.0, 0.0, 1.0
        for k, t in moves:
            if k == "type":
                alpha *= g.char < math.floor(t * block.chars + 1e-6)
                continue
            i, n, span = (g.word, block.words, 0.5) if k == "words" else (g.char, block.chars, 0.35)
            start = i / max(n - 1, 1) * (1 - span)
            x = clamp((t - start) / span)
            e = ph.ease(x)
            alpha *= clamp(x * 1.6)
            dy += (1 - e) * size_px * (0.35 if k == "words" else 0.5)
            if k == "letters":
                scale *= 0.7 + 0.3 * e
        return Unit(alpha, 0.0, dy, scale)

    return unit


def _group_motion(st: Stage, p, ph: Phase):
    """(opacity, dx, dy, scale, wipe 0..1) for the whole block."""
    alpha, dx, dy, scale, wipe = 1.0, 0.0, 0.0, 1.0, 1.0
    for k, t in ((p["in_anim"], ph.a), (p["out_anim"], ph.b)):
        if t >= 1 or k in ("none", "type", "words", "letters"):
            continue
        e = ph.ease(t)
        if k == "wipe":
            wipe = min(wipe, e)
            continue
        alpha *= clamp(t if k == "fade" else t * 1.8)
        far = (1 - e) * min(st.tw, st.th) * 0.14
        if k == "slide_left":
            dx -= far
        elif k == "slide_right":
            dx += far
        elif k == "rise":
            dy += far * 0.6
        elif k == "drop":
            dy -= far * 0.6
        elif k == "zoom":
            scale *= 0.8 + 0.2 * e
    return alpha, dx, dy, scale, wipe


# ---------------------------------------------------------------- plain text


def _text_params(**d) -> tuple[ParamDef, ...]:
    g = dict(text="Your title", family="Sans", weight="700", italic=False, size=110.0, color=PAPER, tracking=-10.0, leading=1.12,
             align="center", caps=False, pos=(0.5, 0.5), width=0.84, anchor="middle", stroke=0.0, stroke_color=INK, shadow=0.35,
             shadow_color=(0, 0, 0, 1.0), shadow_blur=22.0, shadow_distance=5.0, shadow_angle=90.0, box="none",
             box_color=(0.075, 0.08, 0.09, 0.82), box_pad=26.0, box_radius=8.0, opacity=1.0, in_anim="none", out_anim="none",
             in_time=0.6, out_time=0.4, ease="smooth")
    g.update(d)
    return (
        text("text", "Text", g["text"]),
        font(default=g["family"]),
        choice("weight", "Weight", g["weight"], fonts.WEIGHTS, "Type"),
        switch("italic", "Italic", g["italic"], "Type"),
        switch("caps", "All capitals", g["caps"], "Type"),
        size("size", "Size", g["size"]),
        colour("color", "Colour", g["color"], "Type"),
        number("tracking", "Letter spacing", g["tracking"], -200, 1000, 1, "", "Type", "Thousandths of the type size"),
        number("leading", "Line spacing", g["leading"], 0.5, 3, 0.01, "x", "Type"),
        choice("align", "Align", g["align"], ALIGN, "Type"),
        ParamDef("pos", "Position", "point", g["pos"], 0, 1, 0.005, group=POS, tooltip="Centre of the text box, as a share of the frame"),
        number("width", "Box width", g["width"], 0.05, 1.5, 0.01, "", POS, "Text wraps at this share of the frame's width"),
        choice("anchor", "Grows from", g["anchor"], (("top", "Top"), ("middle", "Middle"), ("bottom", "Bottom")), POS),
        switch("even", "Even line lengths", True, POS),
        number("stroke", "Width", g["stroke"], 0, 60, 0.5, "pt", "Outline"),
        colour("stroke_color", "Outline colour", g["stroke_color"], "Outline"),
        number("shadow", "Strength", g["shadow"], 0, 1, 0.01, "", "Shadow"),
        colour("shadow_color", "Shadow colour", g["shadow_color"], "Shadow"),
        number("shadow_blur", "Softness", g["shadow_blur"], 0, 200, 1, "pt", "Shadow"),
        number("shadow_distance", "Distance", g["shadow_distance"], 0, 300, 1, "pt", "Shadow"),
        number("shadow_angle", "Direction", g["shadow_angle"], -360, 360, 1, "deg", "Shadow", "90 is straight down"),
        choice("box", "Background", g["box"], (("none", "None"), ("box", "One box"), ("lines", "Behind each line")), "Background"),
        colour("box_color", "Box colour", g["box_color"], "Background"),
        number("box_pad", "Padding", g["box_pad"], 0, 300, 1, "pt", "Background"),
        number("box_radius", "Corner radius", g["box_radius"], 0, 300, 1, "pt", "Background"),
        number("opacity", "Opacity", g["opacity"], 0, 1, 0.01, "", "Background"),
        choice("in_anim", "Comes in", g["in_anim"], MOTIONS, "Animation"),
        choice("out_anim", "Goes out", g["out_anim"], MOTIONS, "Animation"),
        *timing(g["in_time"], g["out_time"], g["ease"]),
    )


def draw_text(st: Stage, p: dict[str, Any], ph: Phase) -> None:
    u = st.u
    txt = p["text"].upper() if p["caps"] else p["text"]
    if not txt.strip():
        return
    px = max(p["size"] * u, 0.5)
    block = _balanced(txt, px, p["width"] * st.tw, p.get("even", True) and p["align"] == "center", family=p["family"],
                      weight=int(p["weight"]), italic=p["italic"], tracking=p["tracking"], leading=p["leading"])
    k = px / REF
    cx, cy = p["pos"][0] * st.tw, p["pos"][1] * st.th
    half = p["width"] * st.tw / 2
    x = {"left": cx - half, "center": cx, "right": cx + half}[p["align"]]
    h = block.height * k
    base = {"top": cy, "middle": cy - h / 2, "bottom": cy - h}[p["anchor"]] + block.cap * k
    alpha, dx, dy, scale, wipe = _group_motion(st, p, ph)
    x, base = x + dx, base + dy
    if scale != 1:
        x, base, px, k, h = cx + (x - cx) * scale, cy + (base - cy) * scale, px * scale, k * scale, h * scale
    alpha *= p["opacity"]
    pad = p["box_pad"] * u * scale
    w = block.width * k
    left = x - {"left": 0, "center": w / 2, "right": w}[p["align"]]
    mask = None
    if wipe < 1:
        edge = left - pad * 1.6 + (w + 3.2 * pad) * wipe
        soft = max(px * 0.12, 1)

        def mask(xs, _ys):
            return np.clip((edge - xs) / soft + 0.5, 0, 1)

    if p["box"] != "none":
        # The box arrives whole while letters or words are still coming in.
        low = block.descent * k * 0.55
        r = p["box_radius"] * u * scale
        boxes = []
        if p["box"] == "box":
            boxes.append((left - pad * 1.25, base - block.cap * k - pad, left + w + pad * 1.25, base - block.cap * k + h + max(pad, low * 1.4)))
        else:
            for ln in block.lines:
                if ln.width:
                    lw = ln.width * k
                    ll = x - {"left": 0, "center": lw / 2, "right": lw}[p["align"]]
                    y = base + ln.y * k
                    boxes.append((ll - pad, y - block.cap * k - pad * 0.72, ll + lw + pad, y + max(pad * 0.72, low * 1.3)))
        area = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)) if boxes else None
        if area:
            fade = min(ph.fade(0, 0.4) if _units(p, ph, block, px) else 1.0, 1.0)
            c = p["box_color"]
            with st.layer(area, opacity=alpha * fade * c[3], mask=mask) as q:
                for b in boxes:  # solid here and see-through as a layer, so overlaps do not darken
                    fill_rect(q, *b, (*c[:3], 1.0), r)
    ang = math.radians(p["shadow_angle"])
    d = p["shadow_distance"] * u * scale
    sc = p["shadow_color"]
    shadow = Shadow((*sc[:3], sc[3] * p["shadow"]), math.cos(ang) * d, math.sin(ang) * d, p["shadow_blur"] * u * scale) if p["shadow"] > 0 else None
    st.text(block, x, base, px, p["color"], p["align"], p["stroke"] * u * scale, p["stroke_color"], _units(p, ph, block, px),
            opacity=alpha, shadow=shadow, mask=mask)


title("title.text", "Text", _text_params(), "Any text, with outline, shadow, box and movement")(draw_text)


SUB_LOOKS = (("outline", "Outline"), ("box", "Box"), ("lines", "Box behind each line"), ("plain", "Soft shadow"))


def subtitle_params() -> tuple[ParamDef, ...]:
    return (
        text("text", "Text", "Words that are being spoken\ngo here, two lines at most"),
        choice("look", "Look", "outline", SUB_LOOKS, "Type"),
        font(),
        choice("weight", "Weight", "600", fonts.WEIGHTS, "Type"),
        size("size", "Size", 50.0, hi=300),
        colour("color", "Colour", (1.0, 1.0, 1.0, 1.0), "Type"),
        colour("back", "Box colour", (0.03, 0.03, 0.04, 0.78), "Type"),
        choice("place", "Place", "bottom", (("bottom", "Bottom"), ("middle", "Middle"), ("top", "Top")), POS),
        number("margin", "Distance from the edge", 0.075, 0, 0.45, 0.005, "", POS),
        number("width", "Widest line", 0.8, 0.2, 1, 0.01, "", POS),
    )


_TAG = re.compile(r"</?[a-zA-Z][^<>]*>|\{\\[^}]*\}")


@title("title.subtitle", "Subtitle", subtitle_params(), "One subtitle, in the style that subtitle tracks use", ("caption",))
def draw_subtitle(st: Stage, p, ph: Phase) -> None:
    raw = p["text"].strip()
    txt = _TAG.sub("", raw).strip()
    if not txt:
        return
    look = p["look"]
    full = {d.id: d.default for d in _text_params()}
    y = {"bottom": 1 - p["margin"], "middle": 0.5, "top": p["margin"]}[p["place"]]
    full.update(
        text=txt, family=p["family"], weight=p["weight"], size=p["size"], color=p["color"], tracking=0.0, leading=1.25,
        italic=raw.lower().startswith("<i>") and raw.lower().endswith("</i>"), pos=(0.5, y), width=p["width"],
        anchor={"bottom": "bottom", "middle": "middle", "top": "top"}[p["place"]], even=True,
        stroke=max(p["size"] * 0.055, 1.5) if look == "outline" else 0.0, stroke_color=(0.02, 0.02, 0.025, 1.0),
        shadow={"outline": 0.35, "plain": 0.85}.get(look, 0.0), shadow_blur=p["size"] * 0.2, shadow_distance=p["size"] * 0.03,
        box=look if look in ("box", "lines") else "none", box_color=p["back"], box_pad=p["size"] * 0.42, box_radius=p["size"] * 0.12,
        in_anim="none", out_anim="none",
    )
    draw_text(st, full, ph)


# ---------------------------------------------------------------- lower thirds

LOWER = (("marker", "Marker"), ("slab", "Slab"), ("hairline", "Hairline"), ("pill", "Pill"), ("brackets", "Brackets"), ("slant", "Slant"))


@title("title.lower_third", "Lower third", (
    text("name", "Name", "Avery Linden"),
    text("role", "Role", "Boat builder, third generation"),
    choice("style", "Style", "marker", LOWER, "Look"),
    choice("side", "Side", "left", (("left", "Left"), ("right", "Right")), "Look"),
    size("size", "Size", 58.0, "Look", 300),
    font(group="Look"),
    colour("accent", "Accent", MARIGOLD),
    colour("color", "Text", PAPER),
    colour("plate", "Plate", INK),
    ParamDef("margin", "Margin", "point", (0.065, 0.12), 0, 0.5, 0.005, group=POS, tooltip="From the side and from the bottom, as a share of the frame"),
    *timing(0.9, 0.6, "snappy"),
), "A name and a role in the lower part of the frame, in six styles", ("name", "interview", "strap"))
def draw_lower(st: Stage, p, ph: Phase) -> None:
    u, style = st.u, p["style"]
    right = p["side"] == "right"
    fam = "Serif" if style == "hairline" and p["family"] == "Sans" else p["family"]
    name, role = p["name"].strip(), p["role"].strip()
    looks = {  # weight and tracking of the name, then size share, weight, tracking and capitals of the role
        "marker": (700, -8, 0.52, 400, 6, False), "slab": (800, -6, 0.48, 500, 10, False),
        "hairline": (400, -2, 0.36, 600, 190, True), "pill": (700, -4, 0.78, 400, 0, False),
        "brackets": (300, 30, 0.40, 600, 140, True), "slant": (800, 4, 0.46, 600, 40, True),
    }[style]
    s1 = p["size"] * u
    s2 = s1 * looks[2]
    a = layout(name.upper() if style == "slant" else name, fam, looks[0], style == "slant", looks[1])
    b = layout(role.upper() if looks[5] else role, "Sans" if style == "hairline" and p["family"] == "Sans" else p["family"], looks[3], style == "slant", looks[4])
    mx, my = p["margin"][0] * st.tw, p["margin"][1] * st.th
    room = st.tw - 2 * mx - 1.6 * s1
    joined = (a.width * s1 + b.width * s2) / REF + s1 * 1.2 if style == "pill" else 0
    k = min(1.0, room / max(a.width * s1 / REF, b.width * s2 / REF, joined, 1))
    s1, s2 = s1 * k, s2 * k
    wa, wb, ca, cb = a.width * s1 / REF, b.width * s2 / REF, a.cap * s1 / REF, b.cap * s2 / REF
    ha, hb = a.height * s1 / REF, b.height * s2 / REF
    bottom = st.th - my
    edge = st.tw - mx if right else mx
    sg = -1 if right else 1  # into the frame
    align = "right" if right else "left"
    acc, ink, plate = p["accent"], p["color"], p["plate"]
    dark = (0.07, 0.07, 0.08, 1.0) if _luma(acc) > 0.45 else (1.0, 1.0, 1.0, 1.0)

    def box(near: float, far: float, t: float, b_: float) -> tuple[float, float, float, float]:
        """A box from ``near`` to ``far``, both measured from the edge into the frame."""
        x0, x1 = edge + sg * near, edge + sg * far
        return min(x0, x1), t, max(x0, x1), b_

    def past(at: float):
        """Only what lies beyond ``at``: text comes out from behind something."""
        lim = edge + sg * at
        return lambda xs, _ys: np.clip((xs - lim) * sg * st.s + 0.5, 0, 1)

    if style == "marker":
        gap = ca * 0.62 if name and role else 0
        total = ha + gap + hb
        pad = ca * 0.28
        top = bottom - total - 2 * pad
        grow = ph.part(0, 0.5)
        bar = 0.13 * s1
        mid = (top + bottom) / 2
        with st.layer(box(0, bar, top, bottom), shadow=_sh(st, 0.4, 12)) as q:
            fill_rect(q, *box(0, bar, mid - (mid - top) * grow, mid + (bottom - mid) * grow), acc)
        x = edge + sg * (bar + s1 * 0.36)
        for blk, sz, y, col, t0 in ((a, s1, top + pad + ca, ink, 0.18), (b, s2, top + pad + ha + gap + cb, (*ink[:3], ink[3] * 0.86), 0.32)):
            t = ph.part(t0, t0 + 0.68)
            w = blk.width * sz / REF
            st.text(blk, x - sg * (1 - t) * (w * 0.6 + s1), y, sz, col, align, mask=past(bar) if t != 1 else None, shadow=_sh(st))
    elif style == "slab":
        px, py = s1 * 0.42, s1 * 0.36
        h1, h2 = ha + 2 * py, (hb + 2 * py * 0.72) if role else 0
        top = bottom - h1 - h2
        t1, t2 = ph.part(0, 0.62), ph.part(0.2, 0.85)
        if role and t2 > 0:
            st.rect(*box(0, (wb + 2 * px) * t2, top + h1, bottom), plate, shadow=_sh(st, 0.3, 18, 6))
            st.text(b, edge + sg * px, top + h1 + py * 0.72 + cb, s2, ink, align, mask=_until(edge + sg * (wb + 2 * px) * t2, sg, st))
        if name and t1 > 0:
            st.rect(*box(0, (wa + 2 * px) * t1, top, top + h1), acc, shadow=_sh(st, 0.3, 18, 6))
            tt = ph.part(0.15, 0.8)
            st.text(a, edge + sg * px, top + py + ca + (1 - tt) * h1, s1, dark, align,
                    mask=lambda xs, ys: np.clip((top + h1 - ys) * st.s + 0.5, 0, 1) * _until(edge + sg * (wa + 2 * px) * t1, sg, st)(xs, ys))
    elif style == "hairline":
        rule = max(1.6 * u, s1 * 0.028)
        g1, g2 = s1 * 0.42, s1 * 0.36
        y2 = bottom
        yr = y2 - hb - g2
        y1 = yr - g1 - ha + ca
        w = max(wa, wb, s1 * 4)
        t = ph.part(0, 0.7)
        st.rect(*box(0, w * t, yr - rule / 2, yr + rule / 2), acc, shadow=_sh(st, 0.5, 8, 1))
        t1, t2 = ph.part(0.25, 0.95), ph.part(0.35, 1)
        st.text(a, edge, y1 + (1 - t1) * (ha + g1), s1, ink, align, mask=lambda xs, ys: np.clip((yr - rule - ys) * st.s + 0.5, 0, 1), shadow=_sh(st))
        st.text(b, edge, y2 - (1 - t2) * (hb + g2), s2, ink, align, mask=lambda xs, ys: np.clip((ys - yr - rule) * st.s + 0.5, 0, 1), shadow=_sh(st))
    elif style == "pill":
        h = max(ha, hb) + s1 * 0.95
        dot = s1 * 0.17
        inset = h * 0.5
        gap = s1 * 0.42 if name and role else 0
        w = inset + 2 * dot + s1 * 0.32 + wa + gap + wb + h * 0.46
        t = ph.part(0, 0.75)
        top = bottom - h
        far = h + (w - h) * t
        st.rect(*box(0, far, top, bottom), (*plate[:3], plate[3] * 0.88), h / 2, opacity=ph.fade(0, 0.2), shadow=_sh(st, 0.3, 20, 6))
        cx, cy = edge + sg * (inset + dot * 0.4), (top + bottom) / 2
        pop = ph.part(0, 0.4)
        with st.layer((cx - dot * 2, cy - dot * 2, cx + dot * 2, cy + dot * 2)) as q:
            q.setPen(Qt.NoPen)
            q.setBrush(qcolor(acc))
            q.drawEllipse(QPointF(cx, cy), dot * pop, dot * pop)
        tx = ph.fade(0.35, 0.85)
        m = _until(edge + sg * (far - h * 0.3), sg, st, s1 * 0.4)
        x = edge + sg * (inset + 2 * dot + s1 * 0.32)
        y = cy + ca / 2
        first, second = (a, b) if not right else (b, a)
        if right:  # reading order stays name, role from the left
            st.text(second, x + sg * (wb + gap), y, s1, ink, align, opacity=tx, mask=m)
            st.text(first, x, y, s2, (*ink[:3], ink[3] * 0.72), align, opacity=tx, mask=m)
        else:
            st.text(first, x, y, s1, ink, align, opacity=tx, mask=m)
            st.text(second, x + wa + gap, y, s2, (*ink[:3], ink[3] * 0.72), align, opacity=tx, mask=m)
    elif style == "brackets":
        px, py, gap = s1 * 0.62, s1 * 0.5, s1 * 0.42 if name and role else 0
        w, h = max(wa, wb) + 2 * px, ha + gap + hb + 2 * py
        top = bottom - h
        x0, _, x1, _ = box(0, w, top, bottom)
        t = ph.part(0, 0.7)
        arm = s1 * 0.46
        pen = max(s1 * 0.05, 2 * u)
        cx, cy = (x0 + x1) / 2, (top + bottom) / 2
        spread = 0.6 + 0.4 * t
        with st.layer((x0 - pen, top - pen, x1 + pen, bottom + pen), opacity=ph.fade(0, 0.35), shadow=_sh(st, 0.5, 10, 1)) as q:
            for ex, ey in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                bx, by = cx + ex * (w - pen) / 2 * spread, cy + ey * (h - pen) / 2 * spread
                q.setPen(QPen(qcolor(acc), pen, Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin))
                q.setBrush(Qt.NoBrush)
                q.drawPolyline(QPolygonF([QPointF(bx - ex * arm, by), QPointF(bx, by), QPointF(bx, by - ey * arm)]))
        x = edge + sg * px
        st.text(a, x, top + py + ca, s1, ink, align, opacity=ph.fade(0.3, 0.8), shadow=_sh(st))
        st.text(b, x, bottom - py - hb + cb, s2, (*acc[:3], acc[3]), align, opacity=ph.fade(0.45, 1), shadow=_sh(st))
    else:  # slant
        lean = 0.32
        px, py = s1 * 0.6, s1 * 0.38
        h1, h2 = ha + 2 * py, (hb + 2 * py * 0.62) if role else 0
        top = bottom - h1 - h2
        t0, t1, t2 = ph.part(0, 0.55), ph.part(0.1, 0.7), ph.part(0.25, 0.9)

        def slab(near, far, y0, y1, col, sh=None):
            if far - near < 1:
                return
            x0, x1 = edge + sg * near, edge + sg * far
            l, r = min(x0, x1), max(x0, x1)

            def off(y):
                return (bottom - y) * lean

            pts = [QPointF(l + off(y0), y0), QPointF(r + off(y0), y0), QPointF(r + off(y1), y1), QPointF(l + off(y1), y1)]
            with st.layer((l, y0, r + off(y0), y1), shadow=sh) as q:
                q.setPen(Qt.NoPen)
                q.setBrush(qcolor(col))
                q.drawPolygon(QPolygonF(pts))

        stripe = s1 * 0.24
        slab(0, stripe * t0, top, bottom, acc)
        x_text = stripe + s1 * 0.12
        slab(x_text, x_text + (wa + 2 * px) * t1, top, top + h1, plate, _sh(st, 0.35, 16, 4))
        slab(x_text, x_text + (wb + 2 * px) * t2, top + h1, bottom, acc)

        def lead(y):
            return edge + sg * (x_text + px) + (bottom - y) * lean

        ya, yb = top + py + ca, top + h1 + py * 0.62 + cb
        st.text(a, lead(ya - ca / 2) - sg * (1 - t1) * s1, ya, s1, ink, align, opacity=ph.fade(0.25, 0.65))
        if role:
            st.text(b, lead(yb - cb / 2) - sg * (1 - t2) * s1, yb, s2, dark, align, opacity=ph.fade(0.4, 0.85))


def _luma(c) -> float:
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _until(at: float, sg: int, st: Stage, soft: float = 0.0):
    """Coverage of everything on the near side of ``at``."""
    width = max(soft, 1 / st.s)
    return lambda xs, _ys: np.clip((at - xs) * sg / width + 0.5, 0, 1)


# ---------------------------------------------------------------- credits and crawl

CREDITS = """# The Long Way Home

Written and directed by | Noor Castellan
Produced by | Ines Halloran
Tom Adeyemi

## Cast
Mara | Lucy Fairweather
Eddie | Sol Benedetti
The ferryman | Piet van Dongen

## Crew
Camera | June Okafor
Sound | Rafael Stone
Editor | Your name here

Thank you to everyone who lent us a boat"""


@title("title.scroll", "Credits roll", (
    text("text", "Credits", CREDITS),
    font(),
    size("size", "Size", 42.0, hi=200),
    number("leading", "Line spacing", 1.55, 0.8, 4, 0.01, "x", "Type"),
    colour("color", "Names", PAPER),
    colour("dim", "Roles", (0.965, 0.95, 0.915, 0.62)),
    colour("accent", "Headings", MARIGOLD),
    number("speed", "Speed", 0.0, 0, 2000, 1, "pt/s", "Movement", "0 rolls everything past in exactly the clip's length", False),
    number("hold", "Hold the last lines", 0.0, 0, 20, 0.1, "s", "Movement", "Stops with the end centred in the frame. 0 rolls off the top.", False),
    number("center", "Centre line", 0.5, 0, 1, 0.005, "", POS, "Where role and name meet, as a share of the frame"),
), "Rolling credits. Write role | name, start a heading with #", ("end", "roll"), always_moves=True)
def draw_scroll(st: Stage, p, ph: Phase) -> None:
    u = st.u
    px = p["size"] * u
    step = px * p["leading"]
    rows = []  # (y, cap height, [(block, x, size, colour, align)])
    y = 0.0
    cx = p["center"] * st.tw
    gutter = px * 0.55
    side = min(cx, st.tw - cx) - gutter - st.tw * 0.04
    after_pair = False
    for raw in p["text"].split("\n"):
        s = raw.strip()
        if not s:
            y += step * 0.75
            after_pair = False
            continue
        if s.startswith("#"):
            big = not s.startswith("##")
            body = s.lstrip("#").strip()
            sz = px * (2.1 if big else 0.72)
            blk = _balanced(body if big else body.upper(), sz, st.tw * 0.84, family=p["family"], weight=700, tracking=-12 if big else 180, leading=1.15)
            y += (0 if not rows else step * (0.9 if big else 0.55))
            rows.append((y, [(blk, st.tw / 2 if abs(p["center"] - 0.5) < 0.01 else cx, sz, p["color"] if big else p["accent"], "center")]))
            y += (len(blk.lines) - 1) * blk.leading * sz / REF + (sz * 1.5 if big else step * 1.15)
            after_pair = False
            continue
        role, bar, who = s.partition("|")
        if bar:
            r = layout(role.strip(), p["family"], 400)
            w = layout(who.strip(), p["family"], 600)
            szr, szw = _fit(r, px, side), _fit(w, px, side)
            rows.append((y, [(r, cx - gutter, szr, p["dim"], "right"), (w, cx + gutter, szw, p["color"], "left")]))
            after_pair = True
        else:
            blk = layout(s, p["family"], 600 if after_pair else 500)
            if after_pair:  # a name alone under a role belongs to that role
                rows.append((y, [(blk, cx + gutter, _fit(blk, px, side), p["color"], "left")]))
            else:
                rows.append((y, [(blk, cx, _fit(blk, px, st.tw * 0.9), p["color"], "center")]))
        y += step
    if not rows:
        return
    end = rows[-1][0]
    lead = px * 2.4  # room for the tallest line to be fully off screen
    if p["hold"] > 0:
        travel = st.th + lead + end - st.th / 2
        moving = max(ph.total - p["hold"], 1e-3)
    else:
        travel = st.th + 2 * lead + end
        moving = ph.total
    # The offset is a straight line in time, never rounded, so every frame moves the same distance.
    if p["speed"] > 0:
        off = min(ph.seconds * p["speed"] * u, travel)
    else:
        n = max(ph.duration * moving / ph.total - 1, 1)
        off = travel * min(ph.frame / n, 1.0)
    top = st.th + lead - off
    seen = [(yy + top, items) for yy, items in rows if yy + top > -8 * px and yy + top < st.th + 4 * px]
    if not seen:
        return
    with st.layer() as q:
        for yy, items in seen:
            for blk, x, sz, col, al in items:
                paint_block(q, blk, x, yy, sz, col, al)


@title("title.crawl", "News crawl", (
    text("text", "Text", "Ferry back in service from Monday\nHarbour market moves to the north quay\nTide tables updated for spring"),
    text("label", "Label", "LATEST"),
    font(),
    size("size", "Size", 38.0, hi=200),
    colour("color", "Text colour", PAPER),
    colour("plate", "Band", (0.075, 0.08, 0.09, 0.92)),
    colour("accent", "Label", MARIGOLD),
    number("speed", "Speed", 190.0, 0, 3000, 5, "pt/s", "Movement", "0 passes the text once in exactly the clip's length", False),
    number("y", "Height in the frame", 0.915, 0, 1, 0.005, "", POS),
), "One line running along a band, each line of text an item", ("ticker", "news"), always_moves=True)
def draw_crawl(st: Stage, p, ph: Phase) -> None:
    u = st.u
    px = p["size"] * u
    items = [layout(" ".join(t.split()), p["family"], 500) for t in p["text"].split("\n") if t.strip()]
    h = px * 1.95
    cy = p["y"] * st.th
    top, bot = cy - h / 2, cy + h / 2
    st.rect(0, top, st.tw, bot, p["plate"])
    left = 0.0
    lab = layout(p["label"].strip(), p["family"], 800, tracking=60) if p["label"].strip() else None
    if lab:
        left = lab.width * px * 0.86 / REF + px * 1.5
    if items:
        gap = px * 2.2
        widths = [b.width * px / REF for b in items]
        lap = sum(widths) + gap * len(items)
        room = st.tw - left
        if p["speed"] > 0:
            off = ph.seconds * p["speed"] * u
            x = st.tw - off
            if off > lap:  # the text comes round again behind itself
                x = st.tw - off + math.floor((off - room) / lap) * lap if off > room else x
            again = True
        else:
            x = st.tw - (room + lap - gap) * ph.frame / max(ph.duration - 1, 1)
            again = False
        base = cy + items[0].cap * px / REF / 2
        with st.layer((left, top, st.tw, bot), mask=lambda xs, _ys: np.clip((xs - left) / (px * 0.5), 0, 1) if lab else 1.0) as q:
            i = 0
            while x < st.tw:
                if x + widths[i % len(items)] > left:
                    paint_block(q, items[i % len(items)], x, base, px, p["color"])
                x += widths[i % len(items)] + gap
                dot = px * 0.09
                if left < x - gap / 2 < st.tw + dot and (again or i < len(items) - 1):
                    q.setPen(Qt.NoPen)
                    q.setBrush(qcolor(p["accent"]))
                    q.drawEllipse(QPointF(x - gap / 2, cy), dot, dot)
                i += 1
                if i >= len(items) and (not again or lap < 1):
                    break
    if lab:
        st.rect(0, top, left, bot, p["accent"])
        c = (0.07, 0.07, 0.08, 1.0) if _luma(p["accent"]) > 0.45 else (1, 1, 1, 1)
        s = px * 0.86
        st.text(lab, left / 2, cy + lab.cap * s / REF / 2, s, c, "center")


# ---------------------------------------------------------------- callout


@title("title.callout", "Callout", (
    text("title", "Heading", "Copper fastening"),
    text("text", "Detail", "Clenched by hand, one every six inches"),
    ParamDef("target", "Points at", "point", (0.63, 0.62), 0, 1, 0.005, group=POS),
    ParamDef("pos", "Label", "point", (0.20, 0.27), 0, 1, 0.005, group=POS, tooltip="Where the line meets the label"),
    choice("style", "Style", "line", (("line", "Line"), ("card", "Card")), "Look"),
    font(group="Look"),
    size("size", "Size", 46.0, "Look", 200),
    number("width", "Label width", 0.3, 0.05, 0.9, 0.01, "", "Look"),
    colour("accent", "Accent", MARIGOLD),
    colour("color", "Text", PAPER),
    colour("plate", "Card", INK),
    *timing(1.0, 0.5, "smooth"),
), "A label with a line to something in the picture", ("label", "arrow", "annotation"))
def draw_callout(st: Stage, p, ph: Phase) -> None:
    u = st.u
    s1, s2 = p["size"] * u, p["size"] * u * 0.62
    tx, ty = p["target"][0] * st.tw, p["target"][1] * st.th
    lx, ly = p["pos"][0] * st.tw, p["pos"][1] * st.th
    w = p["width"] * st.tw
    a = layout(p["title"].strip(), p["family"], 700, tracking=-6, wrap=w / s1, leading=1.12)
    b = layout(p["text"].strip(), p["family"], 400, wrap=w / s2, leading=1.32)
    ha = a.height * s1 / REF if p["title"].strip() else 0
    hb = b.height * s2 / REF if p["text"].strip() else 0
    wide = max(a.width * s1, b.width * s2) / REF
    acc, col = p["accent"], p["color"]
    sg = 1 if tx >= lx + wide / 2 else -1  # the side of the label the line leaves from
    pen = max(2.6 * u, s1 * 0.055)
    dot, ring = s1 * 0.15, s1 * 0.42
    draw = ph.part(0.12, 0.65)
    card = p["style"] == "card"
    gap = s2 * 0.62 if ha and hb else 0
    pad = s1 * 0.55
    if card:
        x0, y0 = lx, ly
        x1, y1 = lx + wide + 2 * pad, ly + ha + gap + hb + 2 * pad
        start = (x1 if sg > 0 else x0, (y0 + y1) / 2)
        elbow = (start[0] + sg * min(abs(tx - start[0]) * 0.35, s1 * 1.6), start[1])
    else:
        y_rule = ly + ha + s1 * 0.38
        start = (lx - s1 * 0.1 if sg > 0 else lx + wide + s1 * 0.1, y_rule)
        elbow = (lx + wide + s1 * 0.7 if sg > 0 else lx - s1 * 0.7, y_rule)
    pts = [(tx, ty), elbow, start]
    # Leave the ring open: the line starts at its edge.
    d = math.hypot(elbow[0] - tx, elbow[1] - ty)
    if d > ring:
        pts[0] = (tx + (elbow[0] - tx) * ring / d, ty + (elbow[1] - ty) * ring / d)
    lens = [math.dist(pts[0], pts[1]), math.dist(pts[1], pts[2])]
    left = sum(lens) * draw
    path = QPainterPath(QPointF(*pts[0]))
    for i, n in enumerate(lens):
        f = clamp(left / n) if n > 0 else 1
        path.lineTo(QPointF(pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f))
        left -= n
        if left <= 0:
            break
    xs, ys = [q_[0] for q_ in pts] + [tx - ring, tx + ring], [q_[1] for q_ in pts] + [ty - ring, ty + ring]
    pop = ph.part(0, 0.3)
    sh = _sh(st, 0.5, 9, 2)
    with st.layer((min(xs) - pen * 2, min(ys) - pen * 2, max(xs) + pen * 2, max(ys) + pen * 2), shadow=sh) as q:
        q.setPen(QPen(qcolor(acc), pen, Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin))
        q.setBrush(Qt.NoBrush)
        if draw > 0:
            q.drawPath(path)
        if pop > 0:
            q.drawEllipse(QPointF(tx, ty), ring * (1.5 - 0.5 * pop) * min(pop * 2, 1), ring * (1.5 - 0.5 * pop) * min(pop * 2, 1))
            q.setPen(Qt.NoPen)
            q.setBrush(qcolor(acc))
            q.drawEllipse(QPointF(tx, ty), dot * pop, dot * pop)
    t1, t2 = ph.part(0.5, 0.95), ph.part(0.6, 1)
    if card:
        o = ph.fade(0.4, 0.7)
        st.rect(x0, y0, x1, y1, (*p["plate"][:3], p["plate"][3] * 0.94), 6 * u, opacity=o, shadow=_sh(st, 0.4, 26, 8))
        edge_x = x1 - pen if sg > 0 else x0
        st.rect(edge_x, y0 + 6 * u, edge_x + pen, y1 - 6 * u, acc, opacity=o)
        x, y = x0 + pad, y0 + pad
        st.text(a, x, y + a.cap * s1 / REF + (1 - t1) * s1 * 0.3, s1, col, opacity=ph.fade(0.5, 0.85))
        st.text(b, x, y + ha + gap + b.cap * s2 / REF + (1 - t2) * s1 * 0.3, s2, (*col[:3], col[3] * 0.8), opacity=ph.fade(0.6, 1))
    else:
        st.text(a, lx, ly + a.cap * s1 / REF + (1 - t1) * (ha + s1 * 0.4), s1, col, shadow=_sh(st),
                mask=lambda _x, y: np.clip((y_rule - pen - y) * st.s + 0.5, 0, 1) if t1 < 1 else 1.0)
        st.text(b, lx, y_rule + s1 * 0.38 + b.cap * s2 / REF, s2, (*col[:3], col[3] * 0.9), shadow=_sh(st), opacity=ph.fade(0.6, 1))


# ---------------------------------------------------------------- numbers


def _digits(q, txt: str, cx: float, base: float, px: float, color, family: str, weight: int, scale: float = 1.0) -> None:
    """A number whose digits keep their places while they change."""
    cell = max(layout(d, family, weight).width for d in "0123456789") * 1.04
    blocks = [(layout(ch, family, weight), ch) for ch in txt]
    widths = [cell if ch.isdigit() else b.width * 1.25 if ch != " " else cell * 0.4 for b, ch in blocks]
    k = px / REF
    x = cx - sum(widths) * k / 2
    for (b, _ch), w in zip(blocks, widths, strict=True):
        paint_block(q, b, x + w * k / 2, base, px, color, "center")
        x += w * k


def _digits_width(txt: str, px: float, family: str, weight: int) -> float:
    cell = max(layout(d, family, weight).width for d in "0123456789") * 1.04
    return sum(cell if ch.isdigit() else layout(ch, family, weight).width * 1.25 if ch != " " else cell * 0.4 for ch in txt) * px / REF


@title("title.countdown", "Countdown", (
    ParamDef("start", "Count from", "int", 5, 1, 999, 1, animatable=False, group="Count"),
    text("done", "At zero", "", "Count"),
    choice("style", "Style", "ring", (("ring", "Ring"), ("sweep", "Sweep"), ("plain", "Number only")), "Look"),
    font(group="Look"),
    size("size", "Size", 300.0, "Look", 1000),
    colour("color", "Number", PAPER),
    colour("accent", "Ring", MARIGOLD),
    ParamDef("pos", "Position", "point", (0.5, 0.5), 0, 1, 0.005, group=POS),
), "Counts down in seconds from the start of the clip", ("numbers", "clock"), always_moves=True)
def draw_countdown(st: Stage, p, ph: Phase) -> None:
    u = st.u
    left = p["start"] - ph.seconds
    n = math.ceil(left - 1e-6)
    part = clamp(n - left) if n > 0 else 1.0  # how much of this second has gone
    px = p["size"] * u
    cx, cy = p["pos"][0] * st.tw, p["pos"][1] * st.th
    txt = str(n) if n > 0 else p["done"]
    r = px * 0.92
    pen = px * 0.045
    sh = _sh(st, 0.4, 16, 4)
    if p["style"] != "plain" and n > 0:
        box = QRectF(cx - r, cy - r, 2 * r, 2 * r)
        with st.layer((cx - r - pen, cy - r - pen, cx + r + pen, cy + r + pen), shadow=sh) as q:
            q.setBrush(Qt.NoBrush)
            if p["style"] == "sweep":
                q.setPen(Qt.NoPen)
                q.setBrush(qcolor((*INK[:3], 0.55)))
                q.drawEllipse(box)
                q.setBrush(qcolor(p["accent"], 0.9))
                q.drawPie(box, 90 * 16, -round(360 * 16 * part))
            else:
                q.setPen(QPen(qcolor(p["color"], 0.22), pen))
                q.drawEllipse(box)
                q.setPen(QPen(qcolor(p["accent"]), pen, Qt.SolidLine, Qt.RoundCap))
                q.drawArc(box, 90 * 16, round(360 * 16 * clamp(left / p["start"])))
    if not txt:
        return
    if n > 0:
        e = EASES["smooth"](clamp(part / 0.22))
        size_, alpha = px * (1.18 - 0.18 * e) * (0.92 if len(txt) < 3 else 0.68), clamp(part / 0.1 + 0.35)
        cap = layout("0", p["family"], 700).cap * size_ / REF
        w = _digits_width(txt, size_, p["family"], 700)
        with st.layer((cx - w, cy - size_, cx + w, cy + size_), opacity=alpha, shadow=sh) as q:
            _digits(q, txt, cx, cy + cap / 2, size_, p["color"], p["family"], 700)
    else:
        b = layout(txt, p["family"], 800, tracking=-10)
        s = _fit(b, px * 0.7, st.tw * 0.86)
        e = _overshoot(clamp(-left / 0.35))
        st.text(b, cx, cy + b.cap * s / REF / 2, s * (0.7 + 0.3 * e), p["color"], "center", opacity=clamp(-left / 0.15 + 0.3), shadow=sh)


TIMER_FORMATS = (("auto", "Shortest"), ("ms", "00:00"), ("hms", "00:00:00"), ("tenths", "00:00.0"), ("hundredths", "00:00.00"), ("frames", "00:00:00:00 with frames"))


def format_timer(seconds: float, fmt: str, fps: float = 24.0) -> str:
    seconds = max(seconds, 0.0) + 1e-6
    whole = int(seconds)
    h, m, s = whole // 3600, whole // 60 % 60, whole % 60
    if fmt == "frames":
        return f"{h:02}:{m:02}:{s:02}:{int((seconds - whole) * fps + 1e-4):02}"
    if fmt == "hms":
        return f"{h:02}:{m:02}:{s:02}"
    if fmt == "auto":
        return f"{h}:{m:02}:{s:02}" if h else f"{m}:{s:02}"
    out = f"{whole // 60:02}:{s:02}"
    frac = seconds - whole
    return out + (f".{int(frac * 10)}" if fmt == "tenths" else f".{int(frac * 100):02}" if fmt == "hundredths" else "")


@title("title.timer", "Timer", (
    choice("mode", "Counts", "up", (("up", "Up"), ("down", "Down")), "Count"),
    ParamDef("start", "Starts at", "float", 0.0, 0, 360000, 1, "s", animatable=False, group="Count"),
    ParamDef("rate", "Speed", "float", 1.0, 0, 1000, 0.1, "x", animatable=False, group="Count"),
    choice("format", "Shows", "tenths", TIMER_FORMATS, "Count"),
    text("label", "Label", "ELAPSED", "Look"),
    font(group="Look"),
    size("size", "Size", 84.0, "Look", 600),
    colour("color", "Number", PAPER),
    colour("accent", "Label", MARIGOLD),
    colour("plate", "Plate", (0.075, 0.08, 0.09, 0.86)),
    ParamDef("pos", "Position", "point", (0.5, 0.5), 0, 1, 0.005, group=POS),
), "A running clock, up or down", ("clock", "stopwatch"), always_moves=True)
def draw_timer(st: Stage, p, ph: Phase) -> None:
    u = st.u
    px = p["size"] * u
    t = p["start"] + ph.seconds * p["rate"] * (1 if p["mode"] == "up" else -1)
    fps = (ph.duration / ph.total) if ph.total else 24.0
    if p["format"] in ("auto", "ms", "hms") and p["mode"] == "down":
        t = math.ceil(t - 1e-6)  # a clock that shows 0:01 still has a second to go
    txt = format_timer(t, p["format"], fps)
    cx, cy = p["pos"][0] * st.tw, p["pos"][1] * st.th
    w = _digits_width(txt, px, p["family"], 600)
    cap = layout("0", p["family"], 600).cap * px / REF
    lab = layout(p["label"].strip(), p["family"], 700, tracking=160) if p["label"].strip() else None
    ls = px * 0.27
    lh = lab.cap * ls / REF if lab else 0
    gap = px * 0.36 if lab else 0
    padx, pady = px * 0.56, px * 0.5
    h = cap + gap + lh
    half = max(w, lab.width * ls / REF if lab else 0) / 2 + padx
    top = cy - h / 2
    if p["plate"][3] > 0:
        st.rect(cx - half, top - pady, cx + half, top + h + pady, p["plate"], px * 0.14)
        st.rect(cx - half, top - pady, cx - half + px * 0.07, top + h + pady, p["accent"])
    sh = None if p["plate"][3] > 0.4 else _sh(st)
    if lab:
        st.text(lab, cx, top + lh, ls, p["accent"], "center", shadow=sh)
    with st.layer((cx - w, top + lh + gap - px * 0.3, cx + w, top + h + px * 0.4), shadow=sh) as q:
        _digits(q, txt, cx, top + h, px, p["color"], p["family"], 600)


# ---------------------------------------------------------------- cards


@title("title.quote", "Quote", (
    text("text", "Quote", "You do not finish a boat. You reach the day it has to go in the water."),
    text("by", "Said by", "Avery Linden"),
    font(default="Serif"),
    size("size", "Size", 76.0, hi=300),
    switch("italic", "Italic", False, "Type"),
    choice("align", "Align", "left", (("left", "Left"), ("center", "Centre")), "Type"),
    number("width", "Width", 0.68, 0.2, 1, 0.01, "", POS),
    ParamDef("pos", "Position", "point", (0.5, 0.5), 0, 1, 0.005, group=POS),
    colour("color", "Text", PAPER),
    colour("accent", "Accent", MARIGOLD),
    colour("back", "Background", (0.075, 0.08, 0.09, 0.0)),
    *timing(1.4, 0.6, "smooth"),
), "A quotation with its mark, a rule and a name", ("testimonial",))
def draw_quote(st: Stage, p, ph: Phase) -> None:
    u = st.u
    px = p["size"] * u
    if p["back"][3] > 0:
        st.rect(0, 0, st.tw, st.th, p["back"], opacity=ph.fade(0, 0.3))
    center = p["align"] == "center"
    full = st.tw * p["width"]
    col_w = full if center else full - px * 1.35
    block = _balanced(p["text"].strip(), px, col_w, True, family=p["family"], weight=400, italic=p["italic"], tracking=-4, leading=1.26)
    by = layout(p["by"].strip(), "Sans" if p["family"] == "Serif" else p["family"], 600, tracking=30)
    bs = px * 0.4
    h = block.height * px / REF
    mark = layout("\u201c", p["family"], 700)
    ms = px * 2.6
    mark_h = ms * 0.32
    foot = px * 0.95 + by.cap * bs / REF if p["by"].strip() else 0
    w = block.width * px / REF
    cx, cy = p["pos"][0] * st.tw, p["pos"][1] * st.th
    total = h + foot + (mark_h + px * 0.5 if center else 0)
    top = cy - total / 2
    sh = _sh(st, 0.5, 16, 3)
    if center:
        x = cx
        mx, my = cx, top + mark_h
        top += mark_h + px * 0.5
    else:
        left = cx - (w + px * 1.35) / 2
        x = left + px * 1.35
        mx, my = left, top
    t0 = ph.part(0, 0.4)
    # The mark hangs from the cap line of the first row. Its ink starts far above its baseline.
    ink = mark.lines[0].path.boundingRect()
    m_top = (my - mark_h if center else top)
    st.text(mark, mx - (0 if center else ink.x() * ms / REF), m_top - ink.top() * ms / REF + (1 - t0) * px * 0.3, ms, p["accent"], "center" if center else "left",
            opacity=ph.fade(0, 0.3), shadow=sh)
    q = {"in_anim": "words", "out_anim": "fade"}
    part = Phase(clamp((ph.a - 0.1) / 0.7), 1.0, ph.ease, ph.seconds, ph.total, ph.frame, ph.duration)
    st.text(block, x, top + block.cap * px / REF, px, p["color"], p["align"], unit=_units(q, part, block, px) if ph.a < 1 else None,
            opacity=clamp(ph.b * 1.3), shadow=sh)
    if p["by"].strip():
        yb = top + h + foot
        t = ph.part(0.55, 0.95)
        rule_w, rule_h = px * 0.7, max(2.2 * u, px * 0.035)
        ym = yb - by.cap * bs / REF / 2
        bw = by.width * bs / REF
        xl = x if not center else cx - (bw + rule_w + bs * 0.7) / 2
        st.rect(xl, ym - rule_h / 2, xl + rule_w * t, ym + rule_h / 2, p["accent"], shadow=sh)
        st.text(by, xl + rule_w + bs * 0.7, yb, bs, p["color"], opacity=ph.fade(0.65, 1), shadow=sh)


@title("title.chapter", "Chapter card", (
    text("number", "Number", "02"),
    text("title", "Title", "Salt and copper"),
    text("text", "Line below", "Winter at the yard"),
    choice("style", "Style", "side", (("side", "Side panel"), ("center", "Centred"), ("big", "Big number")), "Look"),
    font(default="Serif", group="Look"),
    size("size", "Size", 128.0, "Look", 500),
    colour("color", "Text", PAPER),
    colour("accent", "Accent", MARIGOLD),
    colour("back", "Background", INK),
    *timing(1.0, 0.6, "snappy"),
), "A full card that opens a chapter. Make the background clear to lay it over a picture", ("section", "intro"))
def draw_chapter(st: Stage, p, ph: Phase) -> None:
    u, style = st.u, p["style"]
    px = p["size"] * u
    acc, col = p["accent"], p["color"]
    sans = "Sans" if p["family"] == "Serif" else p["family"]
    num, sub = p["number"].strip(), p["text"].strip()
    sh = _sh(st) if p["back"][3] < 0.6 else None
    portrait = st.th > st.tw
    if style == "side" and not portrait:
        # A panel of accent colour slides in from the left and carries the number.
        t = ph.part(0, 0.6)
        if p["back"][3] > 0:
            st.rect(0, 0, st.tw, st.th, p["back"], opacity=ph.fade(0, 0.25))
        pw = st.tw * 0.2
        st.rect(0, 0, pw * t, st.th, acc)
        dark = (0.07, 0.07, 0.08, 1.0) if _luma(acc) > 0.45 else (1, 1, 1, 1)
        if num:
            nb = layout(num, sans, 800, tracking=-30)
            ns = _fit(nb, px * 1.15, pw * 0.7)
            st.text(nb, pw / 2 - (1 - t) * pw, st.th / 2 + nb.cap * ns / REF / 2, ns, dark, "center", opacity=ph.fade(0.2, 0.6))
        x = pw + st.tw * 0.07
        room = st.tw - x - st.tw * 0.07
        b = _balanced(p["title"].strip(), px, room, False, family=p["family"], weight=400, tracking=-12, leading=1.08)
        s = layout(sub, sans, 500, tracking=20)
        ss = _fit(s, px * 0.3, room)
        h = b.height * px / REF
        gap = px * 0.52
        total = h + (gap + s.cap * ss / REF if sub else 0)
        top = st.th / 2 - total / 2
        t1, t2 = ph.part(0.2, 0.85), ph.part(0.35, 1)
        st.text(b, x - (1 - t1) * px * 0.8, top + b.cap * px / REF, px, col, opacity=ph.fade(0.2, 0.7), shadow=sh)
        if sub:
            st.text(s, x - (1 - t2) * px * 0.8, top + total, ss, (*col[:3], col[3] * 0.66), opacity=ph.fade(0.4, 0.95), shadow=sh)
        return
    if p["back"][3] > 0:
        st.rect(0, 0, st.tw, st.th, p["back"], opacity=ph.fade(0, 0.25))
    room = st.tw * 0.82
    if style == "big" and num:
        nb = layout(num, sans, 900, tracking=-40)
        ns = _fit(nb, st.th * (1.05 if not portrait else 0.5), st.tw * 0.95)
        t = ph.part(0, 0.9)
        st.text(nb, st.tw * 0.5 + (1 - t) * px * 0.7, st.th / 2 + nb.cap * ns / REF / 2, ns, (*acc[:3], acc[3] * 0.2), "center", opacity=ph.fade(0, 0.6))
    b = _balanced(p["title"].strip(), px, room, True, family=p["family"], weight=400, tracking=-12, leading=1.08)
    s = layout(sub, sans, 500, tracking=20)
    ss = _fit(s, px * 0.3, room)
    n = layout(num, sans, 700, tracking=140)
    ns = px * 0.3
    show_num = bool(num) and style != "big"
    h = b.height * px / REF
    top_h = n.cap * ns / REF + px * 0.52 if show_num else 0
    sub_h = px * 0.52 + s.cap * ss / REF if sub else 0
    top = st.th / 2 - (top_h + h + sub_h) / 2
    cx = st.tw / 2
    t1, t2 = ph.part(0.1, 0.75), ph.part(0.3, 1)
    if show_num:
        nw = n.width * ns / REF
        yn = top + n.cap * ns / REF
        st.text(n, cx, yn, ns, acc, "center", opacity=ph.fade(0, 0.4), shadow=sh)
        arm, gap, rule = px * 0.9, px * 0.3, max(2 * u, px * 0.018)
        ym = yn - n.cap * ns / REF / 2
        with st.layer((cx - nw / 2 - gap - arm, ym - rule, cx + nw / 2 + gap + arm, ym + rule), shadow=sh) as q:
            line(q, cx - nw / 2 - gap, ym, cx - nw / 2 - gap - arm * t1, ym, rule, acc)
            line(q, cx + nw / 2 + gap, ym, cx + nw / 2 + gap + arm * t1, ym, rule, acc)
    st.text(b, cx, top + top_h + b.cap * px / REF + (1 - t1) * px * 0.35, px, col, "center", opacity=ph.fade(0.1, 0.6), shadow=sh)
    if sub:
        st.text(s, cx, top + top_h + h + sub_h + (1 - t2) * px * 0.25, ss, (*col[:3], col[3] * 0.66), "center", opacity=ph.fade(0.4, 1), shadow=sh)


# ---------------------------------------------------------------- ready-made looks


@dataclass(frozen=True, slots=True)
class Preset:
    """A starting point shown beside the plain effect. ``id`` is the effect's id, "@" and a name."""

    id: str
    name: str
    params: dict[str, Any]

    @property
    def type(self) -> str:
        return self.id.partition("@")[0]


PRESETS: tuple[Preset, ...] = (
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
