"""The effect interface. Everything that draws or changes pixels or samples is an EffectDef.

Picture contract
----------------
* Pictures are float32 arrays ``(H, W, 4)``, RGBA, **straight alpha**, display-referred
  Rec.709 in the timeline's gamma. 0..1 is nominal and values outside it are kept, so an
  effect must not clip unless clipping is its job.
* ``cpu(img, p, ctx)`` returns a new array and never writes to ``img``. ``p`` holds plain
  values for the current frame, with defaults filled in.
* Sizes in pixels (blur radius and so on) are given for the full timeline size. Multiply by
  ``ctx.scale`` so a half-size preview looks like the full-size export.
* The numpy version is the reference. ``gpu`` is optional, and must match it within the
  tolerance in tests/helpers.py. Without one the engine runs the numpy version.
* Randomness comes from ``ctx.rng(salt)`` so that every render of a frame is identical.

Signatures by category
----------------------
filter, color, stylize ...   cpu(img, p, ctx) -> img
transition                   cpu(a, b, p, ctx) -> img      ctx.progress runs 0..1
generator, title             cpu(None, p, ctx) -> img      size ctx.width x ctx.height
matte                        cpu(img, p, ctx) -> (H, W) float32 0..1
audio                        make(sample_rate, channels) -> processor, see audio.dsp
audio_generator              make(sample_rate, channels) -> object with render(start, n, params) -> (n, channels)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from threading import RLock
from typing import Any

import numpy as np

from ..model.params import evaluate
from ..model.types import EffectInstance

PICTURE_CATEGORIES = ("blur", "sharpen", "color", "key", "stylize", "distort", "light", "repair", "utility")


@dataclass(frozen=True, slots=True)
class ParamDef:
    id: str
    label: str
    # "float" "int" "bool" "choice" "color" (r,g,b,a) "wheel" (r,g,b,master) "point" (x,y) "text" "file" "font" "curve" "data"
    kind: str
    default: Any
    min: float = 0.0
    max: float = 1.0
    step: float = 0.01
    unit: str = ""  # "px" "%" "deg" "dB" "ms" "Hz"
    choices: tuple[tuple[str, str], ...] = ()  # (value, label)
    animatable: bool = True
    group: str = ""  # inspector section
    tooltip: str = ""


@dataclass(frozen=True, slots=True)
class GpuPass:
    """One WGSL pass. ``code`` defines ``fn effect(uv: vec2f, px: vec2i) -> vec4f``.

    In scope for ``code``:
      load(px)        this pass's input at an integer pixel, clamped to the edge
      samp(uv)        the same, bilinear, uv 0..1
      load0(px), samp0(uv)   the effect's original input, in any pass
      load_b(px), samp_b(uv) the second picture, for transitions
      p.<param id>    params: float/int/bool/choice index as f32, point vec2f, color and wheel vec4f
                      (text, file, font, curve and data params are not passed: use ``tables``)
      ctx.size vec2f  the effect's full size in pixels, the same in every pass
      ctx.out, ctx.tex vec2f   sizes of this pass's output and of its input
      ctx.scale, ctx.time, ctx.frame, ctx.progress, ctx.duration, ctx.fps, ctx.seed, ctx.pass_index
      tab(name)       see ``tables`` below: ``tab_<name>(i: i32) -> f32``, clamped to the ends
    ``uv`` and ``px`` belong to the output. When a pass has another size than its input, read with
    samp(uv). A matte returns its value in the red channel. Loops with samp need no derivatives.
    """

    code: str
    # This pass's output size relative to the effect's own size: (0.5, 0.5, 1.0) works at half size
    # and returns full size. The last pass is always full size.
    scale: float = 1.0


@dataclass(frozen=True, slots=True)
class GpuEffect:
    # A plain tuple, or passes(params, ctx) -> tuple when their number, size or code depends on the
    # values, such as a wide blur that works on a smaller picture. Keep the set of codes small: each is compiled once.
    passes: tuple[GpuPass, ...] | Callable[[dict[str, Any], RenderContext], tuple[GpuPass, ...]]
    # Optional: python values computed per frame, e.g. curve lookup tables. Each becomes a
    # storage buffer read through tab_<name>(i) (1-D float32) in WGSL.
    tables: Callable[[dict[str, Any], RenderContext], dict[str, np.ndarray]] | None = None
    table_names: tuple[str, ...] = ()
    # Optional: extra or replaced uniforms (all floats) computed from params, read as p.<name>.
    uniforms: Callable[[dict[str, Any], RenderContext], dict[str, float]] | None = None
    uniform_names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class EffectDef:
    id: str  # "blur.gaussian": stable for ever, it is saved in project files
    name: str
    category: str
    params: tuple[ParamDef, ...] = ()
    cpu: Callable[..., np.ndarray] | None = None
    gpu: GpuEffect | None = None
    make: Callable[..., Any] | None = None  # audio effects
    description: str = ""
    temporal: bool = False  # needs neighbouring frames through ctx.source_at
    identity: Callable[[dict[str, Any]], bool] | None = None  # True when these params do nothing
    tags: tuple[str, ...] = ()

    def defaults(self) -> dict[str, Any]:
        return {d.id: d.default for d in self.params}

    def param(self, pid: str) -> ParamDef | None:
        return next((d for d in self.params if d.id == pid), None)


@dataclass(slots=True)
class RenderContext:
    width: int  # pixels being rendered now
    height: int
    scale: float = 1.0  # width / timeline width
    frame: float = 0.0  # frames since the clip's start (titles and generators animate on this)
    timeline_frame: int = 0
    fps: Fraction = Fraction(24)
    duration: int = 1  # clip length in frames
    progress: float = 0.0  # transitions
    seed: int = 0
    # temporal effects: source_at(offset_in_frames) -> picture, same size as img
    source_at: Callable[[int], np.ndarray] | None = None
    source_time: float = 0.0  # seconds into the source file, for media clips
    # "start_timecode" (str) and "drop_frame" (bool) of the timeline, for burn-ins
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def time(self) -> float:
        return float(self.frame / self.fps)

    def rng(self, salt: int = 0, per_frame: bool = True) -> np.random.Generator:
        return np.random.default_rng([self.seed & 0xFFFFFFFF, salt, int(self.frame) + 1_000_000 if per_frame else 0])


_effects: dict[str, EffectDef] = {}
_loaded = _loading = False
_load_lock = RLock()  # the effects may ask for each other while they load


def register(d: EffectDef) -> EffectDef:
    if d.id in _effects and _effects[d.id] is not d:
        raise ValueError(f"effect id used twice: {d.id}")
    _effects[d.id] = d
    return d


def _load() -> None:
    """Import every module that registers effects. Add new built-in modules to BUILTIN."""
    global _loaded, _loading
    if _loaded:
        return
    with _load_lock:  # a second thread waits for the whole set instead of finding half of it
        if _loaded or _loading:
            return
        _loading = True
        from importlib import import_module

        from . import BUILTIN

        try:
            for name in BUILTIN:
                import_module(name)
            _loaded = True
        finally:
            _loading = False


def get(effect_id: str) -> EffectDef | None:
    _load()
    return _effects.get(effect_id)


def all_effects(category: str | None = None) -> list[EffectDef]:
    _load()
    return sorted((e for e in _effects.values() if category in (None, e.category)), key=lambda e: (e.category, e.name))


def resolve(inst: EffectInstance, frame: float) -> dict[str, Any]:
    """Every param of ``inst`` as a plain value at ``frame``, defaults filled in."""
    d = get(inst.type)
    out = d.defaults() if d else {}
    for k, v in inst.params.items():
        out[k] = evaluate(v, frame)
    return out
