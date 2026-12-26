"""Runs a GpuEffect: builds the WGSL around the author's code, fills in params, runs the passes."""

from __future__ import annotations

import re
import struct
from typing import Any

import numpy as np

from ...effects.registry import EffectDef, GpuEffect, RenderContext
from .device import VERTEX, WORK, Recorder, ShaderError, Tex

# Words WGSL keeps for itself that make sensible param ids. ``p.filter`` still works in effect code.
RESERVED = frozenset("""
alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let loop override
requires return struct switch true var while active async auto await become cast catch class common demote do enum export extends
extern external fallthrough filter final finally friend from get goto groupshared highp impl implements import inline instanceof
interface layout lowp macro match mediump meta mod module move mut mutable namespace new noinline of operator package packoffset
pass patch pixelfragment precise precision private protected pub public readonly ref register regardless resource restrict self set
shared sizeof smooth snorm static std subroutine super target template this throw typedef union unless unorm unsafe unsized use
using varying virtual volatile where with write yield final texture
""".split())

CTX = struct.Struct("<16f")
CTX_WGSL = """struct Ctx {
  size: vec2f, tex: vec2f,
  out: vec2f, scale: f32, time: f32,
  frame: f32, progress: f32, duration: f32, fps: f32,
  seed: f32, timeline_frame: f32, pass_index: f32, _pad: f32,
}
"""


def _field(pid: str) -> str:
    return pid + "_" if pid in RESERVED else pid


def param_fields(d: EffectDef, g: GpuEffect) -> tuple[tuple[str, str], ...]:
    """(name, WGSL type) of every member of ``p``, in order."""
    out: dict[str, str] = {}
    for q in d.params:
        t = {"float": "f32", "int": "f32", "bool": "f32", "choice": "f32", "color": "vec4f", "wheel": "vec4f", "point": "vec2f"}.get(q.kind)
        if t:
            out[q.id] = t
    for n in g.uniform_names:
        out[n] = "f32"
    # Wide ones first, so nothing needs padding.
    order = {"vec4f": 0, "vec2f": 1, "f32": 2}
    return tuple(sorted(out.items(), key=lambda kv: order[kv[1]]))


def pack_params(d: EffectDef, g: GpuEffect, params: dict[str, Any], extra: dict[str, float]) -> bytes:
    vals: list[float] = []
    for name, t in param_fields(d, g):
        v = extra[name] if name in extra else params.get(name)
        q = d.param(name)
        if t == "vec4f":
            c = [float(x) for x in v][:4]
            vals += c + [1.0] * (4 - len(c))
        elif t == "vec2f":
            vals += [float(v[0]), float(v[1])]
        elif q is not None and q.kind == "choice" and name not in extra:
            vals.append(float(next((i for i, c in enumerate(q.choices) if c[0] == v), 0)))
        else:
            vals.append(float(v if v is not None else 0.0))
    return struct.pack(f"<{len(vals)}f", *vals) if vals else bytes(16)


def build_shader(d: EffectDef, g: GpuEffect, author_code: str, filterable: tuple[bool, bool, bool]) -> tuple[str, str, int]:
    """(full WGSL, the author's code, lines before the author's code)."""
    fields = param_fields(d, g)
    code = author_code
    for name, _ in fields:
        if name in RESERVED:
            code = re.sub(rf"\bp\.{name}\b", f"p.{_field(name)}", code)
    members = "".join(f"  {_field(n)}: {t},\n" for n, t in fields) or "  _none: f32,\n"
    head = [CTX_WGSL, "struct P {\n", members, "}\nstruct U { ctx: Ctx, p: P }\n",
            "@group(0) @binding(0) var<uniform> u_all: U;\n@group(0) @binding(1) var s_lin: sampler;\n"]
    for i, name in enumerate(("t_in", "t_orig", "t_b")):
        head.append(f"@group(0) @binding({2 + i}) var {name}: texture_2d<f32>;\n")
    for i, name in enumerate(g.table_names):
        head.append(f"@group(0) @binding({5 + i}) var<storage, read> b_{name}: array<f32>;\n"
                    f"fn tab_{name}(i: i32) -> f32 {{ return b_{name}[clamp(i, 0, i32(arrayLength(&b_{name})) - 1)]; }}\n")
    for suffix, tex, hw in zip(("", "0", "_b"), ("t_in", "t_orig", "t_b"), filterable, strict=True):
        head.append(f"fn load{suffix}(q: vec2i) -> vec4f {{ return textureLoad({tex}, clamp(q, vec2i(0), vec2i(textureDimensions({tex})) - 1), 0); }}\n")
        if hw:
            head.append(f"fn samp{suffix}(uv: vec2f) -> vec4f {{ return textureSampleLevel({tex}, s_lin, uv, 0.0); }}\n")
        else:
            head.append(f"""fn samp{suffix}(uv: vec2f) -> vec4f {{
  let x = clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(textureDimensions({tex})) - 0.5; let i = vec2i(floor(x)); let f = x - floor(x);
  return mix(mix(load{suffix}(i), load{suffix}(i + vec2i(1, 0)), f.x), mix(load{suffix}(i + vec2i(0, 1)), load{suffix}(i + vec2i(1, 1)), f.x), f.y);
}}
""")
    head.append(VERTEX)
    head.append("""var<private> ctx: Ctx;
var<private> p: P;
@fragment fn fs_main(@builtin(position) at: vec4f) -> @location(0) vec4f {
  ctx = u_all.ctx; p = u_all.p;
  return effect(at.xy / ctx.out, vec2i(at.xy));
}
""")
    h = "".join(head)
    return h + code + "\n", code, h.count("\n")


class EffectRunner:
    def __init__(self, rec: Recorder, work: str = WORK):
        self.rec, self.work = rec, work
        self._shaders: dict[tuple, tuple[str, str, int]] = {}

    def run(self, d: EffectDef, params: dict[str, Any], ctx: RenderContext, img: Tex | None = None, img_b: Tex | None = None) -> Tex:
        """The effect's picture as a new texture, the size of ``img`` (or of ``ctx`` without one)."""
        g = d.gpu
        assert g is not None
        rec, dev = self.rec, self.rec.dev
        w, h = (img.w, img.h) if img is not None else (ctx.width, ctx.height)
        orig = img or rec.blank
        second = img_b or rec.blank
        tables = g.tables(params, ctx) if g.tables else {}
        missing = [n for n in g.table_names if n not in tables]
        if missing:
            raise ShaderError(f"{d.id}: tables() did not return {', '.join(missing)}, named in table_names.")
        buffers = tuple(dev.table(np.asarray(tables[n])) for n in g.table_names)
        extra = {k: float(v) for k, v in g.uniforms(params, ctx).items()} if g.uniforms else {}
        missing = [n for n in g.uniform_names if n not in extra]
        if missing:
            raise ShaderError(f"{d.id}: uniforms() did not return {', '.join(missing)}, named in uniform_names.")
        packed = pack_params(d, g, params, extra)
        cur = orig
        passes = tuple(g.passes(params, ctx)) if callable(g.passes) else g.passes
        if not passes:
            raise ShaderError(f"{d.id}: has no GPU passes.")
        for i, ps in enumerate(passes):
            last = i == len(passes) - 1
            k = 1.0 if last else ps.scale
            out = dev.texture(max(1, round(w * k)), max(1, round(h * k)), self.work)
            head = CTX.pack(w, h, cur.w, cur.h, out.w, out.h, ctx.scale, ctx.time, ctx.frame, ctx.progress, ctx.duration, float(ctx.fps),
                            float(ctx.seed & 0xFFFFFF), ctx.timeline_frame, i, 0.0)
            f32ok = "float32-filterable" in dev.features
            hw = tuple(t.format != "rgba32float" or f32ok for t in (cur, orig, second))
            key = (d.id, ps.code, g.uniform_names, g.table_names, hw)
            built = self._shaders.get(key) or self._shaders.setdefault(key, build_shader(d, g, ps.code, hw))
            label = d.id if len(passes) == 1 else f"{d.id}, pass {i + 1}"
            rec.draw(out, built[0], (cur, orig, second), head + packed, buffers, label, built[1], built[2])
            cur = out
        return cur
