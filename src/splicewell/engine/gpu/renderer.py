"""Draws whole FramePlans on the graphics card, step for step like engine/cpu.py.

An effect with no WGSL version, one that needs neighbouring frames, or one whose shader the driver
refuses runs in numpy: its picture is read back, changed and sent up again at that step only.
When the graphics card fails, the frame is drawn by the CPU renderer, so a caller always gets one.
"""

from __future__ import annotations

import logging
import struct
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ...effects import registry
from ...effects.registry import EffectDef, RenderContext
from ...model.types import GRADE_INPUT
from ..blend import BLEND_INDEX, BLEND_WGSL
from ..cpu import CpuRenderer, FrameSource, Ready, direct_u8, fetch, group_size
from ..geometry import Placement, decode_size, first_visible, place
from ..plan import FramePlan, FxPlan, LayerPlan, NodePlan, TransitionPlan
from ..retime import neighbours
from .device import VERTEX, WORK, Device, GpuUnavailable, Pending, Recorder, ShaderError, Tex, TooLarge
from .kernels import EffectRunner

log = logging.getLogger(__name__)
GIVE_UP_AFTER = 3  # failures in a row before the graphics card is left alone


def _shader(body: str, textures: tuple[str, ...], uniforms: str, out: str = "vec4f", kind: str = "f32") -> str:
    binds = "".join(f"@group(0) @binding({2 + i}) var {t}: texture_2d<{kind}>;\n" for i, t in enumerate(textures))
    return (f"struct U {{ {uniforms} }}\n@group(0) @binding(0) var<uniform> u: U;\n@group(0) @binding(1) var s_lin: sampler;\n{binds}{VERTEX}"
            f"{body}\n@fragment fn fs_main(@builtin(position) at: vec4f) -> @location(0) {out} {{ return run(at.xy, vec2i(at.xy)); }}\n")


PLACE_FIELDS = "mx: vec4f, my: vec4f, rect: vec4f, soft: vec4f, k: vec4f, opacity: f32, blend: f32, adjust: f32, reads: f32"
PLACE_WGSL = """
fn tap(p: vec2f) -> vec4f {
  let q = vec2f(dot(u.mx.xyz, vec3f(p, 1.0)), dot(u.my.xyz, vec3f(p, 1.0)));
  return textureSampleLevel(t_src, s_lin, q * u.k.xy, 0.0);
}
fn weights(f: f32) -> vec4f {
  return vec4f(f * (-0.5 + f * (1.0 - 0.5 * f)), 1.0 + f * f * (-2.5 + 1.5 * f), f * (0.5 + f * (2.0 - 1.5 * f)), f * f * (-0.5 + 0.5 * f));
}
// Catmull-Rom, for enlarging and turning.
fn cubic(q: vec2f) -> vec4f {
  let size = vec2f(textureDimensions(t_src));
  let x = clamp(q * u.k.xy, vec2f(0.0), vec2f(1.0)) * size - 0.5; let i = vec2i(floor(x)); let f = x - floor(x);
  let wx = weights(f.x); let wy = weights(f.y); let top = vec2i(size) - 1;
  var c = vec4f(0.0);
  for (var b = 0; b < 4; b++) { for (var a = 0; a < 4; a++) {
    c += textureLoad(t_src, clamp(i + vec2i(a, b) - 1, vec2i(0), top), 0) * (wx[a] * wy[b]);
  } }
  return vec4f(c.rgb, clamp(c.a, 0.0, 1.0));
}
struct Placed { c: vec4f, cover: f32 }
// The layer's straight colour here, its own alpha, and how much of the pixel it covers.
fn placed(at: vec2f) -> Placed {
  let q = vec2f(dot(u.mx.xyz, vec3f(at, 1.0)), dot(u.my.xyz, vec3f(at, 1.0)));
  let lo = clamp((q - u.rect.xy) / u.soft.xy + 0.5, vec2f(0.0), vec2f(1.0));
  let hi = clamp((u.rect.zw - q) / u.soft.zw + 0.5, vec2f(0.0), vec2f(1.0));
  let cover = lo.x * lo.y * hi.x * hi.y;
  if (cover <= 0.0) { return Placed(vec4f(0.0), 0.0); }
  var c: vec4f;
  if (u.reads == 1.0) {
    c = tap(at);
  } else if (u.reads == 16.0) {
    c = cubic(q);
  } else {
    c = 0.25 * (tap(at + vec2f(-0.25)) + tap(at + vec2f(0.25)) + tap(at + vec2f(-0.25, 0.25)) + tap(at + vec2f(0.25, -0.25)));
  }
  if (c.a > 1e-6) { c = vec4f(c.rgb / c.a, c.a); } else { c = vec4f(0.0); }
  return Placed(c, cover);
}
"""
OVER_WGSL = """
fn over(d: vec4f, s0: vec4f, mode: i32) -> vec4f {
  var s = s0;
  if (mode != 0) { s = vec4f(s.rgb * (1.0 - d.a) + blend(mode, d.rgb, s.rgb) * d.a, s.a); }
  let a = s.a + d.a * (1.0 - s.a);
  if (a <= 1e-6) { return vec4f(0.0); }
  return vec4f((s.rgb * s.a + d.rgb * d.a * (1.0 - s.a)) / a, a);
}
"""
COMPOSITE = _shader(BLEND_WGSL + PLACE_WGSL + OVER_WGSL + """
fn run(at: vec2f, px: vec2i) -> vec4f {
  let d = textureLoad(t_below, px, 0);
  let l = placed(at);
  let mode = i32(u.blend);
  if (u.adjust > 0.0) {
    let m = l.cover * u.opacity;
    var s = l.c;
    if (mode != 0) { s = vec4f(blend(mode, d.rgb, s.rgb), s.a); }
    let aa = d.a * (1.0 - m); let ba = s.a * m;
    let a = aa + ba;
    if (a <= 1e-6) { return vec4f(0.0); }
    return vec4f((d.rgb * aa + s.rgb * ba) / a, a);
  }
  if (l.cover <= 0.0) { return d; }
  return over(d, vec4f(l.c.rgb, l.c.a * l.cover * u.opacity), mode);
}""", ("t_src", "t_below"), PLACE_FIELDS)
PLACE_ONLY = _shader(PLACE_WGSL + """
fn run(at: vec2f, px: vec2i) -> vec4f {
  let l = placed(at);
  return vec4f(l.c.rgb, l.c.a * l.cover * u.opacity);
}""", ("t_src",), PLACE_FIELDS)
OVER_ONLY = _shader(BLEND_WGSL + OVER_WGSL + """
fn run(at: vec2f, px: vec2i) -> vec4f { return over(textureLoad(t_below, px, 0), textureLoad(t_src, px, 0), i32(u.blend)); }""",
                    ("t_src", "t_below"), "blend: f32")
# Averages blocks of 1, 2 or 4 pixels each way. ``u.last``: the input is already multiplied by alpha.
HALVE = _shader("""
// The source pixel for part ``o`` of output pixel ``i``. An odd last pixel stands alone, also between the two halvings of a 4.
fn from_px(n: i32, i: i32, o: i32, size: i32) -> i32 {
  if (n == 1) { return i; }
  if (n == 2) { return min(2 * i + o, size - 1); }
  return min(2 * min(2 * i + (o >> 1u), (size + 1) / 2 - 1) + (o & 1), size - 1);
}
fn run(at: vec2f, px: vec2i) -> vec4f {
  let n = vec2i(u.n); let size = vec2i(textureDimensions(t_src));
  var c = vec4f(0.0);
  for (var y = 0; y < n.y; y++) { for (var x = 0; x < n.x; x++) {
    var s = textureLoad(t_src, vec2i(from_px(n.x, px.x, x, size.x), from_px(n.y, px.y, y, size.y)), 0);
    if (u.premultiplied == 0.0) { s = vec4f(s.rgb * s.a, s.a); }
    c += s;
  } }
  return c / f32(n.x * n.y);
}""", ("t_src",), "n: vec2f, premultiplied: f32")
MIX = _shader("""
fn run(at: vec2f, px: vec2i) -> vec4f {
  var m = textureLoad(t_m, min(px, vec2i(textureDimensions(t_m)) - 1), 0).r;
  if (u.invert > 0.0) { m = 1.0 - m; }
  if (u.masked == 0.0) { m = 1.0; }
  return textureLoad(t_a, px, 0) + (textureLoad(t_b, px, 0) - textureLoad(t_c, px, 0)) * (m * u.amount);
}""", ("t_a", "t_b", "t_c", "t_m"), "amount: f32, masked: f32, invert: f32")
TIMES = _shader("fn run(at: vec2f, px: vec2i) -> vec4f { return textureLoad(t_a, px, 0) * textureLoad(t_b, px, 0).r; }", ("t_a", "t_b"), "x: f32")
FROM_FLOAT = _shader("fn run(at: vec2f, px: vec2i) -> vec4f { return textureLoad(t_a, px, 0); }", ("t_a",), "x: f32")
FROM_16 = _shader("fn run(at: vec2f, px: vec2i) -> vec4f { return vec4f(textureLoad(t_a, px, 0)) / 65535.0; }", ("t_a",), "x: f32", kind="u32")
_FINISH = """
fn finish(at: vec2f, px: vec2i) -> vec4f {
  let c = textureLoad(t_a, px, 0);
  let a = clamp(c.a, 0.0, 1.0);
  if (u.alpha > 0.0) { return vec4f(c.rgb, a); }
  return vec4f(c.rgb * a, 1.0);
}
"""
TO_8 = _shader(_FINISH + """
fn run(at: vec2f, px: vec2i) -> vec4f {
  let c = finish(at, px);
  let q = at + 5.588238 * u.frame;
  let n = (fract(52.9829189 * fract(dot(q, vec2f(0.06711056, 0.00583715)))) - 0.5) * u.dither;
  return vec4f(c.rgb + n / 255.0, c.a);
}""", ("t_a",), "alpha: f32, dither: f32, frame: f32")
TO_16 = _shader(_FINISH + "fn run(at: vec2f, px: vec2i) -> vec4u { return vec4u(clamp(finish(at, px), vec4f(0.0), vec4f(1.0)) * 65535.0 + 0.5); }",
                ("t_a",), "alpha: f32, dither: f32, frame: f32", out="vec4u")


def _f(*v: float) -> bytes:
    return struct.pack(f"<{len(v)}f", *v)


class Pic:
    """A picture that lives on the graphics card, in memory or both, moved only when needed."""

    __slots__ = ("r", "_tex", "_arr", "opaque")

    def __init__(self, r: GpuRenderer, tex: Tex | None = None, arr: np.ndarray | None = None, opaque: bool = False):
        self.r, self._tex, self._arr, self.opaque = r, tex, arr, opaque

    @property
    def size(self) -> tuple[int, int]:
        return (self._tex.w, self._tex.h) if self._tex is not None else (self._arr.shape[1], self._arr.shape[0])

    @property
    def tex(self) -> Tex:
        if self._tex is None:
            # Only a read-only array is sure to hold the same picture the next time it turns up.
            r, fixed = self.r, not self._arr.flags.writeable
            self._tex = r._uploaded(self._arr) if fixed else r._usable(r.rec.upload(self._arr))
        return self._tex

    @property
    def arr(self) -> np.ndarray:
        if self._arr is None:
            a = self.r.rec.read(self.r._as_work(self._tex)).astype(np.float32)
            a.setflags(write=False)
            self._arr = a
        return self._arr


class GpuRenderer:
    """Safe to call from several threads. Decoding happens side by side, drawing one frame at a time."""

    parallel = True  # worth calling from two or three threads: decoding, drawing and reading back overlap

    def __init__(self, source: FrameSource, device: Device | None = None, texture_bytes: int = 512 * 1024 * 1024):
        self.source = source
        self.cpu = CpuRenderer(source)
        self.dev = device or Device()
        self.timings: dict[str, float] | None = None  # set to {} to measure each stage (slower)
        self.stats = {"frames": 0, "cpu_frames": 0, "cpu_effects": 0, "uploads": 0, "upload_hits": 0, "device_resets": 0}
        self.failure = ""  # why the graphics card is no longer used, for the user
        self._failures = 0
        self._lock = threading.RLock()
        self._local = threading.local()
        self._limit = texture_bytes
        self._decoders = ThreadPoolExecutor(4, "decode")
        self._start()

    def _start(self) -> None:
        self.rec = Recorder(self.dev)
        self.run = EffectRunner(self.rec)
        self._textures: OrderedDict[int, tuple[weakref.ref, Tex]] = OrderedDict()  # by id of the array
        self._texture_bytes = 0
        self._broken: set[str] = set()  # effects whose shader the driver refuses

    @property
    def name(self) -> str:
        return "CPU (the graphics card stopped working)" if self.failure else f"{self.dev.name} ({self.dev.backend})"

    @property
    def complete(self) -> bool:
        """False when the last picture this thread rendered lacks something, such as a missing file."""
        return getattr(self._local, "complete", True)

    # ---- public calls

    def render(self, plan: FramePlan, width: int, height: int) -> np.ndarray:
        return self.begin(plan, width, height, "float").result()

    def render_u8(self, plan: FramePlan, width: int, height: int, dither: bool = False, alpha: bool = False) -> np.ndarray:
        return self.begin(plan, width, height, "u8", dither=dither, alpha=alpha).result()

    def render_u16(self, plan: FramePlan, width: int, height: int, alpha: bool = False) -> np.ndarray:
        return self.begin(plan, width, height, "u16", alpha=alpha).result()

    def begin(self, plan: FramePlan, width: int, height: int, kind: str = "u8", dither: bool = False, alpha: bool = False):
        """Record and send a frame, and return at once with something whose ``result()`` waits for it.

        Two or three frames in flight let decoding, drawing and reading back overlap.
        """
        kw = {"alpha": alpha} if kind != "float" else {}
        if dither and kind == "u8":
            kw["dither"] = True
        fallback = lambda: self._on_cpu(plan, width, height, kind, kw)  # noqa: E731
        if self.failure:
            return Ready(fallback())
        self._local.complete = True
        if kind == "u8" and (out := direct_u8(self.source, plan, width, height)) is not None:
            return Ready(out)
        pics = self._decode(plan, width, height)
        for attempt in (0, 1):
            try:
                with self._lock:
                    pending = self._begin(plan, width, height, kind, dither, alpha, pics)
                return _Pending(self, pending, fallback)
            except TooLarge as e:
                log.info("Drawing this frame on the processor: %s", e)
                break
            except Exception as e:
                if not self._recover(e, attempt):
                    break
        return Ready(fallback())

    def close(self) -> None:
        self._decoders.shutdown(wait=False, cancel_futures=True)
        with self._lock:
            self._textures.clear()
            self._texture_bytes = 0
            self.rec.abandon()
            self.rec.trim(0)

    # ---- failures

    def _on_cpu(self, plan, w, h, kind, kw) -> np.ndarray:
        self.stats["cpu_frames"] += 1
        out = self.cpu.begin(plan, w, h, kind, **kw).result()
        self._local.complete = self.cpu.complete
        return out

    def _recover(self, e: Exception, attempt: int) -> bool:
        """Free what we hold, or open the device again. True to try the frame once more."""
        with self._lock:
            self._failures += 1
            memory = isinstance(e, self.dev.wgpu.GPUOutOfMemoryError) or "memory" in str(e).lower()
            log.warning("The graphics card failed on a frame (%s): %s", "out of memory" if memory else type(e).__name__, e)
            if self._failures >= GIVE_UP_AFTER * 2:
                self.failure = f"The graphics card stopped working, so pictures are drawn on the processor. Restart the app to try it again. ({e})"
                log.error(self.failure)
                return False
            try:
                self.rec.abandon()
                self._textures.clear()
                self._texture_bytes = 0
                self.rec.trim(0)
                if memory:
                    self._limit //= 2
                    self.rec.pool_bytes //= 2
                else:
                    self.rec.wait()  # fails when the device is lost
            except Exception:
                try:
                    self.dev = Device()
                    self.stats["device_resets"] += 1
                    self._start()
                except GpuUnavailable as e2:
                    self.failure = f"The graphics card stopped working, so pictures are drawn on the processor. ({e2})"
                    log.error(self.failure)
                    return False
        return attempt == 0

    # ---- decoding

    @staticmethod
    def _key(l: LayerPlan, size: tuple[int, int]) -> tuple:
        return (l.path, l.time, size, l.retime if l.retime != "nearest" else "")

    def _load(self, l: LayerPlan, size: tuple[int, int]) -> np.ndarray | None:
        raw = getattr(self.source, "picture_u8", None)
        still = l.retime == "nearest" or l.source_fps <= 0 or neighbours(l.time, l.source_fps, l.speed)[2] == 0
        if raw is not None and still:
            return raw(l.path, l.media_kind, l.time, size)
        return fetch(self.source, self.cpu.retimer, l, size)

    def _decode(self, plan: FramePlan, w: int, h: int) -> dict[tuple, np.ndarray | None]:
        """Every source picture the frame needs, decoded before the lock is taken."""
        t0 = time.perf_counter()
        want: dict[tuple, tuple[LayerPlan, tuple[int, int]]] = {}

        def visit(p: FramePlan, w: int, h: int) -> None:
            for item in p.items[first_visible(p, w, h) :]:
                for l in (item.a, item.b) if isinstance(item, TransitionPlan) else (item,):
                    if l is None or l.opacity <= 0:
                        continue
                    if l.source == "group":
                        visit(l.group, *group_size(l, p, w, h))
                    elif l.source == "media" and not (all(l.native) and place(l.transform, *l.native, p.width, p.height, w, h, l.native) is None):
                        size = decode_size(l, p, w, h)
                        want[self._key(l, size)] = (l, size)

        visit(plan, w, h)
        todo = list(want.items())
        if len(todo) == 1:
            out = {todo[0][0]: self._load(*todo[0][1])}
        else:
            out = dict(zip((k for k, _ in todo), self._decoders.map(lambda kv: self._load(*kv[1]), todo), strict=True))
        if self.timings is not None:
            self._add_time("decode", t0)
        return out

    def _add_time(self, stage: str, t0: float) -> None:
        self.timings[stage] = self.timings.get(stage, 0.0) + time.perf_counter() - t0

    def _timed(self, stage: str, t0: float) -> None:
        if self.timings is not None:
            self.rec.wait()
            self._add_time(stage, t0)

    # ---- textures

    def _pass(self, code: str, size: tuple[int, int], textures: tuple[Tex, ...], uniforms: bytes, label: str, format: str = WORK) -> Tex:
        return self.rec.draw(self.rec.texture(*size, format), code, textures, uniforms, label=label)

    def _usable(self, t: Tex) -> Tex:
        """A version that every shader can filter."""
        if t.format == "rgba16uint":
            return self._pass(FROM_16, (t.w, t.h), (t,), b"", "convert")
        if t.format == "rgba32float":
            return self._as_work(t)
        return t

    def _as_work(self, t: Tex) -> Tex:
        return t if t.format == WORK else self._pass(FROM_FLOAT, (t.w, t.h), (t,), b"", "convert")

    def _source(self, l: LayerPlan, size: tuple[int, int], pics: dict) -> Tex | None:
        key = self._key(l, size)
        arr = pics[key] if key in pics else self._load(l, size)
        return None if arr is None else self._uploaded(arr)

    def _uploaded(self, arr: np.ndarray) -> Tex:
        """The texture for a picture from memory, kept for as long as that very array lives.

        So a held frame or a title at rest is sent once, and a file that changed can never show its old picture.
        """
        hit = self._textures.get(id(arr))
        if hit is not None:
            if hit[0]() is arr:
                self._textures.move_to_end(id(arr))
                self.stats["upload_hits"] += 1
                return hit[1]
            self._drop(id(arr))
        for k in [k for k, (ref, _) in self._textures.items() if ref() is None]:
            self._drop(k)
        t = self._usable(self.rec.upload(arr))
        self.stats["uploads"] += 1
        self._textures[id(arr)] = (weakref.ref(arr), t)
        self._texture_bytes += t.nbytes
        while len(self._textures) > 1 and self._texture_bytes > self._limit:
            self._drop(next(iter(self._textures)))
        return t

    def _drop(self, key: int) -> None:
        self._texture_bytes -= self._textures.pop(key)[1].nbytes

    # ---- effects and grades

    def _effect(self, d: EffectDef, params: dict, ctx: RenderContext, a: Pic | None = None, b: Pic | None = None) -> Pic:
        if d.gpu is not None and not d.temporal and d.id not in self._broken:
            try:
                return Pic(self, self.run.run(d, params, ctx, a.tex if a else None, b.tex if b else None))
            except ShaderError as e:
                if d.cpu is None:
                    raise
                self._broken.add(d.id)
                log.warning("This graphics card cannot run an effect, so the processor does it. %s", e)
        self.stats["cpu_effects"] += 1
        out = d.cpu(*((a.arr, b.arr) if b else (a.arr if a else None,)), params, ctx)
        return Pic(self, arr=np.asarray(out, np.float32))

    def _effects(self, img: Pic, effects: tuple[FxPlan, ...], ctx: RenderContext) -> Pic:
        for fx in effects:
            d = registry.get(fx.type)
            if d and (d.cpu or d.gpu):
                img = self._effect(d, fx.params, ctx, img)
        return img

    def _matte(self, img: Pic, mattes: tuple[FxPlan, ...], ctx: RenderContext) -> Tex | None:
        out = None
        for fx in mattes:
            d = registry.get(fx.type)
            if not d or not (d.cpu or d.gpu):
                continue
            m = None
            if d.gpu is not None and d.id not in self._broken:
                try:
                    m = self.run.run(d, fx.params, ctx, img.tex)
                except ShaderError as e:
                    self._broken.add(d.id)
                    log.warning("This graphics card cannot run a matte, so the processor does it. %s", e)
            if m is None:
                self.stats["cpu_effects"] += 1
                one = np.asarray(d.cpu(img.arr, fx.params, ctx), np.float32)
                m = self._usable(self.rec.upload(np.repeat(one[..., None], 4, 2)))
            out = m if out is None else self._pass(TIMES, img.size, (out, m), b"", "matte")
        return out

    def _mix(self, a: Tex, b: Tex, c: Tex, m: tuple[Tex | None, bool, float]) -> Tex:
        """a + (b - c) * matte"""
        tex, invert, amount = m
        return self._pass(MIX, (a.w, a.h), (a, b, c, tex or self.rec.blank), _f(amount, tex is not None, invert), "grade mix")

    def _grade(self, img: Pic, nodes: tuple[NodePlan, ...], ctx: RenderContext) -> Pic:
        done: dict[str, Pic] = {GRADE_INPUT: img}
        layers: dict[str, tuple[Pic, tuple]] = {}
        whole = (None, False, 1.0)
        out = img
        for n in nodes:
            ids = [i for i in n.inputs if i in done] or [GRADE_INPUT]
            src = done[ids[0]]
            if n.mix == "parallel" and len(ids) > 1:
                base = done.get(n.base, img).tex
                acc = src.tex
                for i in ids[1:]:
                    acc = self._mix(acc, done[i].tex, base, whole)
                src = Pic(self, acc)
            elif n.mix == "layer" and len(ids) > 1:
                acc = src.tex
                for i in ids[1:]:
                    pic, m = layers.get(i, (img, whole))
                    acc = self._mix(acc, pic.tex, acc, m)
                src = Pic(self, acc)
            raw = self._effects(src, n.effects, ctx)
            m = (self._matte(src, n.matte, ctx) if n.matte else None, n.invert_matte, n.opacity)
            out = raw if raw is src or (n.opacity == 1 and m[0] is None) else Pic(self, self._mix(src.tex, raw.tex, src.tex, m))
            done[n.id] = out
            layers[n.id] = (raw, m)
        return out

    # ---- layers

    def _prepared(self, img: Pic, p: Placement) -> tuple[Tex, tuple[int, int]]:
        """The picture ready to be sampled: halved as often as needed and multiplied by its alpha."""
        t, (hx, hy) = img.tex, p.halvings
        if p.is_copy:
            hx = hy = 0
        left, flat = [hx, hy], img.opaque
        while left[0] or left[1] or not flat:
            n = [2 ** min(2, v) for v in left]
            t = self._pass(HALVE, tuple(_halved(s, min(2, v)) for s, v in zip((t.w, t.h), left, strict=True)), (t,), _f(*n, flat), "shrink")
            left = [v - min(2, v) for v in left]
            flat = True
        return t, (hx, hy)

    def _uniforms(self, p: Placement, t: Tex, halvings: tuple[int, int], opacity: float, blend: str, adjusting: bool) -> bytes:
        kx, ky = 0.5 ** halvings[0], 0.5 ** halvings[1]
        m = p.matrix
        reads = 1 if p.is_copy else 16 if p.is_cubic else 4
        return _f(*m[0], 0, *m[1], 0, *p.rect, *p.soft, kx / t.w, ky / t.h, 0, 0, opacity, BLEND_INDEX.get(blend, 0), adjusting, reads)

    def _drawn(self, plan: FramePlan, l: LayerPlan, w: int, h: int, below: Tex | None, pics: dict) -> tuple[Pic, Placement] | None:
        """Mirrors CpuRenderer._drawn."""
        canvas = l.source in ("adjustment", "generator")
        tw, th = plan.width, plan.height
        if canvas and place(l.transform, w, h, tw, th, w, h, canvas=True) is None:
            return None
        if l.source == "media" and all(l.native) and place(l.transform, *l.native, tw, th, w, h, l.native) is None:
            return None
        native = l.native
        t0 = time.perf_counter()
        if l.source == "adjustment":
            img = Pic(self, below)
        elif l.source == "generator":
            d = registry.get(l.generator.type)
            if d is None or not (d.cpu or d.gpu):
                return None
            img = self._effect(d, l.generator.params, self.cpu.context(plan, l, w, h))
            self._timed("titles and generators", t0)
        elif l.source == "group":
            native = (l.group.width, l.group.height)
            size = group_size(l, plan, w, h)
            if place(l.transform, *size, tw, th, w, h, native) is None:
                return None
            img = Pic(self, self._render(l.group, *size, pics))
        else:
            t = self._source(l, decode_size(l, plan, w, h), pics)
            if t is None:
                self._local.complete = False
                return None
            img = Pic(self, t, opaque=l.opaque and not l.effects and not l.grade)
        sw, sh = img.size
        p = place(l.transform, sw, sh, tw, th, w, h, native, canvas)
        if p is None:
            return None
        if l.effects or l.grade:
            ctx = self.cpu.layer_context(plan, l, sw, sh, w, h)
            t0 = time.perf_counter()
            img = self._effects(img, l.effects, ctx)
            self._timed("effects", t0)
            t0 = time.perf_counter()
            img = self._grade(img, l.grade, ctx)
            self._timed("grade", t0)
        return img, p

    def _layer(self, plan: FramePlan, l: LayerPlan, w: int, h: int, below: Tex, pics: dict, alone: bool) -> Tex | None:
        """The canvas with this layer on it, or with ``alone`` the placed layer by itself. None when nothing is seen."""
        got = self._drawn(plan, l, w, h, below, pics) if l.opacity > 0 else None
        if got is None:
            return None
        img, p = got
        t0 = time.perf_counter()
        t, halved = self._prepared(img, p)
        u = self._uniforms(p, t, halved, l.opacity, l.blend, l.source == "adjustment" and not alone)
        if alone:
            out = self._pass(PLACE_ONLY, (w, h), (t,), u, "place")
        else:
            out = self._pass(COMPOSITE, (w, h), (t, below), u, "composite")
        self._timed("place and blend", t0)
        return out

    def _transition(self, plan: FramePlan, item: TransitionPlan, w: int, h: int, canvas: Tex, pics: dict) -> Tex:
        sides = [self._layer(plan, x, w, h, canvas, pics, True) if x else None for x in (item.a, item.b)]
        t0 = time.perf_counter()
        a, b = (Pic(self, s or self.rec.clear(self.rec.texture(w, h), (0, 0, 0, 0))) for s in sides)
        d = registry.get(item.type)
        if d is None or not (d.cpu or d.gpu):
            d = registry.get("transition.dissolve")
        ctx = self.cpu.context(plan, item, w, h)
        ctx.progress = item.progress
        out = self._effect(d, item.params, ctx, a, b).tex
        out = self._pass(OVER_ONLY, (w, h), (out, canvas), _f(BLEND_INDEX.get((item.b or item.a).blend, 0)), "composite")
        self._timed("transitions", t0)
        return out

    def _render(self, plan: FramePlan, w: int, h: int, pics: dict) -> Tex:
        first = first_visible(plan, w, h)
        while True:
            canvas = self.rec.clear(self.rec.texture(w, h), plan.background)
            for i, item in enumerate(plan.items[first:]):
                if isinstance(item, TransitionPlan):
                    canvas = self._transition(plan, item, w, h, canvas, pics)
                    continue
                out = self._layer(plan, item, w, h, canvas, pics, False)
                if out is not None:
                    canvas = out
                elif i == 0 and first:  # the picture that hid the rest is missing, so show the rest
                    first = 0
                    break
            else:
                break
        if plan.grade:
            t0 = time.perf_counter()
            canvas = self._grade(Pic(self, canvas), plan.grade, self.cpu.context(plan, None, w, h)).tex
            self._timed("grade", t0)
        return canvas

    def _begin(self, plan: FramePlan, w: int, h: int, kind: str, dither: bool, alpha: bool, pics: dict) -> Pending:
        t0 = time.perf_counter()
        for arr in pics.values():
            if arr is not None:
                self._uploaded(arr)
        self._timed("upload", t0)
        out = self._render(plan, w, h, pics)
        t0 = time.perf_counter()
        u = _f(alpha, dither, plan.frame % 64)
        if kind == "u8":
            out = self._pass(TO_8, (w, h), (out,), u, "to 8 bits", "rgba8unorm")
        elif kind == "u16":
            out = self._pass(TO_16, (w, h), (out,), u, "to 16 bits", "rgba16uint")
        else:
            out = self._as_work(out)
        self._timed("convert", t0)
        self.stats["frames"] += 1
        return self.rec.start_read(out)


def _halved(n: int, times: int) -> int:
    for _ in range(times):
        n = (n + 1) // 2 if n > 1 else 1
    return n


class _Pending:
    def __init__(self, r: GpuRenderer, pending: Pending, fallback: Callable[[], np.ndarray]):
        self._r, self._p, self._fallback = r, pending, fallback

    def result(self) -> np.ndarray:
        r, t0 = self._r, time.perf_counter()
        try:
            out = self._p.result()
        except Exception as e:
            r._recover(e, 1)
            return self._fallback()
        r._failures = 0
        if r.timings is not None:
            r._add_time("read back", t0)
        return out.astype(np.float32) if out.dtype == np.float16 else out
