"""The graphics device and what can be shared between threads: pipelines, textures, buffers.

Working textures are ``rgba16float``. Reasons, for the three systems we aim at:

* It can be drawn to, sampled with a hardware bilinear filter and copied on every wgpu
  backend. ``rgba32float`` has no filtering on Apple M1 and M2, and is optional elsewhere.
* It keeps values below 0 and above 1, which the picture contract needs, and holds 11
  significant bits, finer than a 10-bit export. A 4K picture takes 66 MB instead of 133.
* The numpy reference keeps 32 bits, so tiny differences are expected. The parity
  tolerance in tests/helpers.py is far above them.

Drawing uses a full-screen triangle and a fragment shader for each pass. Compute shaders would
need a write-only storage format and tile less well on Apple chips, for no gain here.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict, deque

import numpy as np

log = logging.getLogger(__name__)

WORK = "rgba16float"
BYTES = {"rgba8unorm": 4, "rgba16float": 8, "rgba16uint": 8, "rgba16unorm": 8, "rgba32float": 16, "rgba8uint": 4}
UNFILTERED = {"rgba32float": "unfilterable-float", "rgba16uint": "uint", "rgba8uint": "uint"}
UNIFORM_CHUNK = 256 * 1024

VERTEX = """
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i32(i & 1u) * 4 - 1), f32(i32(i >> 1u) * 4 - 1), 0.0, 1.0);
}
"""


class GpuUnavailable(RuntimeError):
    """No usable adapter, or the device stopped working."""


class TooLarge(ValueError):
    """The picture does not fit in a texture."""


class ShaderError(ValueError):
    """A WGSL mistake, worded with the effect and the line in its own code."""


def readable_error(message: str, label: str, code: str, header_lines: int) -> str:
    """Point a naga message at the author's code instead of the generated file."""
    lines = code.splitlines()
    first = None

    def fix(m: re.Match) -> str:
        nonlocal first
        n = int(m[1]) - header_lines
        if n < 1:
            return f"{label}, generated header line {m[1]}"
        first = first or n
        return f"{label}, line {n}, column {m[2]}"

    body = re.sub(r"wgsl:(\d+):(\d+)", fix, message)
    what = next((x.strip() for x in message.splitlines() if "error" in x.lower() and x.strip().lower() != "validation error"), "")
    what = re.sub(r"^Shader '.*?' (parsing|validation) error:\s*", "", what)
    source = f"\n    {lines[first - 1].strip()}" if first and first <= len(lines) else ""
    where = f"{label}, line {first}" if first else label
    return f"{where}: {what}{source}\n\n{body}"


class Tex:
    """A pooled texture. Its memory goes back to the pool when the last reference is dropped.

    That is safe while commands are still being recorded, because the GPU runs them in order.
    """

    __slots__ = ("raw", "view", "w", "h", "format", "_pool", "__weakref__")

    def __init__(self, raw, view, w: int, h: int, format: str, pool: deque | None):
        self.raw, self.view, self.w, self.h, self.format, self._pool = raw, view, w, h, format, pool

    @property
    def nbytes(self) -> int:
        return self.w * self.h * BYTES[self.format]

    def __del__(self):
        if self._pool is not None:
            self._pool.append((self.raw, self.view))  # atomic, so it needs no lock


class Device:
    """One wgpu device. Safe to share between threads; each thread records with its own Recorder."""

    def __init__(self, adapter=None):
        try:
            import wgpu
        except Exception as e:  # a missing or broken native library must not stop the app
            raise GpuUnavailable(f"wgpu could not be loaded: {e}") from e
        self.wgpu = wgpu
        try:
            adapter = adapter or wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            if adapter is None:
                raise GpuUnavailable("No graphics adapter was found.")
            want = {"float32-filterable", "texture-format16bit-norm"} & set(adapter.features)
            # Ask for what the adapter really has: the WebGPU defaults stop at 8192 pixels and 128 MB tables.
            have = adapter.limits
            limits = {k: have[k] for k in ("max-texture-dimension-2d", "max-buffer-size", "max-storage-buffer-binding-size",
                                           "max-storage-buffers-per-shader-stage") if k in have}
            self.raw = adapter.request_device_sync(required_features=sorted(want), required_limits=limits)
        except GpuUnavailable:
            raise
        except Exception as e:
            raise GpuUnavailable(f"The graphics adapter could not be opened: {e}") from e
        self.info = dict(adapter.info)
        self.name = self.info.get("device") or self.info.get("description") or "GPU"
        self.backend = self.info.get("backend_type", "")
        self.is_software = self.info.get("adapter_type") == "CPU"
        self.features = want
        self.max_size = int(self.raw.limits["max-texture-dimension-2d"])
        self.max_tables = int(self.raw.limits["max-storage-buffers-per-shader-stage"])
        self.queue = self.raw.queue
        self.lost = False
        self.sampler = self.raw.create_sampler(mag_filter="linear", min_filter="linear", mipmap_filter="linear")
        self._lock = threading.Lock()
        self._pipelines: dict[tuple, tuple] = {}
        self._layouts: dict[tuple, object] = {}
        self._tables: OrderedDict[bytes, object] = OrderedDict()
        self._table_bytes = 0
        self._chunks: deque = deque()
        self._staging: dict[int, deque] = {}
        self.stats = {"pipelines": 0, "passes": 0}

    # ---- buffers

    def table(self, data: np.ndarray):
        """A storage buffer holding ``data`` as float32, shared by content."""
        import hashlib

        arr = np.ascontiguousarray(data, np.float32).reshape(-1)
        if arr.size == 0:
            arr = np.zeros(1, np.float32)
        key = hashlib.blake2b(arr.view(np.uint8), digest_size=16).digest()
        with self._lock:
            hit = self._tables.get(key)
            if hit is not None:
                self._tables.move_to_end(key)
                return hit
        u = self.wgpu.BufferUsage
        buf = self.raw.create_buffer_with_data(data=arr, usage=u.STORAGE | u.COPY_DST)
        with self._lock:
            self._tables[key] = buf
            self._table_bytes += buf.size
            while len(self._tables) > 1 and (self._table_bytes > 256 * 1024 * 1024 or len(self._tables) > 512):
                self._table_bytes -= self._tables.popitem(last=False)[1].size
        return buf

    def uniform_chunk(self):
        try:
            return self._chunks.pop()
        except IndexError:
            u = self.wgpu.BufferUsage
            return self.raw.create_buffer(size=UNIFORM_CHUNK, usage=u.UNIFORM | u.COPY_DST)

    def give_chunk(self, buf) -> None:
        if len(self._chunks) < 8:
            self._chunks.append(buf)

    def staging(self, size: int):
        pool = self._staging.setdefault(size, deque())
        try:
            return pool.pop()
        except IndexError:
            u = self.wgpu.BufferUsage
            return self.raw.create_buffer(size=size, usage=u.MAP_READ | u.COPY_DST)

    def give_staging(self, buf) -> None:
        pool = self._staging.setdefault(buf.size, deque())
        if len(pool) < 3:
            pool.append(buf)
        if len(self._staging) > 6:
            for size in [k for k in self._staging if k != buf.size][:-3]:
                self._staging.pop(size, None)

    # ---- pipelines

    def pipeline(self, code: str, out_format: str, tex_kinds: tuple[str, ...], n_buffers: int, label: str = "", user_code: str = "",
                 header_lines: int = 0):
        """Bindings: 0 uniforms, 1 sampler, 2.. textures, then read-only storage buffers."""
        key = (code, out_format, tex_kinds, n_buffers)
        hit = self._pipelines.get(key)
        if hit is not None:
            if isinstance(hit, ShaderError):
                raise hit
            return hit
        if n_buffers > self.max_tables:
            raise ShaderError(f"{label}: uses {n_buffers} tables, but this graphics card allows {self.max_tables}.")
        try:
            layout = self._layout(tex_kinds, n_buffers)
            module = self.raw.create_shader_module(label=label, code=code)
            pipe = self.raw.create_render_pipeline(
                label=label, layout=self.raw.create_pipeline_layout(bind_group_layouts=[layout]),
                vertex={"module": module, "entry_point": "vs_main"},
                fragment={"module": module, "entry_point": "fs_main", "targets": [{"format": out_format}]},
                primitive={"topology": "triangle-list"},
            )
        except self.wgpu.GPUValidationError as e:
            err = ShaderError(readable_error(str(e), label or "shader", user_code or code, header_lines if user_code else 0))
            self._pipelines[key] = err
            raise err from None
        self.stats["pipelines"] += 1
        self._pipelines[key] = (pipe, layout)
        return pipe, layout

    def _layout(self, tex_kinds: tuple[str, ...], n_buffers: int):
        key = (tex_kinds, n_buffers)
        hit = self._layouts.get(key)
        if hit is not None:
            return hit
        vis = self.wgpu.ShaderStage.FRAGMENT
        entries = [{"binding": 0, "visibility": vis, "buffer": {"type": "uniform"}},
                   {"binding": 1, "visibility": vis, "sampler": {"type": "filtering"}}]
        entries += [{"binding": 2 + i, "visibility": vis, "texture": {"sample_type": k}} for i, k in enumerate(tex_kinds)]
        entries += [{"binding": 2 + len(tex_kinds) + i, "visibility": vis, "buffer": {"type": "read-only-storage"}}
                    for i in range(n_buffers)]
        self._layouts[key] = layout = self.raw.create_bind_group_layout(entries=entries)
        return layout

    def close(self) -> None:
        self.lost = True
        for d in (self._pipelines, self._layouts, self._tables, self._staging):
            d.clear()
        self._chunks.clear()
        try:
            self.raw.destroy()
        except Exception:
            log.debug("The graphics device was already gone", exc_info=True)


class Recorder:
    """Collects passes into one command buffer. Used by one thread at a time."""

    def __init__(self, dev: Device, pool_bytes: int = 1024 * 1024 * 1024):
        self.dev = dev
        self.pool_bytes = pool_bytes  # idle textures kept, at most
        self.stats = {"textures": 0, "reused": 0}
        self._pools: dict[tuple, deque] = {}
        self._enc = None
        self._chunk = None
        self._bytes = bytearray()
        self._groups: OrderedDict[tuple, tuple] = OrderedDict()
        self.blank = self.upload(np.zeros((1, 1, 4), np.uint8))

    # ---- textures

    def texture(self, w: int, h: int, format: str = WORK) -> Tex:
        """A texture with undefined contents, from the pool when one fits.

        The pool belongs to the recorder and not to the device: a texture may be handed on while
        commands that use it wait to be sent, which is only in order within one recorder.
        """
        w, h = int(w), int(h)
        if w < 1 or h < 1 or max(w, h) > self.dev.max_size:
            raise TooLarge(f"A {w} x {h} picture is outside what this graphics card can hold ({self.dev.max_size} pixels).")
        key = (w, h, format)
        pool = self._pools.get(key)
        if pool is None:
            pool = self._pools[key] = deque()
        try:
            raw, view = pool.pop()
            self.stats["reused"] += 1
        except IndexError:
            self.trim()
            u = self.dev.wgpu.TextureUsage
            usage = u.TEXTURE_BINDING | u.COPY_DST | u.COPY_SRC
            if format not in ("rgba16unorm", "rgba32float"):
                usage |= u.RENDER_ATTACHMENT
            raw = self.dev.raw.create_texture(size=(w, h, 1), format=format, usage=usage)
            view = raw.create_view()
            self.stats["textures"] += 1
        return Tex(raw, view, w, h, format, pool)

    def idle_bytes(self) -> int:
        return sum(len(p) * k[0] * k[1] * BYTES[k[2]] for k, p in list(self._pools.items()))

    def trim(self, limit: int | None = None) -> None:
        """Free idle textures until no more than ``limit`` bytes of them are kept."""
        limit = self.pool_bytes if limit is None else limit
        total = self.idle_bytes()
        if total <= limit:
            return
        self._groups.clear()  # they hold on to textures too
        for key, pool in list(self._pools.items()):  # oldest sizes first
            while pool and total > limit:
                pool.popleft()
                total -= key[0] * key[1] * BYTES[key[2]]
            if not pool and limit == 0:
                self._pools.pop(key, None)

    # ---- drawing

    def _encoder(self):
        if self._enc is None:
            self._enc = self.dev.raw.create_command_encoder()
        return self._enc

    def _uniform(self, data: bytes) -> dict:
        size = max(16, (len(data) + 15) & ~15)
        at = (len(self._bytes) + 255) & ~255
        if self._chunk is not None and at + size > UNIFORM_CHUNK:
            self.flush()
            at = 0
        if self._chunk is None:
            self._chunk, at = self.dev.uniform_chunk(), 0
            self._bytes.clear()
        self._bytes.extend(bytes(at - len(self._bytes)))
        self._bytes += data
        self._bytes.extend(bytes(at + size - len(self._bytes)))
        return {"buffer": self._chunk, "offset": at, "size": size}

    def _group(self, layout, uniform: dict, views: tuple, buffers: tuple):
        """The bind group for these resources. Frames repeat the same ones, and making one is slow in Python."""
        key = (id(layout), id(uniform["buffer"]), uniform["offset"], uniform["size"], *map(id, views), *map(id, buffers))
        hit = self._groups.get(key)
        if hit is not None:
            self._groups.move_to_end(key)
            return hit[0]
        entries = [{"binding": 0, "resource": uniform}, {"binding": 1, "resource": self.dev.sampler}]
        entries += [{"binding": 2 + i, "resource": v} for i, v in enumerate(views)]
        entries += [{"binding": 2 + len(views) + i, "resource": {"buffer": b, "offset": 0, "size": b.size}} for i, b in enumerate(buffers)]
        group = self.dev.raw.create_bind_group(layout=layout, entries=entries)
        self._groups[key] = (group, layout, uniform, views, buffers)  # holding them keeps their ids their own
        if len(self._groups) > 256:
            self._groups.popitem(last=False)
        return group

    def draw(self, out: Tex, code: str, textures: tuple[Tex, ...] = (), uniforms: bytes = b"", buffers: tuple = (), label: str = "",
             user_code: str = "", header_lines: int = 0) -> Tex:
        """Run ``fs_main`` of ``code`` over every pixel of ``out``."""
        dev = self.dev
        f32 = "float" if "float32-filterable" in dev.features else "unfilterable-float"
        kinds = tuple(f32 if t.format == "rgba32float" else UNFILTERED.get(t.format, "float") for t in textures)
        pipe, layout = dev.pipeline(code, out.format, kinds, len(buffers), label, user_code, header_lines)
        group = self._group(layout, self._uniform(uniforms), tuple(t.view for t in textures), buffers)
        rp = self._encoder().begin_render_pass(color_attachments=[
            {"view": out.view, "load_op": "clear", "store_op": "store", "clear_value": (0, 0, 0, 0)}])
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, group)
        rp.draw(3)
        rp.end()
        dev.stats["passes"] += 1
        return out

    def clear(self, out: Tex, color) -> Tex:
        rp = self._encoder().begin_render_pass(color_attachments=[
            {"view": out.view, "load_op": "clear", "store_op": "store", "clear_value": tuple(float(c) for c in color)}])
        rp.end()
        return out

    def upload(self, arr: np.ndarray, format: str = "") -> Tex:
        """Copy a picture to a new texture, in the format that fits its type."""
        h, w = arr.shape[:2]
        format = format or {"uint8": "rgba8unorm", "float16": "rgba16float", "float32": "rgba32float"}.get(arr.dtype.name) or (
            "rgba16unorm" if "texture-format16bit-norm" in self.dev.features else "rgba16uint")
        # Queue writes happen before anything recorded but not sent, and the texture may be a
        # recycled one that those commands still use, so send them first.
        self.flush()
        t = self.texture(w, h, format)
        arr = np.ascontiguousarray(arr)
        self.dev.queue.write_texture({"texture": t.raw}, arr, {"bytes_per_row": w * BYTES[format], "rows_per_image": h}, (w, h, 1))
        return t

    def flush(self) -> None:
        if self._enc is None:
            return
        enc, self._enc = self._enc, None
        if self._chunk is not None:
            chunk, self._chunk = self._chunk, None
            self.dev.queue.write_buffer(chunk, 0, bytes(self._bytes))
            self._bytes.clear()
        else:
            chunk = None
        self.dev.queue.submit([enc.finish()])
        if chunk is not None:
            self.dev.give_chunk(chunk)

    def wait(self) -> None:
        """Send everything and wait until the graphics card has finished it."""
        self.flush()
        self.dev.queue.on_submitted_work_done_sync()

    def abandon(self) -> None:
        """Forget what was recorded, after an error."""
        self._groups.clear()
        self._enc = self._chunk = None
        self._bytes.clear()

    def start_read(self, t: Tex) -> Pending:
        row = t.w * BYTES[t.format]
        stride = (row + 255) & ~255
        buf = self.dev.staging(stride * t.h)
        self._encoder().copy_texture_to_buffer({"texture": t.raw}, {"buffer": buf, "bytes_per_row": stride, "rows_per_image": t.h}, (t.w, t.h, 1))
        self.flush()
        return Pending(self.dev, buf, t.w, t.h, stride, t.format)

    def read(self, t: Tex) -> np.ndarray:
        return self.start_read(t).result()


class Pending:
    """A picture on its way back from the graphics card."""

    DTYPES = {"rgba8unorm": np.uint8, "rgba16uint": np.uint16, "rgba16float": np.float16, "rgba32float": np.float32, "rgba16unorm": np.uint16}

    def __init__(self, dev: Device, buf, w: int, h: int, stride: int, format: str):
        self.dev, self.buf, self.w, self.h, self.stride, self.dtype = dev, buf, w, h, stride, self.DTYPES[format]
        self.promise = buf.map_async("READ_NOSYNC")

    def result(self) -> np.ndarray:
        if self.buf is None:
            raise RuntimeError("This picture was already read.")
        buf, self.buf = self.buf, None
        self.promise.sync_wait()
        view = np.frombuffer(buf.read_mapped(copy=False), self.dtype)
        view = view.reshape(self.h, self.stride // view.itemsize)[:, : self.w * 4].reshape(self.h, self.w, 4)
        out = view.copy()
        del view
        buf.unmap()
        self.dev.give_staging(buf)
        return out


def list_adapters() -> list[dict]:
    """What Preferences shows: one entry for each graphics adapter, best first."""
    try:
        import wgpu

        found = wgpu.gpu.enumerate_adapters_sync()
    except Exception:
        log.info("Could not list graphics adapters", exc_info=True)
        return []
    rank = {"DiscreteGPU": 0, "IntegratedGPU": 1, "VirtualGPU": 2, "Unknown": 3, "CPU": 4}
    back = {"Metal": 0, "Vulkan": 1, "D3D12": 2, "OpenGL": 5, "OpenGLES": 5}
    out = []
    for a in found:
        i = a.info
        out.append({"id": f"{i['backend_type']}:{i['vendor_id']}:{i['device_id']}", "name": i["device"] or i["description"] or "Graphics adapter",
                    "backend": i["backend_type"], "type": i["adapter_type"], "software": i["adapter_type"] == "CPU", "adapter": a})
    return sorted(out, key=lambda d: (rank.get(d["type"], 3), back.get(d["backend"], 4)))
