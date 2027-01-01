"""Decoded frame -> upright, square-pixel, straight RGBA in display-referred Rec.709.

Measured on 4 cores: 1080p 8-bit 4.4 ms, 4K shown at 1080p 7 ms, 4K at full size 17 ms.
FULL_CHR_H_INT with ACCURATE_RND is what makes 8-bit output land on the right code (the quick
path is 3 codes off and copies chroma instead of interpolating it). The 16-bit path must
not get those flags: libswscale then writes wrong colours for 4:2:0.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import av
import numpy as np
from av.video.reformatter import Interpolation, VideoReformatter

from .hdr import HdrLut, needs_hdr
from .tags import FILE, Reading

THREADS = max(1, min(4, os.cpu_count() or 1))
_FLAGS8 = Interpolation.AREA | Interpolation.FULL_CHR_H_INT | Interpolation.ACCURATE_RND
_FLAGS16 = Interpolation.AREA

BT709, BT470BG, SMPTE170M, SMPTE240M, FCC, BT2020 = 1, 5, 6, 7, 4, 9
MATRIX_NAMES = {0: "rgb", 1: "bt709", 4: "fcc", 5: "bt601", 6: "bt601", 7: "smpte240m", 9: "bt2020", 10: "bt2020"}
PRIMARIES_NAMES = {1: "bt709", 4: "bt470m", 5: "bt601-625", 6: "bt601-525", 7: "smpte240m", 8: "film", 9: "bt2020",
                   10: "xyz", 11: "dci-p3", 12: "display-p3"}
TRANSFER_NAMES = {1: "bt709", 4: "gamma22", 5: "gamma28", 6: "bt601", 7: "smpte240m", 8: "linear", 11: "iec61966-2-4",
                  13: "srgb", 14: "bt2020-10", 15: "bt2020-12", 16: "pq", 18: "hlg"}


@dataclass(frozen=True, slots=True)
class Orientation:
    """How to turn the stored picture upright: mirror left to right first, then quarter turns clockwise."""

    turns: int = 0
    mirror: bool = False
    pixel_aspect: Fraction = Fraction(1)

    def size(self, w: int, h: int) -> tuple[int, int]:
        """The upright, square-pixel size of a ``w`` x ``h`` stored picture. Never loses stored pixels."""
        a = self.pixel_aspect
        if a > 1:
            w = round(w * a)
        elif 0 < a < 1:
            h = round(h / a)
        return (h, w) if self.turns % 2 else (w, h)


def matrix_turns(m: bytes | None) -> tuple[int, bool]:
    """Quarter turns and mirror from an FFmpeg display matrix. Odd angles are taken to the nearest quarter."""
    if not m or len(m) < 36:
        return 0, False
    a, b, _u, c, d = (float(x) for x in np.frombuffer(m, np.int32, 5))
    mirror = a * d - b * c < 0
    if mirror:
        a, b = -a, -b
    if not a and not b:
        return 0, False
    return round(np.degrees(np.arctan2(b, a)) / 90) % 4, mirror


def frame_turns(frame: av.VideoFrame) -> tuple[int, bool]:
    try:
        d = frame.side_data.get("DISPLAYMATRIX")
    except (KeyError, ValueError):
        d = None
    return matrix_turns(bytes(d) if d is not None else None)


def is_rgb(name: str) -> bool:
    return name.startswith(("rgb", "bgr", "gbr", "argb", "abgr", "0rgb", "0bgr", "pal8", "gray", "mono", "ya", "x2rgb", "x2bgr"))


def guess_matrix(tag: int, w: int, h: int, codec: str = "") -> int:
    """The YUV matrix. Untagged files follow the usual rule: stills and small pictures BT.601, the rest BT.709."""
    if tag in (BT709, FCC, BT470BG, SMPTE170M, SMPTE240M, BT2020):
        return tag
    if tag == 10:
        return BT2020
    if codec in ("mjpeg", "webp", "libwebp"):
        return BT470BG
    return BT709 if h >= 720 or w >= 1280 else BT470BG


@lru_cache(maxsize=1)
def linear_to_srgb() -> np.ndarray:
    x = np.arange(65536) / 65535
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)
    return np.round(y * 65535).astype(np.uint16)


class Converter:
    """Keeps the scaler's tables between frames. One for each reader, used by one thread at a time."""

    def __init__(self, orientation: Orientation, codec: str = "", reading: Reading = FILE):
        self.orientation = orientation
        self.reading = reading
        self.codec = codec
        self._re = VideoReformatter()
        self._hdr: HdrLut | None = None

    def __call__(self, frame: av.VideoFrame, max_size: tuple[int, int] | None = None) -> np.ndarray:
        """uint8 RGBA, or uint16 for a source deeper than 8 bits. Scaled down, never up, to just cover ``max_size``."""
        o = self.orientation
        w, h = o.size(frame.width, frame.height)
        if max_size:
            k = min(1.0, max(max_size[0] / w, max_size[1] / h))
            w, h = max(1, round(w * k)), max(1, round(h * k))
        if o.turns % 2:
            w, h = h, w
        fmt = frame.format
        deep = max((c.bits for c in fmt.components), default=8) > 8
        rgb = is_rgb(fmt.name)
        r = self.reading
        full = r.range == 2 if r.range else frame.color_range == 2 or fmt.name.startswith("yuvj")
        primaries, trc = r.space or (frame.color_primaries, frame.color_trc)
        hdr = needs_hdr(primaries, trc)
        kw = {} if rgb else {"src_colorspace": r.matrix or guess_matrix(frame.colorspace, frame.width, frame.height, self.codec),
                             "src_color_range": 2 if full else 1}
        out = self._re.reformat(frame, w, h, "rgba64le" if deep else "rgba",
                                interpolation=_FLAGS16 if deep else _FLAGS8, dst_color_range=2, threads=THREADS, **kw)
        if hdr:
            if self._hdr is None:
                self._hdr = HdrLut(primaries, trc)
            out = self._hdr(out)
        a = _view(out, np.uint16 if deep else np.uint8)
        if trc == 8 and deep:  # OpenEXR and other linear light
            a = linear_to_srgb()[a[..., :3]], a[..., 3:]
            a = np.concatenate(a, -1)
        if deep and not rgb and not hdr:
            # libswscale's 16-bit white is 255 * 256. Stretch it to 65535.
            bits = max(c.bits for c in fmt.components) if full else 8
            top = np.uint16(65536 - (1 << (16 - bits)))
            a = np.minimum(a, top)
            a += a >> np.uint16(bits)
        if o.mirror:
            a = a[:, ::-1]
        if o.turns:
            a = np.rot90(a, -o.turns)
        return np.ascontiguousarray(a)


def _view(frame: av.VideoFrame, dtype) -> np.ndarray:
    """The frame's own memory as an array, with no copy. The array keeps the frame alive."""
    p = frame.planes[0]
    size = np.dtype(dtype).itemsize
    a = np.frombuffer(p, dtype).reshape(frame.height, p.line_size // size)
    return a[:, : frame.width * 4].reshape(frame.height, frame.width, 4) if p.line_size == frame.width * 4 * size else \
        np.ascontiguousarray(a[:, : frame.width * 4]).reshape(frame.height, frame.width, 4)
