"""Rendered float pictures to the pixel formats encoders take.

Done here in numpy and not by swscale because swscale's 16 bit path is up to three codes off
at 10 bits, and because it leaves chroma siting to chance. Matrix, range and rounding are exact.
Works on strips of rows, which stay in the processor's cache, and lets go of the interpreter lock
in every step, so several frames convert at once in threads.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import av
import numpy as np

MATRICES = {"bt709": (0.2126, 0.0722), "bt601": (0.299, 0.114), "bt2020": (0.2627, 0.0593)}
AV_MATRIX = {"bt709": 1, "bt601": 5, "bt2020": 9}  # AVCOL_SPC numbers
DOT = 20000  # pixels in one matrix product: past this OpenBLAS wakes its own threads and they fight ours
STRIP = 96  # rows; even, so 4:2:0 pairs never straddle a strip


@dataclass(frozen=True, slots=True)
class Layout:
    family: str  # "yuv" planar, "semi" (luma plus interleaved chroma), "gbr" planar, "rgb" packed
    bits: int = 8
    sx: int = 1  # chroma subsampling factors
    sy: int = 1
    alpha: bool = False
    shift: int = 0  # P010 keeps its 10 bits at the top of the word
    order: str = "rgb"
    big: bool = False


LAYOUTS: dict[str, Layout] = {
    "nv12": Layout("semi", 8, 2, 2), "p010le": Layout("semi", 10, 2, 2, shift=6),
    "nv16": Layout("semi", 8, 2, 1), "p210le": Layout("semi", 10, 2, 1, shift=6),
    "rgb24": Layout("rgb"), "bgr24": Layout("rgb", order="bgr"), "rgba": Layout("rgb", alpha=True),
    "bgra": Layout("rgb", alpha=True, order="bgr"), "bgr0": Layout("rgb", alpha=True, order="bgr"),
    "rgb48le": Layout("rgb", 16), "rgba64le": Layout("rgb", 16, alpha=True),
    "rgb48be": Layout("rgb", 16, big=True), "rgba64be": Layout("rgb", 16, alpha=True, big=True),
    "gbrp": Layout("gbr"), "gbrp10le": Layout("gbr", 10), "gbrp16le": Layout("gbr", 16), "gbrap16le": Layout("gbr", 16, alpha=True),
}
for _name, _sx, _sy in (("420", 2, 2), ("422", 2, 1), ("444", 1, 1)):
    for _bits, _suffix in ((8, ""), (10, "10le"), (12, "12le")):
        LAYOUTS[f"yuv{_name}p{_suffix}"] = Layout("yuv", _bits, _sx, _sy)
        LAYOUTS[f"yuva{_name}p{_suffix}"] = Layout("yuv", _bits, _sx, _sy, alpha=True)


def has_alpha(pix_fmt: str) -> bool:
    return pix_fmt != "bgr0" and LAYOUTS[pix_fmt].alpha


@lru_cache(maxsize=16)
def _coefficients(matrix: str, bits: int, full: bool) -> tuple[np.ndarray, np.ndarray]:
    """``m @ rgba + o`` gives luma and both chroma signals in code values."""
    kr, kb = MATRICES[matrix]
    y = np.array([kr, 1 - kr - kb, kb])
    u = (np.array([0, 0, 1.0]) - y) / (2 * (1 - kb))
    v = (np.array([1.0, 0, 0]) - y) / (2 * (1 - kr))
    k = 2.0 ** (bits - 8)
    top = 2.0**bits - 1
    sy, sc, oy = (top, top, 0.0) if full else (219 * k, 224 * k, 16 * k)
    m = np.zeros((3, 4), np.float32)
    m[:, :3] = y * sy, u * sc, v * sc
    return m, np.array([oy, 128 * k, 128 * k], np.float32)


@lru_cache(maxsize=1)
def _noise() -> np.ndarray:
    """One tile of triangular noise, within one code value, to hide banding."""
    r = np.random.default_rng(1701)
    return ((r.random((STRIP * 4, 256)) + r.random((STRIP * 4, 256)) - 1) * 0.9).astype(np.float32)


def _plane(frame: av.VideoFrame, i: int, dtype) -> np.ndarray:
    p = frame.planes[i]
    return np.frombuffer(p, dtype).reshape(p.height, p.line_size // np.dtype(dtype).itemsize)


def _put(dst: np.ndarray, x: np.ndarray, top: float, shift: int = 0) -> None:
    np.add(x, 0.5, out=x)
    np.clip(x, 0, top, out=x)
    if shift:
        dst[...] = x.astype(np.uint16) << shift
    else:
        dst[...] = x  # the cast cuts the fraction off


def _shrink(c: np.ndarray, sx: int, sy: int, centred: bool) -> np.ndarray:
    """Chroma down to its own size. Video sites it on the left pixel of a pair, JPEG between the two."""
    if sy == 2:
        c = (c[0::2] + c[1::2]) * 0.5
    if sx == 2 and centred:
        c = (c[:, 0::2] + c[:, 1::2]) * 0.5
    elif sx == 2:
        odd = c[:, 1::2]
        out = c[:, 0::2] * 0.5
        out += odd * 0.25
        out[:, 1:] += odd[:, :-1] * 0.25
        out[:, 0] += c[:, 0] * 0.25
        c = out
    return c


def to_frame(img: np.ndarray, pix_fmt: str, matrix: str = "bt709", full_range: bool = False, dither: bool = False,
             centred: bool = False) -> av.VideoFrame:
    """``img`` is RGBA, straight alpha, float, uint8 or uint16. Formats with no alpha get it over black. Sizes must fit the subsampling."""
    lay = LAYOUTS[pix_fmt]
    h, w = img.shape[:2]
    if w % lay.sx or h % lay.sy:
        raise ValueError(f"{pix_fmt} needs an even size, not {w} x {h}")
    keep, whole = has_alpha(pix_fmt), {np.dtype(np.uint8): 255, np.dtype(np.uint16): 65535}.get(img.dtype)
    frame = av.VideoFrame(w, h, pix_fmt)
    top = 2.0**lay.bits - 1
    dtype = np.dtype(np.uint8 if lay.bits == 8 else ">u2" if lay.big else "<u2")
    planes = [_plane(frame, i, dtype) for i in range(len(frame.planes))]
    yuv = lay.family in ("yuv", "semi")
    m, o = _coefficients(matrix, lay.bits, full_range) if yuv else (None, None)
    noise = _noise() if dither and lay.bits <= 10 else None
    buf = np.empty((STRIP, w, 4), np.float32)
    sig = np.empty((3, STRIP * w), np.float32)
    swap = lay.order == "bgr"
    for r in range(0, h, STRIP):
        src = img[r : r + STRIP]
        n = src.shape[0]
        if whole:
            rgba = np.multiply(src, np.float32(1 / whole), out=buf[:n], dtype=np.float32, casting="unsafe")
        else:
            rgba = np.fmax(src, 0, out=buf[:n])  # turns what is not a number into black
            np.minimum(rgba, 1, out=rgba)
        a = rgba[..., 3]
        if not keep and a.min() < 1:
            rgba *= a[..., None]
        if yuv:
            flat = rgba.reshape(-1, 4)
            for i in range(0, len(flat), DOT):  # one contiguous row for each signal
                part = flat[i : i + DOT]
                sig[:, i : i + len(part)] = np.dot(m, part.T)
            y, cb, cr = (sig[k, : n * w].reshape(n, w) + o[k] for k in range(3))
            if noise is not None:
                t = noise[r % len(noise) : r % len(noise) + n]
                y = y + np.tile(t, (1, w // 256 + 1))[:, :w]
            _put(planes[0][r : r + n, :w], y, top, lay.shift)
            rows = slice(r // lay.sy, (r + n) // lay.sy)
            cw = w // lay.sx
            u, v = _shrink(cb, lay.sx, lay.sy, centred), _shrink(cr, lay.sx, lay.sy, centred)
            if lay.family == "semi":
                _put(planes[1][rows, 0 : 2 * cw : 2], u, top, lay.shift)
                _put(planes[1][rows, 1 : 2 * cw : 2], v, top, lay.shift)
            else:
                _put(planes[1][rows, :cw], u, top)
                _put(planes[2][rows, :cw], v, top)
            if keep:
                _put(planes[3][r : r + n, :w], a * top, top)
            continue
        rgb = rgba[..., :3] * top
        if noise is not None:
            rgb += np.tile(noise[r % len(noise) : r % len(noise) + n], (1, w // 256 + 1))[:, :w, None]
        if lay.family == "gbr":
            for p, k in zip(planes, (1, 2, 0), strict=False):
                _put(p[r : r + n, :w], rgb[..., k], top)
            if keep:
                _put(planes[3][r : r + n, :w], a * top, top)
        else:
            step = 4 if lay.alpha else 3
            out = planes[0][r : r + n, : w * step].reshape(n, w, step)
            _put(out[..., :3], rgb[..., ::-1] if swap else rgb, top)
            if lay.alpha:
                _put(out[..., 3], a * top, top)
    if yuv:
        frame.colorspace = AV_MATRIX[matrix]
    frame.color_range = 2 if full_range or not yuv else 1
    return frame
