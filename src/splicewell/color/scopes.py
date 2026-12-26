"""Video scopes: waveform, parade, vectorscope, histogram and chromaticity.

Each takes a uint8 picture (H, W, 3 or 4), Rec.709 full range, and returns a uint8 RGBA image with its
grid drawn in. Text is left to the caller: ``level_y`` and the ``*_marks`` functions say where labels go.
Counting is done with ``bincount``, a few milliseconds for a 960 x 540 picture.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import spaces

BACK = (15, 17, 20)
GRID = (58, 64, 72)
LUMA_TRACE = (0.80, 0.95, 0.88)
RGB_TRACE = ((1.0, 0.28, 0.25), (0.22, 0.95, 0.35), (0.30, 0.50, 1.0))
F = np.float32

# Rec.709 luma and colour difference as integers over 2^16, so counting never leaves whole numbers.
_KY = np.array([13933, 46871, 4732], np.int32)
_KCB = np.array([-7509, -25259, 32768], np.int32)
_KCR = np.array([32768, -29763, -3005], np.int32)


def _planes(rgb: np.ndarray, limit: int = 270_000) -> np.ndarray:
    """(n rows, n columns, 3), thinned by whole steps when there are more pixels than a scope needs."""
    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[2] < 3 or a.dtype != np.uint8:
        raise ValueError("Scopes read uint8 pictures shaped (height, width, 3 or 4).")
    step = 1
    while (a.shape[0] // step) * a.shape[1] > limit:
        step += 1
    return a[step // 2 :: step, :, :3] if step > 1 else a[..., :3]


def _luma_u8(a: np.ndarray) -> np.ndarray:
    y = np.multiply(a[..., 0], _KY[0], dtype=np.int32)
    y += np.multiply(a[..., 1], _KY[1], dtype=np.int32)
    y += np.multiply(a[..., 2], _KY[2], dtype=np.int32)
    y += 32768
    y >>= 16
    return y


# ---------------------------------------------------------------- drawing


def level_y(level: float, h: int) -> float:
    """The row, from the top, of a signal level 0..1 in a waveform, parade or histogram of height ``h``."""
    pad = _pad(h)
    return pad + (1 - level) * (h - 1 - 2 * pad)


def _pad(h: int) -> float:
    return max(3.0, h * 0.025)


def _shade(density: np.ndarray, gain: float) -> np.ndarray:
    """Counts to brightness: single pixels are visible and full columns do not burn out."""
    t = density * gain
    return np.sqrt(t / (1 + t))


@lru_cache(maxsize=16)
def _rows(h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For a tall scope: the two levels each row lies between, and how far. Rows in the margin get weight 0."""
    v = (h - 1 - _pad(h) - np.arange(h)) / (h - 1 - 2 * _pad(h)) * 255
    i = np.clip(np.floor(v), 0, 254).astype(np.int32)
    f = (v - i).astype(F)
    low = np.clip(1 - np.abs(f), 0, 1) * (f < 1)
    return i, low[:, None].astype(F), (np.clip(1 - np.abs(1 - f), 0, 1) * (f > 0))[:, None].astype(F)


def _trace(values: np.ndarray, w: int, h: int) -> np.ndarray:
    """(h, w) share of each output column's pixels at each row."""
    n, m = values.shape
    cols = min(w, m)
    col = np.arange(m, dtype=np.int32) * cols // m
    tall = h - 1 - 2 * _pad(h) >= 255
    levels = 256 if tall else h
    row = (np.arange(256) if tall else np.rint([level_y(v / 255, h) for v in range(256)])).astype(np.int32) * cols
    idx = np.take(row, values)
    idx += col
    c = np.bincount(idx.reshape(-1), minlength=levels * cols).reshape(levels, cols).astype(F)
    c /= np.bincount(col, minlength=cols) * F(n)
    if tall:
        i, lo, hi = _rows(h)
        c = c[i] * lo + c[i + 1] * hi
        c *= 255 / (h - 1 - 2 * _pad(h))
    return c[:, np.arange(w) * cols // w] if cols < w else c


def _blank(w: int, h: int) -> np.ndarray:
    out = np.empty((h, w, 3), F)
    out[:] = BACK
    return out


@lru_cache(maxsize=16)
def _level_grid(w: int, h: int, splits: int = 1) -> np.ndarray:
    out = _blank(w, h)
    for i in range(5):
        y = round(level_y(i / 4, h))
        out[y] = np.array(GRID) * (1.35 if i in (0, 4) else 0.85)
    for k in range(1, splits):
        out[:, k * w // splits] = GRID
    out.flags.writeable = False
    return out


def _finish(img: np.ndarray) -> np.ndarray:
    out = np.empty((*img.shape[:2], 4), np.uint8)
    np.minimum(img, 255, out=img)
    out[..., :3] = img
    out[..., 3] = 255
    return out


# ---------------------------------------------------------------- waveform and parade


def waveform(rgb: np.ndarray, w: int = 512, h: int = 288, mode: str = "luma", gain: float = 1.0) -> np.ndarray:
    """Level over position. ``mode`` is "luma", or "rgb" for the three channels on top of each other."""
    a = _planes(rgb)
    out = _level_grid(w, h).copy()
    if mode == "rgb":
        planes = [(a[..., k], RGB_TRACE[k]) for k in range(3)]
    else:
        planes = [(_luma_u8(a), LUMA_TRACE)]
    for values, color in planes:
        t = _shade(_trace(values, w, h), 60 * gain)
        out += t[..., None] * F([c * 235 for c in color])
    return _finish(out)


def parade(rgb: np.ndarray, w: int = 512, h: int = 288, gain: float = 1.0) -> np.ndarray:
    """The red, green and blue waveforms side by side."""
    a = _planes(rgb)
    out = _level_grid(w, h, 3).copy()
    for k in range(3):
        x0, x1 = k * w // 3 + 2, (k + 1) * w // 3 - 2
        if x1 - x0 < 2:
            continue
        t = _shade(_trace(a[..., k], x1 - x0, h), 60 * gain)
        out[:, x0:x1] += t[..., None] * F([c * 235 for c in RGB_TRACE[k]])
    return _finish(out)


# ---------------------------------------------------------------- histogram


def histogram_counts(rgb: np.ndarray) -> np.ndarray:
    """(4, 256) pixel counts: red, green, blue, luma."""
    a = _planes(rgb)
    return np.stack([np.bincount(a[..., k].reshape(-1), minlength=256) for k in range(3)]
                    + [np.bincount(_luma_u8(a).reshape(-1), minlength=256)])


def histogram(rgb: np.ndarray, w: int = 512, h: int = 288, mode: str = "rgb") -> np.ndarray:
    """How many pixels hold each level, dark on the left. ``mode``: "rgb", "parade" (one below the other) or "luma"."""
    n = histogram_counts(rgb).astype(F)
    out = _blank(w, h)
    for i in range(1, 4):
        out[:, i * (w - 1) // 4] = GRID
    rows = [([0, 1, 2], 0, h)] if mode == "rgb" else [([3], 0, h)] if mode == "luma" else [([k], k * h // 3, (k + 1) * h // 3) for k in range(3)]
    x = np.linspace(0, 255, w)
    for chans, y0, y1 in rows:
        hh = y1 - y0
        for k in chans:
            v = n[k]
            smooth = np.convolve(np.pad(v, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
            inner = smooth[1:-1]
            # Scale to the busiest inner levels: clipped black or white alone must not flatten the rest.
            top = max(float(np.sort(inner)[-4]), float(v.sum()) / 2560, 1.0)
            bar = np.minimum(np.interp(x, np.arange(256), smooth) / top * 0.9, 1) * (hh - 4)
            over = bar.astype(F)[None] - (hh - 2 - np.arange(hh, dtype=F))[:, None]
            fill, line = np.clip(over, 0, 1), np.clip(1.6 - np.abs(over), 0, 1)
            color = F(RGB_TRACE[k] if k < 3 else LUMA_TRACE)
            out[y0:y1] += (fill * 95 + line * 110)[..., None] * color
        if y0:
            out[y0] = GRID
    return _finish(out)


# ---------------------------------------------------------------- vectorscope

SKIN_ANGLE = 123.0  # degrees from +Cb towards +Cr: where skin of every tone falls, near enough
BARS = (("R", (1, 0, 0)), ("Mg", (1, 0, 1)), ("B", (0, 0, 1)), ("Cy", (0, 1, 1)), ("G", (0, 1, 0)), ("Yl", (1, 1, 0)))


def _cbcr(c) -> tuple[float, float]:
    y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    return (c[2] - y) / 1.8556, (c[0] - y) / 1.5748


def _radius(size: int) -> float:
    return size * 0.46


def vector_xy(cb: float, cr: float, size: int, zoom: float = 1.0) -> tuple[float, float]:
    """Where a colour difference (each -0.5..0.5) falls in the vectorscope, in pixels."""
    k = _radius(size) / 0.5 * zoom
    return size / 2 + cb * k, size / 2 - cr * k


def vector_marks(size: int, zoom: float = 1.0, level: float = 0.75) -> list[tuple[str, float, float]]:
    """(name, x, y) of the six target boxes, for bars at ``level``."""
    return [(n, *vector_xy(*(q * level for q in _cbcr(c)), size, zoom)) for n, c in BARS]


def _segment(img: np.ndarray, x0, y0, x1, y1, color, width: float = 1.0) -> None:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[:h, :w] + 0.5
    ex, ey = x1 - x0, y1 - y0
    t = np.clip(((xx - x0) * ex + (yy - y0) * ey) / max(ex * ex + ey * ey, 1e-9), 0, 1)
    d = np.hypot(xx - x0 - t * ex, yy - y0 - t * ey)
    a = np.clip(width / 2 + 0.5 - d, 0, 1)[..., None]
    img += (np.array(color, F) - img) * a


@lru_cache(maxsize=16)
def _vector_grid(size: int, zoom: float, skin: bool) -> np.ndarray:
    out = _blank(size, size)
    c, r = size / 2, _radius(size)
    yy, xx = np.mgrid[:size, :size] + 0.5
    d = np.hypot(xx - c, yy - c)
    for rr, k in ((r, 1.35), (r / 2, 0.7)):
        out += (np.array(GRID) * k - out) * np.clip(1 - np.abs(d - rr), 0, 1)[..., None]
    _segment(out, c - r, c, c + r, c, np.array(GRID) * 0.8)
    _segment(out, c, c - r, c, c + r, np.array(GRID) * 0.8)
    if skin:
        a = np.deg2rad(SKIN_ANGLE)
        _segment(out, c, c, c + r * np.cos(a), c - r * np.sin(a), (196, 142, 112), 1.4)
    b = max(3.0, size * 0.018)
    for level in (0.75, 1.0):
        for (_, x, y), (_, rgb) in zip(vector_marks(size, zoom, level), BARS, strict=True):
            if not (b < x < size - b and b < y < size - b):
                continue
            col = [70 + 130 * q for q in rgb]
            k = b if level < 1 else b * 0.5
            for p in ((x - k, y - k, x + k, y - k), (x + k, y - k, x + k, y + k), (x + k, y + k, x - k, y + k), (x - k, y + k, x - k, y - k)):
                _segment(out, *p, col, 1.2)
    out.flags.writeable = False
    return out


@lru_cache(maxsize=8)
def _vector_colors(size: int, zoom: float) -> np.ndarray:
    """Each place in its own colour, light enough to read on the dark background."""
    k = _radius(size) / 0.5 * zoom
    yy, xx = np.mgrid[:size, :size] + 0.5
    cb, cr = (xx - size / 2) / k, (size / 2 - yy) / k
    m = np.maximum(np.hypot(cb, cr) / 0.32, 1)
    cb, cr = cb / m, cr / m
    rgb = np.stack([0.62 + 1.5748 * cr, 0.62 - 0.1873 * cb - 0.4681 * cr, 0.62 + 1.8556 * cb], -1)
    out = np.clip(rgb, 0.12, 1).astype(F) * 240
    out.flags.writeable = False
    return out


def vectorscope(rgb: np.ndarray, size: int = 320, zoom: float = 1.0, skin_line: bool = True, gain: float = 1.0) -> np.ndarray:
    """Colour difference from above: hue is the angle and saturation the distance from the middle."""
    a = _planes(rgb)
    size = int(size)
    r, g, b = (a[..., k].reshape(-1) for k in range(3))
    s = _radius(size) / 0.5 * zoom / 255 / 65536
    tx, ty = _vector_tables(size, float(zoom), s)
    x = tx[0][r] + tx[1][g] + tx[2][b]
    y = ty[0][r] + ty[1][g] + ty[2][b]
    x >>= 16
    y >>= 16
    if zoom > 1:
        ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
        x, y = x[ok], y[ok]
    c = np.bincount(y * size + x, minlength=size * size).reshape(size, size).astype(F)
    # Spread a little, so single colours show as a dot and not as one pixel.
    p = np.pad(c, 1)
    c = c + 0.35 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
    t = _shade(c, gain * 6000 / max(len(r), 1) * (size / 320) ** 2)
    out = _vector_grid(size, float(zoom), skin_line) + t[..., None] * _vector_colors(size, float(zoom))
    return _finish(out)


@lru_cache(maxsize=8)
def _vector_tables(size: int, zoom: float, s: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    v = np.arange(256, dtype=np.float64) * s * 65536
    mid = size / 2 / 3 * 65536
    # np.rint keeps grey exactly in the middle: the three weights of each row add up to zero.
    return ([np.rint(mid + v * k).astype(np.int32) for k in _KCB], [np.rint(mid - v * k).astype(np.int32) for k in _KCR])


# ---------------------------------------------------------------- chromaticity

# CIE 1931 2 degree observer: x and y of single wavelengths, 380 to 700 nm.
LOCUS = np.array([
    (0.1741, 0.0050), (0.1733, 0.0048), (0.1726, 0.0048), (0.1714, 0.0051), (0.1689, 0.0069), (0.1644, 0.0109), (0.1566, 0.0177),
    (0.1440, 0.0297), (0.1355, 0.0399), (0.1241, 0.0578), (0.1096, 0.0868), (0.0913, 0.1327), (0.0687, 0.2007), (0.0454, 0.2950),
    (0.0235, 0.4127), (0.0082, 0.5384), (0.0039, 0.6548), (0.0139, 0.7502), (0.0389, 0.8120), (0.0743, 0.8338), (0.1142, 0.8262),
    (0.1547, 0.8059), (0.1929, 0.7816), (0.2296, 0.7543), (0.2658, 0.7243), (0.3016, 0.6923), (0.3373, 0.6589), (0.3731, 0.6245),
    (0.4087, 0.5896), (0.4441, 0.5547), (0.4788, 0.5202), (0.5125, 0.4866), (0.5448, 0.4544), (0.5752, 0.4242), (0.6029, 0.3965),
    (0.6270, 0.3725), (0.6482, 0.3514), (0.6658, 0.3340), (0.6915, 0.3083), (0.7079, 0.2920), (0.7190, 0.2809), (0.7260, 0.2740),
    (0.7300, 0.2700), (0.7334, 0.2666), (0.7347, 0.2653)])


def chroma_xy(x: float, y: float, size: int) -> tuple[float, float]:
    """Where a chromaticity falls in the diagram, in pixels."""
    k = size * 0.92 / 0.9
    return size * 0.08 + x * k, size * 0.95 - y * k


@lru_cache(maxsize=16)
def _chroma_grid(size: int, gamuts: tuple[str, ...]) -> np.ndarray:
    out = _blank(size, size)
    for i in range(1, 9):
        x, y = chroma_xy(i / 10, i / 10, size)
        if x < size:
            out[:, int(x)] = np.array(GRID) * 0.6
        if y > 0:
            out[int(y)] = np.array(GRID) * 0.6
    pts = [chroma_xy(x, y, size) for x, y in LOCUS]
    for a, b in zip(pts, pts[1:] + pts[:1], strict=True):
        _segment(out, *a, *b, np.array(GRID) * 1.9, 1.2)
    shades = ((225, 228, 232), (120, 190, 235), (235, 180, 110))
    for name, col in zip(gamuts, shades, strict=False):
        p = spaces.PRIMARIES[name]
        t = [chroma_xy(*q, size) for q in (p.red, p.green, p.blue)]
        for a, b in zip(t, t[1:] + t[:1], strict=True):
            _segment(out, *a, *b, col, 1.2)
        x, y = chroma_xy(*p.white, size)
        _segment(out, x - 4, y, x + 4, y, col)
        _segment(out, x, y - 4, x, y + 4, col)
    out.flags.writeable = False
    return out


@lru_cache(maxsize=8)
def _chroma_colors(size: int) -> np.ndarray:
    k = size * 0.92 / 0.9
    yy, xx = np.mgrid[:size, :size] + 0.5
    x, y = (xx - size * 0.08) / k, np.maximum((size * 0.95 - yy) / k, 1e-3)
    rgb = np.stack([x / y, np.ones_like(x), (1 - x - y) / y], -1) @ np.linalg.inv(spaces.rgb_to_xyz("rec709")).T
    rgb = np.maximum(rgb, 0) / np.maximum(rgb.max(-1, keepdims=True), 1e-6)
    out = (np.clip(rgb ** (1 / 2.2), 0.2, 1) * 235).astype(F)
    out.flags.writeable = False
    return out


def _chroma_index(size: int, primaries: str, gamma: float):
    lin = (np.arange(256) / 255) ** gamma
    m = spaces.rgb_to_xyz(primaries)
    return [np.outer(lin, m[:, k]).astype(F) for k in range(3)]


_chroma_index = lru_cache(maxsize=8)(_chroma_index)


def chromaticity(rgb: np.ndarray, size: int = 320, primaries: str = "rec709", gamuts: tuple[str, ...] = ("rec709",), gain: float = 1.0) -> np.ndarray:
    """The CIE 1931 (x, y) diagram with the outline of each gamut in ``gamuts``.

    ``primaries`` says what the picture's red, green and blue are. Near-black pixels are left out,
    because their colour is mostly rounding.
    """
    a = _planes(rgb, 135_000).reshape(-1, 3)
    size = int(size)
    a = a[(a[:, 0] > 12) | (a[:, 1] > 12) | (a[:, 2] > 12)]
    t = _chroma_index(size, primaries, 2.4)
    xyz = t[0][a[:, 0]] + t[1][a[:, 1]] + t[2][a[:, 2]]
    s = xyz.sum(1)
    k = size * 0.92 / 0.9
    px = (size * 0.08 + xyz[:, 0] / s * k).astype(np.int32)
    py = (size * 0.95 - xyz[:, 1] / s * k).astype(np.int32)
    ok = (px >= 0) & (px < size) & (py >= 0) & (py < size)
    c = np.bincount(py[ok] * size + px[ok], minlength=size * size).reshape(size, size).astype(F)
    p = np.pad(c, 1)
    c = c + 0.35 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
    out = _chroma_grid(size, tuple(gamuts)) + _shade(c, gain * 6000 / max(len(a), 1) * (size / 320) ** 2)[..., None] * _chroma_colors(size)
    return _finish(out)
