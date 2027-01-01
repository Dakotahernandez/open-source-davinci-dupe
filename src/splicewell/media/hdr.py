"""HDR and wide-gamut sources (phones, mostly) brought to the app's Rec.709 working picture.

A 33-point cube is worked out once for each kind of source and run by FFmpeg's ``lut3d``.
Light up to diffuse white keeps its place and brighter light rolls off, so skies hold detail.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import av
import numpy as np
from av.filter import Graph

from .cache import cache_file, write_atomic

SIZE = 33
WHITE = 203.0  # nits of diffuse white in HLG and PQ pictures (BT.2408)
VERSION = 1
# Linear light to linear Rec.709, from the primaries' own xy coordinates.
XY = {9: ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)), 11: ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
      12: ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)), 1: ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060))}


def needs_hdr(primaries: int, trc: int) -> bool:
    """Only when the tags say so: a camera log file with no tags is left for the grade."""
    return trc in (16, 18) or (primaries in (9, 12) and trc in (1, 6, 13, 14, 15))


def rgb_to_xyz(xy) -> np.ndarray:
    m = np.array([[x / y, 1, (1 - x - y) / y] for x, y in xy]).T
    white = np.array([0.3127 / 0.3290, 1, (1 - 0.3127 - 0.3290) / 0.3290])
    return m * np.linalg.solve(m, white)


def to_709(primaries: int) -> np.ndarray:
    return np.linalg.inv(rgb_to_xyz(XY[1])) @ rgb_to_xyz(XY.get(primaries, XY[9]))


def pq_to_nits(x: np.ndarray) -> np.ndarray:
    m1, m2, c1, c2, c3 = 2610 / 16384, 2523 / 32, 3424 / 4096, 2413 / 128, 2392 / 128
    p = np.clip(x, 0, 1) ** (1 / m2)
    return 10000 * (np.maximum(p - c1, 0) / (c2 - c3 * p)) ** (1 / m1)


def hlg_to_nits(rgb: np.ndarray, peak: float = 1000.0) -> np.ndarray:
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    x = np.clip(rgb, 0, 1)
    scene = np.where(x <= 0.5, x * x / 3, (np.exp((x - c) / a) + b) / 12)
    y = scene @ np.array([0.2627, 0.6780, 0.0593])
    return peak * scene * np.maximum(y, 1e-9)[..., None] ** 0.2


def tone_map(rgb: np.ndarray, peak: float) -> np.ndarray:
    """1.0 in is diffuse white. Straight up to a knee, then a smooth curve that reaches 1 at ``peak``."""
    top = rgb.max(-1)
    knee = 0.6
    x = np.maximum(top - knee, 0) / (1 - knee)
    end = (peak - knee) / (1 - knee)
    curve = knee + (1 - knee) * np.minimum(x * (1 + x / end**2) / (1 + x), 1.0)
    k = np.where(top > knee, curve / np.maximum(top, 1e-9), 1.0)
    return rgb * k[..., None]


def compress_gamut(rgb: np.ndarray) -> np.ndarray:
    """Colours outside Rec.709 move towards grey of the same light instead of clipping a channel."""
    y = (rgb @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    low = np.minimum(rgb.min(-1, keepdims=True), 0)
    k = np.where(low < 0, y / np.maximum(y - low, 1e-9), 1.0)
    return y + (rgb - y) * np.clip(k, 0, 1)


def to_rec709(rgb: np.ndarray, primaries: int, trc: int) -> np.ndarray:
    """Coded source RGB in 0..1 to coded Rec.709 in 0..1. The reference the cube is sampled from."""
    if trc == 16:
        light, peak = pq_to_nits(rgb) / WHITE, 1000 / WHITE
    elif trc == 18:
        light, peak = hlg_to_nits(rgb) / WHITE, 1000 / WHITE
    else:
        light, peak = np.clip(rgb, 0, 1) ** 2.4, 0.0
    out = light @ to_709(primaries).T
    if peak:
        out = tone_map(out, peak)
    return np.clip(compress_gamut(out), 0, 1) ** (1 / 2.4)


@lru_cache(maxsize=8)
def cube_file(primaries: int, trc: int) -> str:
    f = cache_file("luts", f"hdr|{VERSION}|{SIZE}|{primaries}|{trc}", ".cube")
    if not f.exists():
        g = np.linspace(0, 1, SIZE)
        b, gr, r = np.meshgrid(g, g, g, indexing="ij")
        table = to_rec709(np.stack([r, gr, b], -1).reshape(-1, 3), primaries, trc)
        lines = "\n".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in table)
        write_atomic(f, f"LUT_3D_SIZE {SIZE}\n{lines}\n".encode())
    return str(f)


class HdrLut:
    def __init__(self, primaries: int, trc: int):
        self._file = cube_file(primaries, trc)
        self._key = None
        self._n = 0

    def __call__(self, frame: av.VideoFrame) -> av.VideoFrame:
        key = (frame.width, frame.height, frame.format.name)
        if key != self._key:
            g = Graph()
            g.threads = 4
            src = g.add_buffer(width=key[0], height=key[1], format=key[2], time_base=Fraction(1, 1000))
            lut = g.add("lut3d", file=self._file, interp="tetrahedral")
            sink = g.add("buffersink")
            src.link_to(lut)
            lut.link_to(sink)
            g.configure()
            self._graph, self._key = g, key
        self._n += 1
        frame.pts = self._n
        frame.time_base = Fraction(1, 1000)
        self._graph.push(frame)
        return self._graph.pull()
