"""Colour primaries, white adaptation and transfer functions. Sources are listed in docs/COLOR.md.

Transfer functions work on scene (or display) linear light where 0.18 is mid grey and 1.0 is a
white diffuser. Their coded side is the full 0..1 range of the file's RGB, so 10-bit code values
in the makers' papers are divided by 1023.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from math import log

import numpy as np

Array = np.ndarray
D65 = (0.3127, 0.3290)
ACES_WHITE = (0.32168, 0.33767)


@dataclass(frozen=True)
class Primaries:
    label: str
    red: tuple[float, float]
    green: tuple[float, float]
    blue: tuple[float, float]
    white: tuple[float, float] = D65


PRIMARIES: dict[str, Primaries] = {
    "rec709": Primaries("Rec.709 / sRGB", (0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
    "p3d65": Primaries("P3-D65", (0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
    "rec2020": Primaries("Rec.2020", (0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
    "aces_ap0": Primaries("ACES AP0", (0.7347, 0.2653), (0.0, 1.0), (0.0001, -0.0770), ACES_WHITE),
    "aces_ap1": Primaries("ACES AP1", (0.713, 0.293), (0.165, 0.830), (0.128, 0.044), ACES_WHITE),
    "sgamut3": Primaries("Sony S-Gamut3", (0.730, 0.280), (0.140, 0.855), (0.100, -0.050)),
    "sgamut3cine": Primaries("Sony S-Gamut3.Cine", (0.766, 0.275), (0.225, 0.800), (0.089, -0.087)),
    "canon_cinema": Primaries("Canon Cinema Gamut", (0.740, 0.270), (0.170, 1.140), (0.080, -0.100)),
    "arri_wg3": Primaries("ARRI Wide Gamut 3", (0.6840, 0.3130), (0.2210, 0.8480), (0.0861, -0.1020)),
    "arri_wg4": Primaries("ARRI Wide Gamut 4", (0.7347, 0.2653), (0.1424, 0.8576), (0.0991, -0.0308)),
    "red_wide": Primaries("RED WideGamutRGB", (0.780308, 0.304253), (0.121595, 1.493994), (0.095612, -0.084589)),
    "vgamut": Primaries("Panasonic V-Gamut", (0.730, 0.280), (0.165, 0.840), (0.100, -0.030)),
    "dgamut": Primaries("DJI D-Gamut", (0.710, 0.310), (0.210, 0.880), (0.090, -0.080)),
}

BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


def xy_to_xyz(xy) -> Array:
    return np.array([xy[0] / xy[1], 1.0, (1 - xy[0] - xy[1]) / xy[1]])


@lru_cache(maxsize=64)
def rgb_to_xyz(name: str) -> Array:
    """Normalised primary matrix (SMPTE RP 177): linear RGB to CIE XYZ with white at Y = 1."""
    p = PRIMARIES[name]
    m = np.stack([[x, y, 1 - x - y] for x, y in (p.red, p.green, p.blue)], axis=1)
    return m * np.linalg.solve(m, xy_to_xyz(p.white))


def adaptation(white_from, white_to) -> Array:
    """Bradford chromatic adaptation in XYZ (the linear form, as in ICC profiles)."""
    a, b = BRADFORD @ xy_to_xyz(white_from), BRADFORD @ xy_to_xyz(white_to)
    return np.linalg.inv(BRADFORD) @ np.diag(b / a) @ BRADFORD


@lru_cache(maxsize=256)
def rgb_to_rgb(src: str, dst: str) -> Array:
    """Linear RGB in ``src`` primaries to linear RGB in ``dst`` primaries, white to white."""
    if src == dst:
        return np.eye(3)
    m = rgb_to_xyz(src)
    if PRIMARIES[src].white != PRIMARIES[dst].white:
        m = adaptation(PRIMARIES[src].white, PRIMARIES[dst].white) @ m
    return np.linalg.inv(rgb_to_xyz(dst)) @ m


# ---------------------------------------------------------------- transfer functions

LN10 = log(10.0)


def _log10(x: Array, floor: float = 1e-10) -> Array:
    return np.log10(np.maximum(x, floor))


def _pow10(x: Array) -> Array:
    return np.exp(np.clip(x, -30, 15) * LN10)


@dataclass(frozen=True)
class Transfer:
    """``encode`` takes linear light to the coded signal, ``decode`` takes it back."""

    label: str
    encode: Callable[[Array], Array]
    decode: Callable[[Array], Array]
    kind: str = "log"  # "linear" "display" "log" "hdr"


def _gamma(g: float) -> tuple[Callable, Callable]:
    return (lambda x: np.sign(x) * np.abs(x) ** (1 / g)), (lambda y: np.sign(y) * np.abs(y) ** g)


def _srgb_enc(x):
    a = np.abs(x)
    return np.sign(x) * np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - 0.055)


def _srgb_dec(y):
    a = np.abs(y)
    return np.sign(y) * np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


# BT.709 gives 1.099 and 0.018. These longer values (BT.2020) join the two parts exactly.
_A709, _B709 = 1.09929682680944, 0.018053968510807


def _709_enc(x):
    return np.where(x < _B709, 4.5 * x, _A709 * np.maximum(x, 1e-9) ** 0.45 - (_A709 - 1))


def _709_dec(y):
    return np.where(y < 4.5 * _B709, y / 4.5, (np.maximum(y + _A709 - 1, 1e-9) / _A709) ** (1 / 0.45))


def _slog3_enc(x):
    hi = (420.0 + _log10((x + 0.01) / 0.19) * 261.5) / 1023
    return np.where(x >= 0.01125, hi, (x * (171.2102946929 - 95.0) / 0.01125 + 95.0) / 1023)


def _slog3_dec(y):
    c = y * 1023
    return np.where(c >= 171.2102946929, _pow10((c - 420) / 261.5) * 0.19 - 0.01, (c - 95) * 0.01125 / (171.2102946929 - 95))


# S-Log2 and Canon's curves are given for light relative to a 90% white, and S-Log2 in video range.
_VS, _VO = 876 / 1023, 64 / 1023


def _slog2_enc(x):
    t = x / 0.9
    y = np.where(t >= 0, 0.432699 * _log10(155.0 * t / 219.0 + 0.037584) + 0.646596, t * 3.53881278538813 + 0.030001222851889303)
    return y * _VS + _VO


def _slog2_dec(y):
    v = (y - _VO) / _VS
    t = np.where(v >= 0.030001222851889303, (_pow10((v - 0.646596) / 0.432699) - 0.037584) * 219.0 / 155.0,
                 (v - 0.030001222851889303) / 3.53881278538813)
    return t * 0.9


def _canon(scale: float, gain: float, off: float):
    def enc(x):
        t = x / 0.9
        return off + np.sign(t) * scale * np.log10(np.abs(t) * gain + 1)

    def dec(y):
        d = y - off
        return np.sign(d) * (_pow10(np.abs(d) / scale) - 1) / gain * 0.9

    return enc, dec


def _clog3_enc(x):
    t = x / 0.9
    return np.where(t < -0.014, -0.36726845 * _log10(1 - 14.98325 * t) + 0.12783901,
                    np.where(t <= 0.014, 1.9754798 * t + 0.12512219, 0.36726845 * _log10(14.98325 * t + 1) + 0.12240537))


def _clog3_dec(y):
    t = np.where(y < 0.097465473, -(_pow10((0.12783901 - y) / 0.36726845) - 1) / 14.98325,
                 np.where(y <= 0.15277891, (y - 0.12512219) / 1.9754798, (_pow10((y - 0.12240537) / 0.36726845) - 1) / 14.98325))
    return t * 0.9


_C3 = (5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809, 0.010591)  # EI 800


def _logc3_enc(x):
    a, b, c, d, e, f, cut = _C3
    return np.where(x > cut, c * _log10(a * x + b) + d, e * x + f)


def _logc3_dec(y):
    a, b, c, d, e, f, cut = _C3
    return np.where(y > e * cut + f, (_pow10((y - d) / c) - b) / a, (y - f) / e)


_C4A = (2.0**18 - 16) / 117.45
_C4B = (1023.0 - 95) / 1023
_C4C = 95.0 / 1023
_C4S = 7 * log(2) * 2 ** (7 - 14 * _C4C / _C4B) / (_C4A * _C4B)
_C4T = (2 ** (14 * (-_C4C / _C4B) + 6) - 64) / _C4A


def _logc4_enc(x):
    return np.where(x >= _C4T, (np.log2(np.maximum(_C4A * x + 64, 1e-9)) - 6) / 14 * _C4B + _C4C, (x - _C4T) / _C4S)


def _logc4_dec(y):
    return np.where(y >= 0, (np.exp2(np.clip(14 * (y - _C4C) / _C4B + 6, -60, 50)) - 64) / _C4A, y * _C4S + _C4T)


def _log3g10_enc(x):
    t = x + 0.01
    return np.where(t < 0, t * 15.1927, 0.224282 * _log10(np.maximum(t, 0) * 155.975327 + 1))


def _log3g10_dec(y):
    return np.where(y < 0, y / 15.1927, (_pow10(y / 0.224282) - 1) / 155.975327) - 0.01


def _vlog_enc(x):
    return np.where(x < 0.01, 5.6 * x + 0.125, 0.241514 * _log10(x + 0.00873) + 0.598206)


def _vlog_dec(y):
    return np.where(y < 0.181, (y - 0.125) / 5.6, _pow10((y - 0.598206) / 0.241514) - 0.00873)


def _dlog_enc(x):
    return np.where(x <= 0.0078, 6.025 * x + 0.0929, _log10(x * 0.9892 + 0.0108) * 0.256663 + 0.584555)


def _dlog_dec(y):
    return np.where(y <= 0.14, (y - 0.0929) / 6.025, (_pow10(3.89616 * y - 2.27752) - 0.0108) / 0.9892)


def _flog2_enc(x):
    return np.where(x < 0.000889, 8.799461 * x + 0.092864, 0.245281 * _log10(5.555556 * x + 0.064829) + 0.384316)


def _flog2_dec(y):
    return np.where(y < 0.100686685370811, (y - 0.092864) / 8.799461, (_pow10((y - 0.384316) / 0.245281) - 0.064829) / 5.555556)


# PQ and HLG are tied to a reference white of 203 cd/m2 (ITU-R BT.2408): linear 1.0 lands on
# 58% PQ and on 75% HLG. HLG here is the camera curve (scene light), with no system gamma.
REFERENCE_WHITE = 203.0
_M1, _M2, _C1, _C2, _C3PQ = 2610 / 16384, 2523 / 4096 * 128, 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32


def _pq_enc(x, white: float = REFERENCE_WHITE):
    p = np.maximum(x * (white / 10000), 0) ** _M1
    return ((_C1 + _C2 * p) / (1 + _C3PQ * p)) ** _M2


def _pq_dec(y, white: float = REFERENCE_WHITE):
    p = np.clip(y, 0, 1) ** (1 / _M2)
    return (np.maximum(p - _C1, 0) / (_C2 - _C3PQ * p)) ** (1 / _M1) * (10000 / white)


_HA, _HB, _HC = 0.17883277, 0.28466892, 0.55991073


def _hlg_oetf(e):
    return np.where(e <= 1 / 12, np.sign(e) * np.sqrt(3 * np.abs(e)), _HA * np.log(np.maximum(12 * e - _HB, 1e-9)) + _HC)


def _hlg_inv(y):
    return np.where(y <= 0.5, np.sign(y) * y * y / 3, (np.exp(np.minimum((y - _HC) / _HA, 40)) + _HB) / 12)


HLG_WHITE = float(_hlg_inv(np.float64(0.75)))  # 0.26496


def _acescct_enc(x):
    return np.where(x <= 0.0078125, 10.5402377416545 * x + 0.0729055341958355, (np.log2(np.maximum(x, 1e-9)) + 9.72) / 17.52)


def _acescct_dec(y):
    return np.where(y <= 0.155251141552511, (y - 0.0729055341958355) / 10.5402377416545, np.exp2(np.minimum(y * 17.52 - 9.72, 50)))


def _acescc_enc(x):
    lo = (np.log2(2.0**-16 + np.maximum(x, 0) * 0.5) + 9.72) / 17.52
    return np.where(x < 2.0**-15, lo, (np.log2(np.maximum(x, 2.0**-15)) + 9.72) / 17.52)


def _acescc_dec(y):
    lin = np.exp2(np.minimum(y * 17.52 - 9.72, 50))
    return np.where(y <= (9.72 - 15) / 17.52, (lin - 2.0**-16) * 2, lin)


TRANSFERS: dict[str, Transfer] = {
    "linear": Transfer("Linear", lambda x: x, lambda y: y, "linear"),
    "srgb": Transfer("sRGB", _srgb_enc, _srgb_dec, "display"),
    "gamma22": Transfer("Gamma 2.2", *_gamma(2.2), "display"),
    "gamma24": Transfer("Gamma 2.4", *_gamma(2.4), "display"),
    "gamma26": Transfer("Gamma 2.6", *_gamma(2.6), "display"),
    "rec709": Transfer("Rec.709 camera", _709_enc, _709_dec, "display"),
    "slog2": Transfer("Sony S-Log2", _slog2_enc, _slog2_dec),
    "slog3": Transfer("Sony S-Log3", _slog3_enc, _slog3_dec),
    "clog": Transfer("Canon Log", *_canon(0.45310179, 10.1596, 0.12512248)),
    "clog2": Transfer("Canon Log 2", *_canon(0.24136077, 87.099375, 0.092864125)),
    "clog3": Transfer("Canon Log 3", _clog3_enc, _clog3_dec),
    "logc3": Transfer("ARRI LogC3 EI 800", _logc3_enc, _logc3_dec),
    "logc4": Transfer("ARRI LogC4", _logc4_enc, _logc4_dec),
    "log3g10": Transfer("RED Log3G10", _log3g10_enc, _log3g10_dec),
    "vlog": Transfer("Panasonic V-Log", _vlog_enc, _vlog_dec),
    "dlog": Transfer("DJI D-Log", _dlog_enc, _dlog_dec),
    "flog2": Transfer("Fujifilm F-Log2", _flog2_enc, _flog2_dec),
    "pq": Transfer("PQ (ST 2084)", _pq_enc, _pq_dec, "hdr"),
    "hlg": Transfer("HLG", lambda x: _hlg_oetf(x * HLG_WHITE), lambda y: _hlg_inv(y) / HLG_WHITE, "hdr"),
    "acescct": Transfer("ACEScct", _acescct_enc, _acescct_dec),
    "acescc": Transfer("ACEScc", _acescc_enc, _acescc_dec),
}

PRIMARIES_CHOICES = tuple((k, v.label) for k, v in PRIMARIES.items())
TRANSFER_CHOICES = tuple((k, v.label) for k, v in TRANSFERS.items())


def encode(name: str, x) -> Array:
    """Linear light to code, keeping the input's float type."""
    x = np.asarray(x)
    return np.asarray(TRANSFERS[name].encode(x)).astype(x.dtype if x.dtype.kind == "f" else float, copy=False)


def decode(name: str, y) -> Array:
    y = np.asarray(y)
    return np.asarray(TRANSFERS[name].decode(y)).astype(y.dtype if y.dtype.kind == "f" else float, copy=False)


# ---------------------------------------------------------------- fitting a large range into a small one


def gamut_limits(src: str, dst: str) -> np.ndarray:
    """How far outside ``dst`` the pure colours of ``src`` lie: for each channel, the largest
    distance from grey, where 1 is the edge of the gamut."""
    pure = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]], float) @ rgb_to_rgb(src, dst).T
    top = pure.max(1, keepdims=True)
    return np.max(np.where(top > 1e-6, (top - pure) / np.maximum(top, 1e-6), 0), 0)


GAMUT_THRESHOLD, GAMUT_POWER = 0.8, 1.2


def gamut_scales(limits: np.ndarray) -> np.ndarray:
    """The curve's scale for each channel so that its limit lands on 1. 0 means that nothing sticks out."""
    t, p = GAMUT_THRESHOLD, GAMUT_POWER
    l = np.maximum(limits, 1.0001)
    s = (l - t) / (((1 - t) / (l - t)) ** -p - 1) ** (1 / p)
    return np.where(limits > 1.001, s, 0.0)


def compress_gamut(rgb: Array, scales: np.ndarray) -> Array:
    """Pull colours outside the gamut back in, along the line to grey. The method of the ACES reference
    gamut compression. Colours less than 80% of the way to the edge do not move."""
    top = rgb.max(-1, keepdims=True)
    d = (top - rgb) / np.maximum(top, 1e-6)
    s = scales.astype(rgb.dtype)
    n = np.maximum(d - GAMUT_THRESHOLD, 0) / np.maximum(s, 1e-6)
    c = GAMUT_THRESHOLD + s * n / (1 + n**GAMUT_POWER) ** (1 / GAMUT_POWER)
    return np.where((d > GAMUT_THRESHOLD) & (s > 0) & (top > 1e-6), top - c * top, rgb)


TONE_KNEE = 0.5


def tone_curve(x: Array, white: float) -> Array:
    """Linear light up to half of white, then a bend that puts ``white`` at 1, and holds."""
    span = 1 - TONE_KNEE
    top = max((white - TONE_KNEE) / span, 1.0)
    t = np.clip((x - TONE_KNEE) / span, 0, top)
    return np.where(x > TONE_KNEE, TONE_KNEE + span * t * (1 + t / (top * top)) / (1 + t), x)


def convert(rgb: Array, src: tuple[str, str], dst: tuple[str, str]) -> Array:
    """Convert coded RGB between two (primaries, transfer) pairs with no tone mapping."""
    lin = decode(src[1], rgb) @ rgb_to_rgb(src[0], dst[0]).T.astype(np.asarray(rgb).dtype)
    return encode(dst[1], lin)
