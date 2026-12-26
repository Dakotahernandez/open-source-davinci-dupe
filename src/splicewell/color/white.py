"""White balance: a shift of the white point along the line of hot light sources, in linear light.

``temperature`` is in mireds (a million over the colour temperature), the unit that camera
filters use, because equal steps in it look equal. 0 leaves the picture alone, positive is
warmer. +50 gives white the colour that light 50 mireds warmer than D65 has. -50 is its exact
opposite: it makes neutral what was lit that way, so -158 fits a 3200 K scene shot as daylight.
``tint`` moves white at a right angle to that line, positive towards magenta, one unit being
0.0003 in the CIE 1960 (u, v) diagram. The picture is adapted with the Bradford transform.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import spaces

D65_MIRED = 1e6 / 6504.0
TINT_UNIT = 3e-4
DISPLAY_GAMMA = 2.4
MAX_TEMPERATURE = 200.0


def planck_uv(t: float) -> np.ndarray:
    """CIE 1960 (u, v) of a black body, 1000 K to 15000 K (Krystek 1985)."""
    return np.array([
        (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t) / (1 + 8.42420235e-4 * t + 7.08145163e-7 * t * t),
        (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t) / (1 - 2.89741816e-5 * t + 1.61456053e-7 * t * t)])


def xy_to_uv(xy) -> np.ndarray:
    d = -2 * xy[0] + 12 * xy[1] + 3
    return np.array([4 * xy[0] / d, 6 * xy[1] / d])


def uv_to_xy(uv) -> tuple[float, float]:
    d = 2 * uv[0] - 8 * uv[1] + 4
    return float(3 * uv[0] / d), float(2 * uv[1] / d)


_D65_UV = xy_to_uv(spaces.D65)
_STEP = planck_uv(1e6 / (D65_MIRED + 1)) - planck_uv(1e6 / (D65_MIRED - 1))
_ALONG = _STEP / np.linalg.norm(_STEP)


def warm_white(mireds: float) -> tuple[float, float]:
    """xy of a white ``mireds`` warmer than D65, on the black body line moved over to pass through D65."""
    return uv_to_xy(_D65_UV + planck_uv(1e6 / (D65_MIRED + mireds)) - planck_uv(1e6 / D65_MIRED))


@lru_cache(maxsize=256)
def balance_matrix(temperature: float, tint: float) -> np.ndarray:
    """Linear Rec.709 to linear Rec.709."""
    m = np.eye(3)
    if temperature:
        w = warm_white(min(abs(temperature), 2 * MAX_TEMPERATURE))
        m = spaces.adaptation(spaces.D65, w) if temperature > 0 else spaces.adaptation(w, spaces.D65)
    if tint:
        to = uv_to_xy(_D65_UV + np.array([_ALONG[1], -_ALONG[0]]) * tint * TINT_UNIT)  # lower v is magenta
        m = spaces.adaptation(spaces.D65, to) @ m
    rgb = spaces.rgb_to_xyz("rec709")
    return np.linalg.inv(rgb) @ m @ rgb


def neutral_matrix(rgb) -> np.ndarray:
    """Linear Rec.709 matrix that makes the picked display colour ``rgb`` a grey of the same luminance."""
    lin = np.maximum(np.asarray(rgb[:3], float), 1e-4) ** DISPLAY_GAMMA
    to_xyz = spaces.rgb_to_xyz("rec709")
    xyz = to_xyz @ lin
    s = xyz.sum()
    cat = spaces.adaptation((xyz[0] / s, xyz[1] / s), spaces.D65)
    return np.linalg.inv(to_xyz) @ cat @ to_xyz


def temperature_tint_for(rgb) -> tuple[float, float]:
    """The primaries' temperature and tint that turn a picked display colour grey."""
    from scipy.optimize import least_squares

    lin = np.maximum(np.asarray(rgb[:3], float), 1e-4) ** DISPLAY_GAMMA
    lin = lin / lin.mean()

    def err(q):
        out = balance_matrix(float(q[0]), float(q[1])) @ lin
        return [out[0] - out[1], out[2] - out[1]]

    r = least_squares(err, [0.0, 0.0], bounds=([-MAX_TEMPERATURE, -100], [MAX_TEMPERATURE, 100]), x_scale=[10, 10], diff_step=1e-3)
    return float(r.x[0]), float(r.x[1])
