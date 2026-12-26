"""Sound processors and the maths under them.

Contract: ``process(block, params)`` takes float32 ``(n, channels)`` and gives the same shape. It
may be called with any ``n`` and must give the same samples however the sound is cut up, so state is
kept to the sample. ``latency`` is how many samples late the output is; the mixer feeds the sound
that much early. There are no loops over samples: recursions run in scipy's filters, or are
rewritten so that numpy can do them at once (see ``Follower``).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import firwin, lfilter, sosfilt, upfirdn

QUIET = 1e-9


class Processor:
    latency = 0
    settle = 0.25  # seconds of earlier sound wanted before a new place
    tail = 0.1  # seconds it goes on after the sound stops
    wants_key = False
    key: np.ndarray | None = None

    def __init__(self, rate: int, channels: int = 2):
        self.rate, self.channels = rate, channels
        self.reset()

    def reset(self) -> None:
        pass

    def seek(self, sample: int) -> None:
        """The place of the next sample. Only slow wobbles need it."""

    def process(self, x: np.ndarray, p: dict[str, Any]) -> np.ndarray:
        raise NotImplementedError


def to_db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(x, QUIET))


def from_db(x):
    return np.exp(np.asarray(x) * 0.11512925464970229)


def coef(ms: float, rate: int) -> float:
    """One-pole factor that covers 63 percent of a step in ``ms``."""
    return float(np.exp(-1000.0 / (max(ms, 0.01) * rate)))


# ---------------------------------------------------------------- filters (RBJ cookbook, second order)


def biquad(kind: str, rate: int, freq: float, gain_db: float = 0.0, q: float = 0.7071) -> np.ndarray:
    """One second-order section ``[b0 b1 b2 1 a1 a2]``."""
    f = min(max(freq, 1.0), rate * 0.49)
    w = 2 * np.pi * f / rate
    c, s = np.cos(w), np.sin(w)
    al = s / (2 * max(q, 0.05))
    A = 10 ** (gain_db / 40)
    if kind == "low_cut":
        b, a = [(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + al, -2 * c, 1 - al]
    elif kind == "high_cut":
        b, a = [(1 - c) / 2, 1 - c, (1 - c) / 2], [1 + al, -2 * c, 1 - al]
    elif kind == "band":  # peak gain 1
        b, a = [al, 0.0, -al], [1 + al, -2 * c, 1 - al]
    elif kind == "notch":
        b, a = [1.0, -2 * c, 1.0], [1 + al, -2 * c, 1 - al]
    elif kind == "bell":
        b, a = [1 + al * A, -2 * c, 1 - al * A], [1 + al / A, -2 * c, 1 - al / A]
    elif kind == "low_shelf":
        k = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) - (A - 1) * c + k), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - k)]
        a = [(A + 1) + (A - 1) * c + k, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - k]
    elif kind == "high_shelf":
        k = 2 * np.sqrt(A) * al
        b = [A * ((A + 1) + (A - 1) * c + k), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - k)]
        a = [(A + 1) - (A - 1) * c + k, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - k]
    else:
        raise ValueError(kind)
    return np.array([*b, *a], np.float64) / a[0]


# Q of each section, so that the whole is a Butterworth filter of that slope in dB per octave.
_BUTTER = {12: (0.7071,), 24: (0.5412, 1.3066), 36: (0.5176, 0.7071, 1.9319), 48: (0.5098, 0.6013, 0.8999, 2.5629)}


def cut(kind: str, rate: int, freq: float, slope: int = 12) -> list[np.ndarray]:
    return [biquad(kind, rate, freq, 0.0, q) for q in _BUTTER.get(int(slope), _BUTTER[12])]


def response(sos: np.ndarray, freqs: np.ndarray, rate: int) -> np.ndarray:
    """Gain in dB of a filter at ``freqs``."""
    z = np.exp(-2j * np.pi * np.asarray(freqs, np.float64) / rate)
    h = np.ones(len(z), complex)
    for b0, b1, b2, a0, a1, a2 in np.atleast_2d(sos):
        h *= (b0 + b1 * z + b2 * z * z) / (a0 + a1 * z + a2 * z * z)
    return 20 * np.log10(np.maximum(np.abs(h), 1e-9))


try:  # scipy's own inner loop, without the checks around it, which cost more than the filter
    from scipy.signal._sosfilt import _sosfilt as _loop
except ImportError:
    _loop = None


def run_sections(sos: np.ndarray, x: np.ndarray, zi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``sosfilt`` along axis 0 of ``(n, channels)``, with ``zi`` as ``(channels, sections, 2)``."""
    if _loop is not None:
        y, z = np.array(x.T, np.float64, order="C"), zi.copy()
        _loop(sos, y, z)
        return y.T, z
    y, z = sosfilt(sos, x, axis=0, zi=zi.transpose(1, 2, 0))
    return y, np.ascontiguousarray(z.transpose(2, 0, 1))


class Filter:
    """A bank of sections with memory. A change of coefficients is blended over a few milliseconds."""

    BLEND = 192

    def __init__(self, channels: int):
        self.channels = channels
        self.sos: np.ndarray | None = None
        self.zi = np.zeros((channels, 0, 2))

    def reset(self) -> None:
        self.sos = None

    def __call__(self, x: np.ndarray, sos: np.ndarray) -> np.ndarray:
        if len(sos) == 0:
            self.sos = None
            return x
        if self.sos is None or len(self.sos) != len(sos):
            self.sos, self.zi = sos, np.zeros((self.channels, len(sos), 2))
        elif sos is not self.sos and not np.array_equal(sos, self.sos):
            n = min(self.BLEND, len(x))
            old, _ = run_sections(self.sos, x[:n], self.zi)
            self.sos = sos
            y, self.zi = run_sections(sos, x, self.zi)
            w = np.linspace(0, 1, n)[:, None]
            y[:n] = old * (1 - w) + y[:n] * w
            return y.astype(np.float32, order="C")
        y, self.zi = run_sections(sos, x, self.zi)
        return y.astype(np.float32, order="C")


# ---------------------------------------------------------------- level followers


class Follower:
    """Attack and release smoothing of an amount that is 0 at rest, such as dB of gain reduction.

    ``y1[n] = max(x[n], r * y1[n-1])`` holds peaks and lets them fall at the release rate. It is worked
    out at once: with ``y1 = max over k <= n of x[k] * r^(n-k)``, the log of it is a running maximum
    of ``log x[k] - k log r``. An ordinary one-pole filter then gives the attack.
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.held = -np.inf  # log of y1
        self.zi = np.zeros(1)

    def __call__(self, x: np.ndarray, attack: float, release: float) -> np.ndarray:
        n = len(x)
        if self.held < -20 and abs(self.zi[0]) < 1e-7 and not x.any():  # at rest
            self.reset()
            return np.zeros(n)
        fall = -np.log(release)
        k = np.arange(1, n + 1) * fall
        lx = np.log(np.maximum(x, 1e-12))
        run = np.maximum.accumulate(lx + k)
        run = np.maximum(run, self.held) - k
        self.held = float(run[-1])
        y1 = np.exp(run)
        y, self.zi = lfilter([1 - attack], [1, -attack], y1, zi=self.zi)
        return y


class Peaks:
    """Peak level with an instant rise and a fall of ``release``."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.held = -np.inf

    def __call__(self, x: np.ndarray, release: float) -> np.ndarray:
        k = np.arange(1, len(x) + 1) * -np.log(release)
        run = np.maximum(np.maximum.accumulate(np.log(np.maximum(x, 1e-12)) + k), self.held) - k
        self.held = float(run[-1])
        return np.exp(run)


class Delay:
    """A fixed delay."""

    def __init__(self, n: int, channels: int):
        self.n, self.channels = n, channels
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros((self.n, self.channels), np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.n == 0:
            return x
        both = np.concatenate([self.buf, x])
        self.buf = both[len(x) :].copy()
        return both[: len(x)]


class Fir:
    """Convolution with a short response per channel ``(taps, channels)``, by FFT, with memory."""

    def __init__(self, h: np.ndarray):
        self.h = np.asarray(h, np.float32)
        self.spectra: dict[int, np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros((len(self.h) - 1, self.h.shape[1]), np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        both = np.concatenate([self.buf, x])
        size = next_fast_len(len(both), real=True)
        if size not in self.spectra:
            if len(self.spectra) > 6:
                self.spectra.clear()
            self.spectra[size] = rfft(self.h, size, axis=0)
        self.buf = both[len(x) :].copy()
        return irfft(rfft(both, size, axis=0) * self.spectra[size], size, axis=0)[len(both) - len(x) : len(both)].astype(np.float32)


# ---------------------------------------------------------------- oversampling


@lru_cache(maxsize=4)
def _os_filter(factor: int, taps: int = 24) -> np.ndarray:
    return (firwin(2 * taps * factor + 1, 0.92 / factor, window=("kaiser", 8.0)) * factor).astype(np.float32)


@lru_cache(maxsize=4)
def _os_phases(factor: int, taps: int) -> np.ndarray:
    """``(window, factor)``: a window of input times this gives the output samples of each phase."""
    h = np.append(_os_filter(factor, taps), np.zeros(factor - 1, np.float32)).reshape(2 * taps + 1, factor)
    return np.ascontiguousarray(h[::-1])


class Upsampler:
    """Rate times ``factor``, late by ``taps`` samples."""

    def __init__(self, factor: int = 4, channels: int = 2, taps: int = 24):
        self.f, self.taps, self.channels = factor, taps, channels
        self.h = _os_phases(factor, taps)
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros((2 * self.taps, self.channels), np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        both = np.concatenate([self.buf, x])
        self.buf = both[len(x) :].copy()
        # A matrix product does the filtering, which is several times quicker than a filter call.
        win = np.lib.stride_tricks.sliding_window_view(both, 2 * self.taps + 1, axis=0)
        out = np.empty((len(x) * self.f, self.channels), np.float32)
        for c in range(self.channels):
            out[:, c] = (np.ascontiguousarray(win[:, c]) @ self.h).reshape(-1)
        return out


class Downsampler:
    def __init__(self, factor: int = 4, channels: int = 2, taps: int = 24):
        self.f, self.taps, self.channels = factor, taps, channels
        self.h = _os_filter(factor, taps) / factor
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros((2 * self.taps * self.f, self.channels), np.float32)

    def __call__(self, y: np.ndarray) -> np.ndarray:
        both = np.concatenate([self.buf, y.astype(np.float32, copy=False)])
        self.buf = both[len(y) :].copy()
        win = np.lib.stride_tricks.sliding_window_view(both, 2 * self.taps * self.f + 1, axis=0)[:: self.f]
        return np.stack([np.ascontiguousarray(win[:, c]) @ self.h for c in range(self.channels)], 1)


def true_peak(x: np.ndarray, factor: int = 4) -> float:
    """Highest level between the samples, linear (BS.1770 annex 2)."""
    if len(x) == 0:
        return 0.0
    x = x if x.ndim == 2 else x[:, None]
    y = upfirdn(_os_filter(factor), x, factor, 1, axis=0)
    return max(float(np.abs(x).max()), float(np.abs(y).max()))


def link(x: np.ndarray, linked: bool = True) -> np.ndarray:
    """The level each channel is judged by: the loudest one when they are linked."""
    a = np.abs(x)
    if linked and a.shape[1] == 2:
        return np.maximum(a[:, 0], a[:, 1])
    return a.max(1) if linked else a


def widest(x: np.ndarray) -> np.ndarray:
    """Largest size in each row. Going by columns is many times quicker for a few of them."""
    a = np.abs(x)
    out = a[:, 0].copy()
    for i in range(1, a.shape[1]):
        np.maximum(out, a[:, i], out=out)
    return out


def running_max(x: np.ndarray, size: int) -> np.ndarray:
    """Largest of the last ``size`` values. The first ``size - 1`` results need earlier input."""
    return maximum_filter1d(x, size, origin=(size - 1) // 2, mode="nearest")


def running_mean(x: np.ndarray, size: int) -> np.ndarray:
    return uniform_filter1d(x, size, origin=(size - 1) // 2, mode="nearest")
