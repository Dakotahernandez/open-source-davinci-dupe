"""The built-in sound effects, the crossfade and the sound generators."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.fft import irfft, rfft

from ..audio.dsp import (
    Delay,
    Downsampler,
    Filter,
    Fir,
    Follower,
    Peaks,
    Processor,
    Upsampler,
    biquad,
    coef,
    cut,
    from_db,
    link,
    response,
    running_max,
    running_mean,
    to_db,
    widest,
)
from ..audio.filters import firwin, lfilter
from .registry import EffectDef, ParamDef, register


def num(id, label, default, lo, hi, step=0.1, unit="", group="", tip="", **kw) -> ParamDef:
    return ParamDef(id, label, "float", float(default), float(lo), float(hi), step, unit, group=group, tooltip=tip, **kw)


def flag(id, label, default, group="", tip="") -> ParamDef:
    return ParamDef(id, label, "bool", default, animatable=False, group=group, tooltip=tip)


def pick(id, label, default, choices, group="", tip="") -> ParamDef:
    return ParamDef(id, label, "choice", default, choices=tuple(choices), animatable=False, group=group, tooltip=tip)


def _mixed(dry: np.ndarray, wet: np.ndarray, percent: float) -> np.ndarray:
    m = np.float32(min(max(percent, 0.0), 100.0) / 100)
    return wet if m >= 1 else dry * (1 - m) + wet * m


# ---------------------------------------------------------------- equaliser

EQ_BANDS = (  # id, label, kind
    ("lc", "Low cut", "low_cut"), ("ls", "Low shelf", "low_shelf"), ("b1", "Bell 1", "bell"),
    ("b2", "Bell 2", "bell"), ("b3", "Bell 3", "bell"), ("hs", "High shelf", "high_shelf"), ("hc", "High cut", "high_cut"),
)
_SLOPES = (("12", "12 dB/oct"), ("24", "24 dB/oct"), ("36", "36 dB/oct"), ("48", "48 dB/oct"))


def _eq_params() -> tuple[ParamDef, ...]:
    out = []
    start = {"lc": 80, "ls": 120, "b1": 300, "b2": 1200, "b3": 4000, "hs": 8000, "hc": 16000}
    for b, label, kind in EQ_BANDS:
        if kind in ("low_cut", "high_cut"):
            out += [flag(f"{b}_on", "On", False, label), num(f"{b}_freq", "Frequency", start[b], 20, 20000, 1, "Hz", label),
                    pick(f"{b}_slope", "Slope", "24", _SLOPES, label)]
        else:
            out += [num(f"{b}_gain", "Gain", 0, -24, 24, 0.1, "dB", label), num(f"{b}_freq", "Frequency", start[b], 20, 20000, 1, "Hz", label),
                    num(f"{b}_q", "Width (Q)", 0.7 if "shelf" in kind else 1.0, 0.1, 18, 0.01, "", label)]
    return tuple(out) + (num("gain", "Output", 0, -24, 24, 0.1, "dB", "Output"),)


@lru_cache(maxsize=512)
def _band(kind: str, rate: int, freq: float, gain: float, q: float) -> tuple:
    if kind in ("low_cut", "high_cut"):
        return tuple(cut(kind, rate, freq, int(q)))
    return (biquad(kind, rate, freq, gain, q),)


def eq_band_sections(p: dict, band: str, rate: int) -> tuple:
    """The filter sections of one band, none when it does nothing."""
    kind = next(k for b, _l, k in EQ_BANDS if b == band)
    if kind in ("low_cut", "high_cut"):
        return _band(kind, rate, float(p[f"{band}_freq"]), 0.0, float(p[f"{band}_slope"])) if p[f"{band}_on"] else ()
    g = float(p[f"{band}_gain"])
    return _band(kind, rate, float(p[f"{band}_freq"]), g, float(p[f"{band}_q"])) if abs(g) > 0.005 else ()


def eq_sections(p: dict, rate: int) -> list[np.ndarray]:
    return [s for b, _l, _k in EQ_BANDS for s in eq_band_sections(p, b, rate)]


def eq_response(p: dict, freqs: np.ndarray, rate: int = 48000, band: str = "") -> np.ndarray:
    """What the equaliser does in dB at each of ``freqs``, all together or for one band."""
    sos = eq_band_sections(p, band, rate) if band else eq_sections(p, rate)
    out = response(np.array(sos), freqs, rate) if len(sos) else np.zeros(len(freqs))
    return out + (0.0 if band else float(p["gain"]))


class Equaliser(Processor):
    settle = 0.3

    def reset(self) -> None:
        self._all = Filter(self.channels)
        self._sig = ()
        self._params, self._sos = None, None
        self.tap: np.ndarray | None = None  # the last block given out, for the display

    def process(self, x, p):
        self.tap = y = self._work(x, p)
        return y

    def _work(self, x, p):
        if p is self._params:  # nothing was touched since the block before
            if self._sos is not None:
                x = self._all(x, self._sos)
            return x * self._gain if self._gain != 1 else x
        parts = {b: eq_band_sections(p, b, self.rate) for b, _l, _k in EQ_BANDS}
        sig = tuple(len(s) for s in parts.values())
        sos = [s for b in parts.values() for s in b]
        if sos:
            if sig != self._sig:
                # Sections appear or go: carry over the memory of the bands that stay.
                old, new, a = self._all, Filter(self.channels), 0
                kept = {}
                for b, k in zip(parts, self._sig, strict=False):
                    kept[b], a = (a, k), a + k
                new.sos, new.zi, at = np.array(sos), np.zeros((self.channels, len(sos), 2)), 0
                for b, s in parts.items():
                    a, k = kept.get(b, (0, 0))
                    if s and k == len(s) and old.sos is not None:
                        new.zi[:, at : at + k] = old.zi[:, a : a + k]
                    at += len(s)
                self._all = new
            self._sos = np.array(sos)
            x = self._all(x, self._sos)
        else:
            self._sos = None
            self._all.reset()
        self._sig = sig
        self._params, self._gain = p, np.float32(from_db(float(p["gain"])))
        return x * self._gain if self._gain != 1 else x


register(EffectDef(
    "audio.eq", "Equaliser", "audio", _eq_params(), make=Equaliser, tags=("tone", "equalizer", "filter"),
    description="Seven bands: cuts and shelves at both ends and three bells",
    identity=lambda p: not eq_sections(p, 48000) and p["gain"] == 0,
))


# ---------------------------------------------------------------- dynamics


def compressor_curve(level_db, threshold: float, ratio: float, knee: float) -> np.ndarray:
    """Gain reduction in dB (0 or more) for a level, with a rounded bend ``knee`` dB wide."""
    over = np.asarray(level_db, np.float64) - threshold
    k = 1 - 1 / max(ratio, 1.0)
    if knee <= 0:
        return np.maximum(over, 0) * k
    bend = np.clip(over + knee / 2, 0, knee)
    return k * (bend * bend / (2 * knee) + np.maximum(over - knee / 2, 0))


class Compressor(Processor):
    settle, tail = 1.0, 0.1

    def reset(self) -> None:
        self.env = [Follower() for _ in range(self.channels)]
        self.reduction = 0.0  # dB, for the display
        self.level = -120.0

    def process(self, x, p):
        linked = bool(p["link"])
        side = link(x, linked)
        at, rel = coef(p["attack"], self.rate), coef(p["release"], self.rate)
        cols = [side] if linked else [side[:, i] for i in range(self.channels)]
        gains, most = [], 0.0
        for i, c in enumerate(cols):
            r = self.env[i](compressor_curve(to_db(c), p["threshold"], p["ratio"], p["knee"]), at, rel)
            most = max(most, float(r.max()))
            gains.append(from_db(p["makeup"] - r))
        self.reduction, self.level = most, float(to_db(side.max()))
        g = gains[0][:, None] if linked else np.stack(gains, 1)
        return _mixed(x, (x * g).astype(np.float32), p["mix"])


register(EffectDef(
    "audio.compressor", "Compressor", "audio", (
        num("threshold", "Threshold", -20, -60, 0, 0.1, "dB", tip="Sound above this is turned down"),
        num("ratio", "Ratio", 3, 1, 20, 0.1, ":1", tip="How many dB over the threshold become one"),
        num("knee", "Knee", 6, 0, 24, 0.1, "dB", tip="How gently it starts around the threshold"),
        num("attack", "Attack", 10, 0.1, 200, 0.1, "ms"),
        num("release", "Release", 150, 5, 2000, 1, "ms"),
        num("makeup", "Make-up gain", 0, -12, 24, 0.1, "dB"),
        num("mix", "Mix", 100, 0, 100, 1, "%"),
        flag("link", "Link left and right", True, tip="Both sides get the same gain, so the middle stays in place"),
    ), make=Compressor, tags=("dynamics", "level", "voice"), description="Evens out loud and quiet parts",
))


class Limiter(Processor):
    """Looks ahead at peaks between the samples, so the gain is already down when one arrives."""

    settle, tail = 0.6, 0.1
    OVER, TAPS = 4, 12

    def __init__(self, rate: int, channels: int = 2):
        self.look = max(8, round(rate * 0.004))
        self.latency = self.TAPS + self.look - 1
        super().__init__(rate, channels)

    def reset(self) -> None:
        self.up = Upsampler(self.OVER, self.channels, self.TAPS)
        self.sample = Delay(self.TAPS, self.channels)
        self.wait = Delay(self.latency, self.channels)
        self.peaks = Peaks()
        self.hold = np.zeros(self.look)
        self.mean = np.zeros(self.look - 1)
        self.reduction, self.level = 0.0, -120.0

    def process(self, x, p):
        x = x * np.float32(from_db(p["gain"]))
        n, w = len(x), self.look
        # The samples themselves count too: the filter between them rounds off the very top of a click.
        peak = np.maximum(widest(self.up(x).reshape(n, -1)), widest(self.sample(x)))
        need = np.maximum(to_db(peak) - (p["ceiling"] - 0.05), 0)
        self.level = float(to_db(peak.max()))
        late = self.wait(x)
        if not need.any() and self.peaks.held < -11 and not self.hold.any() and not self.mean.any():
            self.peaks.reset()
            self.reduction = 0.0
            return late
        fall = self.peaks(need, coef(p["release"], self.rate))
        fall[fall < 1e-4] = 0
        both = np.concatenate([self.hold, fall])
        self.hold = both[n:].copy()
        held = running_max(both, w + 1)[w:]
        both = np.concatenate([self.mean, held])
        self.mean = both[n:].copy()
        r = running_mean(both, w)[w - 1 :]
        r = np.maximum(r, 0)
        self.reduction = float(r.max())
        return (late * from_db(-r)[:, None]).astype(np.float32)


register(EffectDef(
    "audio.limiter", "Limiter", "audio", (
        num("gain", "Input gain", 0, -12, 24, 0.1, "dB", tip="Drives the sound into the ceiling"),
        num("ceiling", "Ceiling", -1, -12, 0, 0.1, "dB", tip="No peak goes over this, also between the samples (dBTP)"),
        num("release", "Release", 80, 5, 1000, 1, "ms"),
    ), make=Limiter, tags=("dynamics", "loudness", "peak"), description="Stops every peak at a ceiling",
))


class Gate(Processor):
    settle, tail = 1.0, 0.1

    def reset(self) -> None:
        self.level_env, self.env = Peaks(), Follower()
        self.past = np.zeros(0)
        self.reduction, self.level = 0.0, -120.0

    def process(self, x, p):
        lvl = to_db(self.level_env(link(x), coef(8.0, self.rate)))
        rng = float(p["range"])
        shut = np.clip((p["threshold"] - lvl) * (p["ratio"] - 1), 0, rng)
        hold = max(1, int(p["hold"] * self.rate / 1000))
        past = self.past[-hold:] if len(self.past) >= hold else np.concatenate([np.zeros(hold - len(self.past)), self.past])
        both = np.concatenate([past, rng - shut])
        self.past = both[-hold:].copy()
        opened = running_max(both, hold + 1)[hold:] if hold > 1 else both[hold:]
        r = rng - self.env(opened, coef(p["attack"], self.rate), coef(p["release"], self.rate))
        self.reduction, self.level = float(r.min()), float(lvl.max())
        return (x * from_db(-np.maximum(r, 0))[:, None]).astype(np.float32)


register(EffectDef(
    "audio.gate", "Gate and expander", "audio", (
        num("threshold", "Threshold", -45, -80, 0, 0.1, "dB", tip="Sound below this is turned down"),
        num("ratio", "Ratio", 10, 1, 20, 0.1, ":1", tip="Low is a gentle expander, high is a hard gate"),
        num("range", "Most reduction", 40, 0, 80, 0.1, "dB"),
        num("attack", "Attack", 1, 0.05, 100, 0.05, "ms"),
        num("hold", "Hold", 60, 0, 1000, 1, "ms"),
        num("release", "Release", 150, 5, 2000, 1, "ms"),
    ), make=Gate, tags=("dynamics", "noise", "silence"), description="Turns down the gaps between words or hits",
))


@lru_cache(maxsize=64)
def _high_part(rate: int, freq: float, taps: int) -> np.ndarray:
    return firwin(taps, min(freq, rate * 0.45), fs=rate, pass_zero=False, window=("kaiser", 6.0))


class DeEsser(Processor):
    """Splits with a linear-phase filter, so the two parts add up to exactly the sound that came in."""

    settle, tail = 0.4, 0.05

    def __init__(self, rate: int, channels: int = 2):
        self.taps = 2 * (rate // 500) + 1
        self.latency = self.taps // 2
        super().__init__(rate, channels)

    def reset(self) -> None:
        self.split, self.env, self.freq = None, Follower(), 0.0
        self.wait = Delay(self.latency, self.channels)
        self.reduction, self.level = 0.0, -120.0

    def process(self, x, p):
        f = float(round(p["freq"], -1))
        if f != self.freq:
            old = self.split
            self.freq, self.split = f, Fir(np.repeat(_high_part(self.rate, f, self.taps)[:, None], self.channels, 1))
            if old is not None:
                self.split.buf = old.buf
        high, x = self.split(x), self.wait(x)
        lvl = to_db(link(high))
        r = np.minimum(self.env(compressor_curve(lvl, p["threshold"], 6.0, 4.0), coef(1.0, self.rate), coef(60.0, self.rate)), p["range"])
        self.reduction, self.level = float(r.max()), float(lvl.max())
        if p["listen"]:
            return high
        return (x - high * (1 - from_db(-r))[:, None]).astype(np.float32)


register(EffectDef(
    "audio.deesser", "De-esser", "audio", (
        num("freq", "Above", 5500, 2000, 12000, 10, "Hz", tip="Only sound above this is turned down"),
        num("threshold", "Threshold", -30, -60, 0, 0.1, "dB"),
        num("range", "Most reduction", 10, 0, 24, 0.1, "dB"),
        flag("listen", "Hear only the high part", False),
    ), make=DeEsser, tags=("voice", "sibilance"), description="Softens sharp s sounds",
))


class Ducker(Processor):
    settle, tail, wants_key = 1.0, 0.0, True

    def reset(self) -> None:
        self.level_env, self.env = Peaks(), Follower()
        self.reduction, self.level = 0.0, -120.0

    def process(self, x, p):
        k = self.key
        if k is None:
            return x
        lvl = to_db(self.level_env(link(k), coef(60.0, self.rate)))
        want = np.clip((lvl - p["threshold"]) / 6 + 0.5, 0, 1) * p["amount"]
        r = self.env(want, coef(p["attack"], self.rate), coef(p["release"], self.rate))
        self.reduction, self.level = float(r.max()), float(lvl.max())
        return (x * from_db(-r)[:, None]).astype(np.float32)


register(EffectDef(
    "audio.ducker", "Ducker", "audio", (
        ParamDef("source", "Listen to", "data", "", animatable=False, tooltip="The track that turns this one down, such as speech"),
        num("amount", "Turn down by", 12, 0, 40, 0.1, "dB"),
        num("threshold", "When it is over", -36, -70, 0, 0.1, "dB"),
        num("attack", "Fade down", 120, 1, 2000, 1, "ms"),
        num("release", "Fade back", 600, 10, 5000, 1, "ms"),
    ), make=Ducker, tags=("dynamics", "music", "sidechain", "voice"), description="Lowers this track while another one speaks",
))


# ---------------------------------------------------------------- space

_LINES = np.array([29.71, 37.13, 41.11, 43.73, 53.27, 59.93, 67.79, 73.09])  # ms, no common factor
_H2 = np.array([[1.0, 1.0], [1.0, -1.0]])
_H8 = np.kron(np.kron(_H2, _H2), _H2) / np.sqrt(8)


@lru_cache(maxsize=16)
def _diffuser(rate: int, ms: float) -> np.ndarray:
    """A short burst of sparse random pulses for each side, which turns a click into a smooth wash."""
    n = int(rate * ms / 1000)
    rng = np.random.default_rng(20240517)
    h = np.zeros((n, 2))
    grid = max(4, rate // 2400)
    for c in range(2):
        at = np.arange(0, n - grid, grid)
        at = at + rng.integers(0, grid, len(at))
        h[at, c] = rng.choice([-1.0, 1.0], len(at)) * np.exp(-3.0 * at / n)
    return h / np.sqrt((h**2).sum(0, keepdims=True))


class Reverb(Processor):
    """Eight delay lines feeding each other through an orthogonal matrix, each with its own damping."""

    settle, tail = 2.0, 12.0

    def __init__(self, rate: int, channels: int = 2):
        self.longest = int(rate * _LINES[-1] * 1.8 / 1000) + 2
        super().__init__(rate, channels)

    def reset(self) -> None:
        self.lines = np.zeros((8, self.longest))
        self.damp = np.zeros((8, 1))
        self.fir = Fir(_diffuser(self.rate, 24.0))
        self.pre = np.zeros((int(self.rate * 0.25) + 1, 2), np.float32)
        self.low = Filter(2)

    def process(self, x, p):
        n = len(x)
        both = np.concatenate([self.pre, x])
        self.pre = both[n:].copy()
        d = int(min(p["predelay"], 250) * self.rate / 1000)
        inp = both[len(self.pre) - d : len(self.pre) - d + n]
        inp = self.fir(self.low(inp, np.array(cut("low_cut", self.rate, p["low_cut"], 12))))
        size = 0.4 + 1.3 * min(max(p["size"], 0), 100) / 100
        length = (_LINES * size * self.rate / 1000).astype(int) | 1
        g = 10 ** (-3.0 * length / (self.rate * max(p["decay"], 0.1)))
        dull = max(0.05, 1 - 0.95 * p["damping"] / 100)  # decay time of the highest sounds against the lowest
        pole = np.clip(np.log(10) / 4 * np.log10(g) * (1 - 1 / dull**2), 0, 0.97)
        push = np.tile(inp.T, (4, 1)) * 0.5
        push[2:4] *= -1
        push[6:8] *= -1
        level = np.sqrt(np.mean(1 - g * g))
        wet = np.empty((8, n))
        i, step = 0, int(length.min())
        while i < n:
            m = min(step, n - i)
            buf = self.lines
            end = self.longest
            taps = np.stack([buf[k, end - length[k] : end - length[k] + m] for k in range(8)])
            for k in range(8):
                taps[k], self.damp[k] = lfilter([g[k] * (1 - pole[k])], [1, -pole[k]], taps[k], zi=self.damp[k])
            wet[:, i : i + m] = taps
            new = _H8 @ taps + push[:, i : i + m]
            self.lines = np.concatenate([buf[:, m:], new], 1)
            i += m
        s = 0.7071 * level
        left = (wet[0] + wet[2] - wet[4] - wet[6]) * s
        right = (wet[1] + wet[3] - wet[5] - wet[7]) * s
        w = min(max(p["width"], 0), 100) / 100
        mid, side = (left + right) / 2, (left - right) / 2 * w
        return _mixed(x, np.stack([mid + side, mid - side], 1).astype(np.float32), p["mix"])


register(EffectDef(
    "audio.reverb", "Reverb", "audio", (
        num("size", "Room size", 50, 0, 100, 1, "%"),
        num("decay", "Decay", 1.6, 0.1, 10, 0.05, "s", tip="Time until the room has gone 60 dB down"),
        num("predelay", "Pre-delay", 12, 0, 250, 1, "ms", tip="Gap before the room answers"),
        num("damping", "Damping", 45, 0, 100, 1, "%", tip="How much sooner high sounds die away"),
        num("low_cut", "Low cut", 120, 20, 1000, 1, "Hz"),
        num("width", "Width", 100, 0, 100, 1, "%"),
        num("mix", "Mix", 25, 0, 100, 1, "%"),
    ), make=Reverb, tags=("space", "room", "hall"), description="Puts the sound in a room",
))


class Echo(Processor):
    settle, tail = 2.0, 6.0

    def reset(self) -> None:
        self.line = np.zeros((int(self.rate * 2.1), self.channels), np.float32)
        self.tone = np.zeros((1, self.channels))
        self.was = 0

    def process(self, x, p):
        n = len(x)
        d = min(max(int(p["time"] * self.rate / 1000), 480), len(self.line) - 1)
        old, self.was = self.was or d, d
        fb = min(p["feedback"], 95) / 100
        a = np.exp(-2 * np.pi * min(p["tone"], self.rate * 0.45) / self.rate)
        wet = np.empty((n, self.channels), np.float32)
        i, step, size = 0, min(d, old), len(self.line)
        while i < n:
            m = min(step, n - i)
            e = self.line[size - d : size - d + m]
            if old != d:
                w = np.linspace(0, 1, m, dtype=np.float32)[:, None]
                e, old = self.line[size - old : size - old + m] * (1 - w) + e * w, d
            e, self.tone = lfilter([1 - a], [1, -a], e, axis=0, zi=self.tone)
            wet[i : i + m] = e
            feed = x[i : i + m]
            if p["ping_pong"] and self.channels == 2:
                feed = np.stack([feed.mean(1) + fb * e[:, 1], fb * e[:, 0] / max(fb, 1e-3)], 1)
            else:
                feed = feed + fb * e
            self.line = np.concatenate([self.line[m:], feed.astype(np.float32)])
            i += m
        m = np.float32(p["mix"] / 100)
        return x * (1 - m) + wet * m


register(EffectDef(
    "audio.delay", "Echo", "audio", (
        num("time", "Time", 350, 10, 2000, 1, "ms"),
        num("feedback", "Repeats", 35, 0, 95, 1, "%"),
        num("tone", "Tone", 6000, 200, 20000, 10, "Hz", tip="Each repeat loses what is above this"),
        flag("ping_pong", "Bounce left and right", False),
        num("mix", "Mix", 30, 0, 100, 1, "%"),
    ), make=Echo, tags=("space", "delay"), description="Repeats that fade away",
))


class Chorus(Processor):
    settle, tail = 0.1, 0.06

    def reset(self) -> None:
        self.past = np.zeros((int(self.rate * 0.06), self.channels), np.float32)
        self.at = 0

    def seek(self, sample: int) -> None:
        self.at = sample

    def process(self, x, p):
        n, h = len(x), len(self.past)
        both = np.concatenate([self.past, x])
        t = (self.at + np.arange(n)) / self.rate
        depth = p["depth"] * self.rate / 1000
        wet = np.zeros((n, self.channels))
        for v in range(3):
            for c in range(self.channels):
                ph = 2 * np.pi * (p["rate"] * (1 + 0.13 * v) * t + v / 3 + 0.25 * c)
                pos = h + np.arange(n) - (0.007 * self.rate + 0.005 * v * self.rate + depth * (1 + np.sin(ph)) / 2)
                i = np.floor(pos).astype(np.int64)
                f = pos - i
                a, b, d, e = both[i - 1, c], both[i, c], both[i + 1, c], both[np.minimum(i + 2, h + n - 1), c]
                wet[:, c] += b + 0.5 * f * (d - a + f * (2 * a - 5 * b + 4 * d - e + f * (3 * (b - d) + e - a)))
        self.past = both[n:].copy()
        self.at += n
        m = p["mix"] / 100
        return (x * (1 - m) + wet * (m / np.sqrt(3))).astype(np.float32)


register(EffectDef(
    "audio.chorus", "Chorus", "audio", (
        num("rate", "Speed", 0.8, 0.05, 8, 0.01, "Hz"),
        num("depth", "Depth", 4, 0.1, 12, 0.1, "ms"),
        num("mix", "Mix", 45, 0, 100, 1, "%"),
    ), make=Chorus, tags=("space", "thicken", "doubling"), description="Several slightly wandering copies",
))


# ---------------------------------------------------------------- character


class Saturation(Processor):
    settle = 0.05
    OVER, TAPS = 8, 16

    def __init__(self, rate: int, channels: int = 2):
        self.latency = 2 * self.TAPS
        super().__init__(rate, channels)

    def reset(self) -> None:
        self.up = Upsampler(self.OVER, self.channels, self.TAPS)
        self.down = Downsampler(self.OVER, self.channels, self.TAPS)
        self.wait = Delay(self.latency, self.channels)
        self.tone, self.dc = Filter(self.channels), Filter(self.channels)

    def process(self, x, p):
        drive = np.float32(from_db(p["drive"]))
        y = self.up(x) * drive
        kind = p["character"]
        if kind == "hard":
            y = np.clip(y, -1, 1)
        elif kind == "warm":  # uneven, so it adds even harmonics
            y = np.tanh(y + np.float32(0.25)) - np.float32(np.tanh(0.25))
        else:
            y = np.tanh(y)
        y = self.down(y / max(1.0, float(drive) ** 0.6)).astype(np.float32)
        if kind == "warm":
            y = self.dc(y, np.array([biquad("low_cut", self.rate, 12)]))
        if p["tone"] < 19999:
            y = self.tone(y, np.array([biquad("high_cut", self.rate, p["tone"])]))
        return _mixed(self.wait(x), y * np.float32(from_db(p["output"])), p["mix"])


register(EffectDef(
    "audio.saturation", "Saturation", "audio", (
        num("drive", "Drive", 9, 0, 48, 0.1, "dB"),
        pick("character", "Character", "soft", (("soft", "Soft"), ("warm", "Warm"), ("hard", "Hard"))),
        num("tone", "Tone", 14000, 500, 20000, 10, "Hz"),
        num("output", "Output", 0, -24, 12, 0.1, "dB"),
        num("mix", "Mix", 100, 0, 100, 1, "%"),
    ), make=Saturation, tags=("character", "distortion", "drive"), description="From a little warmth to full distortion",
))


class Width(Processor):
    settle = 0.2

    def reset(self) -> None:
        self.low = Filter(1)

    def process(self, x, p):
        if self.channels != 2:
            return x
        mid, side = (x[:, :1] + x[:, 1:]) / 2, (x[:, :1] - x[:, 1:]) / 2
        if p["mono_below"] > 20:
            side = self.low(side, np.array([biquad("low_cut", self.rate, p["mono_below"])]))
        side = side * np.float32(p["width"] / 100)
        return np.concatenate([mid + side, mid - side], 1)


register(EffectDef(
    "audio.width", "Stereo width", "audio", (
        num("width", "Width", 130, 0, 200, 1, "%", tip="0 is mono, 100 leaves it as it is"),
        num("mono_below", "Mono below", 20, 20, 500, 1, "Hz", tip="Keeps the low end in the middle. 20 Hz turns it off"),
    ), make=Width, tags=("space", "stereo", "mono"), description="Narrows or spreads the stereo picture",
))


class Trim(Processor):
    settle = tail = 0.0

    def process(self, x, p):
        g = np.full(self.channels, from_db(p["gain"]), np.float32)
        if p["invert_left"]:
            g[0] *= -1
        if p["invert_right"]:
            g[-1] *= -1
        x = x * g
        return np.repeat(x.mean(1, keepdims=True), self.channels, 1) if p["mono"] else x


register(EffectDef(
    "audio.trim", "Gain and polarity", "audio", (
        num("gain", "Gain", 0, -60, 36, 0.1, "dB"),
        flag("invert_left", "Turn the left polarity round", False),
        flag("invert_right", "Turn the right polarity round", False),
        flag("mono", "Make mono", False),
    ), make=Trim, tags=("level", "phase", "mono"), description="Level, polarity and mono",
))


class Telephone(Processor):
    settle = 0.1

    def reset(self) -> None:
        self.band = Filter(self.channels)

    def process(self, x, p):
        a = np.repeat(x.mean(1, keepdims=True), self.channels, 1)
        sos = cut("low_cut", self.rate, p["low"], 48) + cut("high_cut", self.rate, p["high"], 48) + [biquad("bell", self.rate, 1800, 5, 1.2)]
        y = self.band(a, np.array(sos))
        d = 1 + p["grit"] / 100 * 12
        return _mixed(x, (np.tanh(y * d) / d**0.75).astype(np.float32), p["mix"])


register(EffectDef(
    "audio.telephone", "Telephone", "audio", (
        num("low", "From", 350, 100, 1000, 1, "Hz"),
        num("high", "To", 3300, 1500, 8000, 1, "Hz"),
        num("grit", "Grit", 20, 0, 100, 1, "%"),
        num("mix", "Mix", 100, 0, 100, 1, "%"),
    ), make=Telephone, tags=("character", "voice", "radio"), description="A voice down a phone line or on a small radio",
))


# ---------------------------------------------------------------- repair


class DeHum(Processor):
    settle = 1.0

    def reset(self) -> None:
        self.comb = Filter(self.channels)

    def process(self, x, p):
        base = float(p["mains"]) + p["fine"]
        n = int(p["harmonics"])
        # Every notch is about as wide in Hz, so what lies between the overtones stays.
        a = 10 ** (-p["depth"] / 40)
        sos = [biquad("bell", self.rate, f, -p["depth"], f / (a * (3.0 + 0.4 * k)))
               for k in range(1, n + 1) if (f := base * k) < self.rate * 0.45]
        return self.comb(x, np.array(sos))


register(EffectDef(
    "audio.dehum", "Remove hum", "audio", (
        pick("mains", "Mains", "50", (("50", "50 Hz"), ("60", "60 Hz"))),
        num("fine", "Fine tune", 0, -2, 2, 0.01, "Hz"),
        ParamDef("harmonics", "Overtones", "int", 8, 1, 20, 1, animatable=False),
        num("depth", "Depth", 36, 0, 60, 0.5, "dB"),
    ), make=DeHum, tags=("repair", "mains", "buzz"), description="Takes out mains hum and its overtones",
))

PROFILE_BANDS = 64


def _band_centres() -> np.ndarray:
    return np.geomspace(40, 20000, PROFILE_BANDS)


def noise_profile(sound: np.ndarray, rate: int) -> tuple[float, ...]:
    """What the noise sounds like, from a stretch that holds nothing else. For the "profile" param."""
    n = NoiseReduction.size(rate)
    x = sound if sound.ndim == 2 else sound[:, None]
    if len(x) < n:
        x = np.pad(x, ((0, n - len(x)), (0, 0)))
    win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n))
    fr = np.lib.stride_tricks.sliding_window_view(x, n, axis=0)[:: n // 2] * win
    power = (np.abs(rfft(fr, axis=2)) ** 2).mean((0, 1))
    f = np.fft.rfftfreq(n, 1 / rate)
    c = _band_centres()
    edge = np.concatenate([[0], np.sqrt(c[1:] * c[:-1]), [rate]])
    out, last = [], -120.0
    for lo, hi in zip(edge[:-1], edge[1:], strict=True):
        m = (f >= lo) & (f < hi)
        if m.any():
            last = float(10 * np.log10(power[m].mean() + 1e-12))
        out.append(round(last, 2))
    return tuple(out)


class NoiseReduction(Processor):
    """Turns down each narrow band while it holds no more than the noise does."""

    settle, tail = 2.0, 0.1

    @staticmethod
    def size(rate: int) -> int:
        return 2048 if rate <= 50000 else 4096

    def __init__(self, rate: int, channels: int = 2):
        self.n = self.latency = self.size(rate)
        self.hop = self.n // 4
        k = np.arange(self.n)
        self.win = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * k / self.n))
        self.freqs = np.fft.rfftfreq(self.n, 1 / rate)
        super().__init__(rate, channels)

    def reset(self) -> None:
        self.inp = np.zeros((self.n - self.hop, self.channels), np.float32)
        self.ola = np.zeros((self.n, self.channels))
        self.out = np.zeros((self.hop, self.channels), np.float32)
        self.power = self.noise = self.gain = None
        self.reduction = 0.0

    @staticmethod
    @lru_cache(maxsize=8)
    def _shape(profile: tuple, n: int, rate: int) -> np.ndarray:
        f = np.fft.rfftfreq(n, 1 / rate)
        return 10 ** (np.interp(np.log(np.maximum(f, 1)), np.log(_band_centres()), profile) / 10)

    def process(self, x, p):
        self.inp = np.concatenate([self.inp, x])
        count = max(0, (len(self.inp) - self.n) // self.hop + 1)
        if count:
            fr = np.stack([self.inp[i * self.hop : i * self.hop + self.n] for i in range(count)]) * self.win[None, :, None]
            self.inp = self.inp[count * self.hop :].copy()
            spec = rfft(fr, axis=1)
            power = (spec.real**2 + spec.imag**2).mean(2)
            floor = 10 ** (-p["amount"] / 20)
            learned = tuple(p["profile"]) if p["mode"] == "learned" and p["profile"] else None
            over = 10 ** (p["sensitivity"] / 10)
            a = np.exp(-self.hop / (0.06 * self.rate))
            fall = np.exp(-self.hop / (p["smooth"] / 1000 * self.rate))
            rise = 10 ** (0.4 * self.hop / self.rate)  # the noise estimate may climb 4 dB a second
            gains = np.empty_like(power)
            for i in range(count):
                now = power[i]
                wide = np.convolve(now, _BLUR, "same")
                self.power = wide if self.power is None else a * self.power + (1 - a) * wide
                if learned is not None:
                    noise = self._shape(learned, self.n, self.rate) * 1.4
                else:
                    self.noise = self.power.copy() if self.noise is None else np.minimum(self.power, self.noise * rise + 1e-14)
                    noise = self.noise * 2.2  # the lowest level seen lies below the average of the noise
                snr = np.maximum(wide, self.power) / (noise * over + 1e-14)
                g = np.clip((snr - 1) / 1.5, 0, 1) ** 0.5
                g = floor + (1 - floor) * np.convolve(g, _BLUR, "same")
                self.gain = g if self.gain is None else np.maximum(g, self.gain * fall)
                gains[i] = self.gain
            self.reduction = float(-20 * np.log10(max(gains[-1].mean(), 1e-6)))
            y = irfft(spec * gains[:, :, None], self.n, axis=1) * self.win[None, :, None] * 0.5
            done = []
            for i in range(count):
                self.ola += y[i]
                done.append(self.ola[: self.hop].astype(np.float32))
                self.ola = np.concatenate([self.ola[self.hop :], np.zeros((self.hop, self.channels))])
            self.out = np.concatenate([self.out, *done])
        res, self.out = self.out[: len(x)], self.out[len(x) :]
        return res


_BLUR = np.array([1.0, 3.0, 4.0, 3.0, 1.0]) / 12

register(EffectDef(
    "audio.denoise", "Noise reduction", "audio", (
        pick("mode", "Noise", "adaptive", (("adaptive", "Follow it by itself"), ("learned", "Use the learned noise"))),
        num("amount", "Reduce by", 14, 0, 40, 0.1, "dB"),
        num("sensitivity", "Sensitivity", 3, -6, 18, 0.1, "dB", tip="Higher takes more for noise"),
        num("smooth", "Smoothing", 80, 10, 500, 1, "ms", tip="Longer sounds calmer, shorter keeps gaps cleaner"),
        ParamDef("profile", "Learned noise", "data", (), animatable=False),
    ), make=NoiseReduction, tags=("repair", "hiss", "voice", "wind"), description="Lowers steady noise such as hiss, fans and traffic",
))


class VoiceClarity(Processor):
    """Low cut, a dip where rooms sound boxy, a lift where words are understood, then even levels."""

    settle = 1.0

    def __init__(self, rate: int, channels: int = 2):
        self.comp, self.ess = Compressor(rate, channels), DeEsser(rate, channels)
        self.latency = self.ess.latency
        super().__init__(rate, channels)

    def reset(self) -> None:
        self.eq = Filter(self.channels)
        self.comp.reset()
        self.ess.reset()
        self.reduction, self.level = 0.0, -120.0

    def process(self, x, p):
        a = p["amount"] / 100
        r = self.rate
        sos = cut("low_cut", r, 80, 24) + [
            biquad("bell", r, 280, -4.0 * a * p["body"] / 50, 1.0), biquad("bell", r, 3800, 5.0 * a * p["presence"] / 50, 0.8),
            biquad("high_shelf", r, 10000, 3.0 * a * p["presence"] / 50, 0.7),
        ]
        y = self.eq(x, np.array(sos))
        y = self.ess.process(y, {"freq": 5800, "threshold": -28, "range": 10 * a, "listen": False})
        y = self.comp.process(y, {"threshold": -24, "ratio": 1 + 2.2 * a, "knee": 10, "attack": 8, "release": 140,
                                  "makeup": 4.5 * a, "mix": 100, "link": True})
        self.reduction, self.level = self.comp.reduction, self.comp.level
        return y


register(EffectDef(
    "audio.voice", "Voice clarity", "audio", (
        num("amount", "Amount", 60, 0, 100, 1, "%"),
        num("body", "Clear the low middle", 50, 0, 100, 1, "%"),
        num("presence", "Presence", 50, 0, 100, 1, "%"),
    ), make=VoiceClarity, tags=("voice", "speech", "dialogue"), description="Makes speech clear and even in one step",
))


# ---------------------------------------------------------------- crossfade and generators


def _dissolve(a, b, p, ctx):
    t = ctx.progress
    return a * (1 - t) + b * t


register(EffectDef(
    "audio.crossfade", "Sound crossfade", "transition", (
        pick("shape", "Shape", "equal_power", (("equal_power", "Equal power"), ("equal_gain", "Equal gain"), ("smooth", "Smooth")),
             tip="Equal power for different sounds, equal gain for two parts of the same one"),
    ), cpu=_dissolve, tags=("audio", "sound", "fade"), description="Blends the sound of two clips",
))


class Tone:
    def __init__(self, rate: int, channels: int = 2):
        self.rate, self.channels = rate, channels

    def render(self, start: int, n: int, p) -> np.ndarray:
        t = np.arange(start, start + n)
        cycles = (t * float(p["freq"]) / self.rate) % 1.0
        y = np.sin(2 * np.pi * cycles)
        if p["wave"] == "square":  # band limited: the odd harmonics that fit
            top = max(1, int(self.rate * 0.45 / max(p["freq"], 1)))
            y = sum(np.sin(2 * np.pi * k * cycles) / k for k in range(1, min(top, 63) + 1, 2)) * 4 / np.pi
        return np.repeat((y * from_db(p["level"])).astype(np.float32)[:, None], self.channels, 1)


@lru_cache(maxsize=4)
def _noise_loop(rate: int, pink: bool) -> np.ndarray:
    n = 1 << 19
    rng = np.random.default_rng(7 if pink else 11)
    spec = rng.normal(size=(n // 2 + 1, 2)) + 1j * rng.normal(size=(n // 2 + 1, 2))
    f = np.maximum(np.arange(n // 2 + 1), 1)[:, None] * rate / n
    spec *= (f >= 15) * (1 / np.sqrt(f) if pink else 1.0)
    y = irfft(spec, n, axis=0)
    return (y / np.sqrt((y**2).mean())).astype(np.float32)


class Noise:
    def __init__(self, rate: int, channels: int = 2):
        self.rate, self.channels = rate, channels

    def render(self, start: int, n: int, p) -> np.ndarray:
        loop = _noise_loop(self.rate, p["color"] == "pink")
        x = loop[np.arange(start, start + n) % len(loop)]
        if not p["stereo"]:
            x = np.repeat(x[:, :1], 2, 1)
        return x[:, : self.channels] * np.float32(from_db(p["level"]))


register(EffectDef(
    "audio.tone", "Test tone", "audio_generator", (
        num("freq", "Frequency", 1000, 20, 20000, 1, "Hz", animatable=False), num("level", "Level", -20, -80, 0, 0.1, "dB", animatable=False),
        pick("wave", "Wave", "sine", (("sine", "Sine"), ("square", "Square"))),
    ), make=Tone, tags=("tone", "beep", "calibration"), description="A steady tone, for line-up or beeps",
))
register(EffectDef(
    "audio.noise", "Noise", "audio_generator", (
        pick("color", "Kind", "pink", (("pink", "Pink"), ("white", "White"))),
        num("level", "Level", -40, -80, 0, 0.1, "dB", animatable=False), flag("stereo", "Stereo", True),
    ), make=Noise, tags=("noise", "room tone"), description="Pink or white noise, for tests or to fill silence",
))
