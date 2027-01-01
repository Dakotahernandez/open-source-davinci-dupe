"""Timecode text for frame numbers, at any rate, with and without drop frame.

Drop frame skips the first two frame *labels* (four at 59.94) of every minute that is not a multiple
of ten, so that the label keeps up with the clock at 29.97 and 59.94. No picture is ever dropped.
Drop-frame text has a semicolon before the frames.
"""

from __future__ import annotations

import re
from fractions import Fraction

COMMON_RATES: tuple[tuple[str, Fraction], ...] = (
    ("23.976", Fraction(24000, 1001)), ("24", Fraction(24)), ("25", Fraction(25)), ("29.97", Fraction(30000, 1001)),
    ("30", Fraction(30)), ("47.952", Fraction(48000, 1001)), ("48", Fraction(48)), ("50", Fraction(50)),
    ("59.94", Fraction(60000, 1001)), ("60", Fraction(60)), ("100", Fraction(100)), ("119.88", Fraction(120000, 1001)),
    ("120", Fraction(120)),
)


def exact_fps(value) -> Fraction:
    """The true rate behind a rounded one: 23.976 or "29.97" give 24000/1001 and 30000/1001."""
    f = Fraction(value) if not isinstance(value, float) else Fraction(value).limit_denominator(100000)
    for _, r in COMMON_RATES:
        if abs(f - r) < Fraction(3, 1000):
            return r
    return f


def nominal(fps) -> int:
    """The whole number of frame labels in a second: 24 for 23.976."""
    return max(1, round(Fraction(fps)))


def can_drop(fps) -> bool:
    """Drop frame exists only for 29.97 and its multiples."""
    f = Fraction(fps)
    return f.denominator != 1 and nominal(f) % 30 == 0


def _dropped(fps) -> int:
    return nominal(fps) // 15  # 2 at 29.97, 4 at 59.94, 8 at 119.88


def format_tc(frame: int, fps, drop: bool = False) -> str:
    """``HH:MM:SS:FF``, or ``HH:MM:SS;FF`` in drop frame. Negative frames get a minus sign."""
    n = nominal(fps)
    drop = drop and can_drop(fps)
    frame = int(frame)
    sign, f = ("-", -frame) if frame < 0 else ("", frame)
    if drop:
        d = _dropped(fps)
        minute = n * 60 - d
        ten = minute * 10 + d
        tens, rest = divmod(f, ten)
        # The first minute of every ten keeps all its labels.
        f += d * 9 * tens + (d * ((rest - d) // minute) if rest >= d else 0)
    s, ff = divmod(f, n)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    width = 3 if n > 100 else 2
    return f"{sign}{h:02d}:{m:02d}:{s:02d}{';' if drop else ':'}{ff:0{width}d}"


_TC = re.compile(r"^([+-]?)(\d+)(?:[:;.,](\d+))?(?:[:;.,](\d+))?(?:[:;.,](\d+))?$")


def parse_tc(text: str, fps, drop: bool = False) -> int:
    """Frames from timecode text. The inverse of ``format_tc``.

    Short forms work the way they do in an editor's timecode box: ``1:12`` is one second and twelve
    frames, and ``1234`` typed with no separators is 12 seconds and 34 frames. A semicolon or a full
    stop before the frames asks for drop frame, where the rate has it. Labels that drop frame skips
    count as the next one that exists. Raises ValueError when the text is not a timecode.
    """
    t = text.strip().replace(" ", "")
    m = _TC.match(t)
    if not m:
        raise ValueError(f"Not a timecode: {text!r}")
    parts = [int(p) for p in m.groups()[1:] if p is not None]
    n = nominal(fps)
    if len(parts) == 1:
        d = m.group(2).zfill(8)
        parts = [int(d[:-6]), int(d[-6:-4]), int(d[-4:-2]), int(d[-2:])]
    elif parts[-1] >= n or any(p > 59 for p in parts[1:-1]) or len(parts) > 4:
        raise ValueError(f"Not a timecode at this frame rate: {text!r}")
    h, mi, s, f = [0] * (4 - len(parts)) + parts
    s += (h * 60 + mi) * 60
    s, f = s + f // n, f % n
    frame = s * n + f
    drop = (drop or bool(re.search(r"[;.]\d+$", t))) and can_drop(fps)
    if drop:
        d = _dropped(fps)
        minutes = s // 60
        if s % 60 == 0 and f < d and minutes % 10:
            frame += d - f
        frame -= d * (minutes - minutes // 10)
    return -frame if m.group(1) == "-" else frame


def frames_to_seconds(frame: int, fps) -> Fraction:
    return Fraction(frame) / Fraction(fps)


def seconds_to_frames(seconds, fps) -> int:
    """The frame showing at ``seconds``."""
    x = Fraction(seconds).limit_denominator(10**9) * Fraction(fps)
    return (x + Fraction(1, 1000)).__floor__()


def format_clock(seconds, millis: str = ".") -> str:
    """``HH:MM:SS.mmm``, with ``millis`` as the mark before the thousandths."""
    ms = round(Fraction(seconds) * 1000)
    sign, ms = ("-", -ms) if ms < 0 else ("", ms)
    s, ms = divmod(ms, 1000)
    return f"{sign}{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}{millis}{ms:03d}"


def rate_label(fps) -> str:
    f = Fraction(fps)
    return next((name for name, r in COMMON_RATES if r == f), f"{float(f):.3f}".rstrip("0").rstrip("."))
