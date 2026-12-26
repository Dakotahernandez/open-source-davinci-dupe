"""Our own stroke lettering for burn-ins and watermarks. It needs no font files and no window system,
looks the same on every computer and stays sharp at any size.

Each letter is a few pen strokes on a grid 8 wide, with capitals from 0 at the top to 12 at the baseline.
A stroke is pairs of x and y in base 36. Bends are rounded unless the stroke starts with "-".
"""

from __future__ import annotations

import math
import unicodedata
from functools import lru_cache

import numpy as np

_STROKES = {
    "0": "40808c0c0040 -3953", "1": "-1340 404c 1c7c", "2": "020080850c8c", "3": "0200808636 46868c0c0a", "4": "-600989 646c", "5": "-800005 05858c0c0a",
    "6": "8280000c8c8606", "7": "-00803c", "8": "408086060040 46868c0c0646", "9": "860600808c0c0a",
    "A": "-0c408c -1878", "B": "-000c 00707606 06868c0c", "C": "8280000c8c8a", "D": "-000c 00808c0c", "E": "-80000c8c 0666", "F": "-80000c 0666",
    "G": "8280000c8c8646", "H": "000c 808c 0686", "I": "404c 1070 1c7c", "J": "808c0c09", "K": "000c -8007 -348c", "L": "-000c8c", "M": "-0c0047808c",
    "N": "-0c008c80", "O": "40808c0c0040", "P": "-000c 00808707", "Q": "40808c0c0040 -598d", "R": "-000c 00808707 -478c", "S": "82800006868c0c0a",
    "T": "0080 404c", "U": "000c8c80", "V": "-004c80", "W": "-002c446c80", "X": "-008c -800c", "Y": "-004680 464c", "Z": "-00800c8c",
    "a": "04747c 78080c7c", "b": "000c 04747c0c", "c": "75740 40c7c7b".replace(" ", ""), "d": "707c 74040c7c", "e": "7c0c04747808", "f": "70404c 1474", "g": "74040c7c 747g0g",
    "h": "000c 04747c", "i": "14444c 1c7c 4040", "j": "24646g1g 6060", "k": "000c -7409 -377c", "l": "10404c7c", "m": "0c04848c 444c", "n": "0c04747c",
    "o": "34747c0c0434", "p": "040g 04747c0c", "q": "747g 74040c7c", "r": "1c14 147476", "s": "740408787c0c", "t": "303c7c 0474", "u": "040c7c74",
    "v": "-043c74", "w": "-042c456c84", "x": "-047c -740c", "y": "-043c -741g", "z": "-04740c7c",
    ".": "4b4c", ":": "4445 4b4c", ",": "4c3e", ";": "4445 4c3e", "!": "4048 4b4c", "?": "020080844748 4b4c", "-": "1777", "_": "0d8d", "+": "1777 444a",
    "=": "1575 1979", "/": "-801c", "\\": "-007c", "(": "6033396c", ")": "2053592c", "[": "-60303c6c", "]": "-20505c2c", "{": "60404526474c6c",
    "}": "20404566474c2c", "<": "-72177c", ">": "-12771c", "*": "4349 -1478 -7418", "#": "-202c -606c 0484 0888", "$": "82800006868c0c0a 404c",
    "%": "-800c 0020230300 69898c6c69", "&": "8c23205053070c5c88", "@": "8c0c008089494484", "^": "-144074", "~": "18365876", '"': "2023 6063", "'": "4043",
    "`": "3052", "|": "404d", "\u00a9": "305083895c3c090330 65353868", "\u00b0": "2050532320", "\u00b7": "4747", "\u2013": "0888", "\u2022": "3656583836 3757",
}
ADVANCE = 11 / 12  # of the capital height


def _rounded(pts: list[tuple[float, float]], bend: float = 3.0) -> list[tuple[float, float]]:
    closed = len(pts) > 3 and pts[0] == pts[-1]
    if len(pts) < 3:
        return pts
    ring = pts[:-1] if closed else pts
    out: list[tuple[float, float]] = []
    n = len(ring)
    for i, c in enumerate(ring):
        if not closed and i in (0, n - 1):
            out.append(c)
            continue
        a, b = ring[i - 1], ring[(i + 1) % n]
        la, lb = math.dist(a, c), math.dist(b, c)
        r = min(bend, la / 2, lb / 2)
        p = (c[0] + (a[0] - c[0]) * r / la, c[1] + (a[1] - c[1]) * r / la)
        q = (c[0] + (b[0] - c[0]) * r / lb, c[1] + (b[1] - c[1]) * r / lb)
        for k in range(6):
            t = k / 5
            out.append(tuple((1 - t) ** 2 * p[j] + 2 * t * (1 - t) * (c[j] * 0.92 + (p[j] + q[j]) * 0.04) + t * t * q[j] for j in (0, 1)))
    if closed:
        out.append(out[0])
    return out


@lru_cache(256)
def _lines(ch: str) -> np.ndarray:
    """(n, 4) line pieces of one letter on the grid."""
    code = _STROKES.get(ch)
    if code is None:  # an accent we lack: the plain letter, then an open box
        plain = unicodedata.normalize("NFKD", ch)[:1]
        code = _STROKES.get(plain) or _STROKES.get(plain.upper()) or "-00808c0c00"
    segs = []
    for stroke in code.split():
        sharp = stroke[0] == "-" and len(stroke) % 2 == 1
        s = stroke[1:] if sharp else stroke
        pts = [(float(int(s[i], 36)), float(int(s[i + 1], 36))) for i in range(0, len(s), 2)]
        pts = pts if sharp else _rounded(pts)
        segs += [(*a, *b) for a, b in zip(pts[:-1], pts[1:], strict=True)]
    return np.array(segs, np.float32).reshape(-1, 4)


@lru_cache(2048)
def _tile(ch: str, unit: float, weight: float) -> np.ndarray:
    """Coverage of one letter in a cell 11 units wide and 19 high, with the capital top at 1.5."""
    w, h = math.ceil(11 * unit), math.ceil(19 * unit)
    if ch.isspace():
        return np.zeros((h, w), np.float32)
    x = ((np.arange(w) + 0.5) / unit - 1.5)[None, :, None]
    y = ((np.arange(h) + 0.5) / unit - 1.5)[:, None, None]
    s = _lines(ch)
    ax, ay, dx, dy = s[:, 0], s[:, 1], s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / np.maximum(dx * dx + dy * dy, 1e-6), 0, 1)
    d = np.sqrt((x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2).min(-1)
    return np.clip((weight / 2 - d) * unit + 0.5, 0, 1).astype(np.float32)


@lru_cache(64)
def text_mask(text: str, height: float, weight: float = 1.6) -> np.ndarray:
    """0..1 coverage of ``text`` with capitals ``height`` pixels tall. Lines are split at line breaks and centred."""
    unit = max(height, 3.0) / 12
    lines = text.split("\n") or [""]
    cell_w, cell_h = 11 * unit, 19 * unit
    out = np.zeros((math.ceil(cell_h * len(lines)) + 1, max(1, math.ceil(cell_w * max(len(s) for s in lines)) + 1)), np.float32)
    for row, line in enumerate(lines):
        left = (out.shape[1] - 1 - cell_w * len(line)) / 2
        for i, ch in enumerate(line):
            t = _tile(ch, unit, weight)
            y, x = round(row * cell_h), max(0, round(left + i * cell_w))
            part = out[y : y + t.shape[0], x : x + t.shape[1]]
            np.maximum(part, t[: part.shape[0], : part.shape[1]], out=part)
    out.setflags(write=False)
    return out
