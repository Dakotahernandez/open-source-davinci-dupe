"""Lines, words and glyph outlines.

Text is laid out once at a fixed size of ``REF`` pixels and scaled when it is drawn. A half-size
preview therefore breaks lines at the same words as the export, and an animated size grows evenly
in place of jumping from one hinted size to the next.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QFont,
    QFontMetricsF,
    QPainterPath,
    QRawFont,
    QTextLayout,
    QTextLine,
    QTextOption,
)

from .fonts import make_font

REF = 100


@dataclass(slots=True)
class Glyph:
    x: float
    y: float  # baseline, from the block's first baseline
    advance: float
    path: QPainterPath | None  # outline at the glyph's own origin
    cluster: tuple[str, QFont] | None  # for glyphs without an outline, such as colour emoji: Qt draws the text itself
    line: int
    word: int
    char: int  # position in reading order


@dataclass(slots=True)
class Line:
    y: float
    width: float
    text: str
    glyphs: list[Glyph] = field(default_factory=list)
    path: QPainterPath = field(default_factory=QPainterPath)  # every outline of the line, joined
    pictures: list[Glyph] = field(default_factory=list)


@dataclass(slots=True)
class Block:
    """All sizes are for a font of ``REF`` pixels: multiply by ``size / REF``."""

    lines: list[Line]
    width: float  # of the widest line
    cap: float  # height of a capital letter
    ascent: float
    descent: float
    leading: float  # baseline to baseline
    words: int
    chars: int

    @property
    def height(self) -> float:
        """From the top of the capitals on the first line to the last baseline."""
        return self.cap + self.leading * max(len(self.lines) - 1, 0)


_colour: dict[str, bool] = {}
_local = threading.local()  # Qt's glyph objects belong to the thread that made them


def layout(text: str, family: str = "Sans", weight: int = 400, italic: bool = False, tracking: float = 0.0,
           leading: float = 1.2, wrap: float = 0.0) -> Block:
    """``wrap`` is the width to break at, in units of the font size (0 is no wrapping)."""
    cache = getattr(_local, "cache", None)
    if cache is None:
        cache = _local.cache = OrderedDict()
    key = (text, family, int(weight), bool(italic), round(tracking, 3), round(leading, 4), round(wrap, 4))
    hit = cache.get(key)
    if hit is None:
        hit = cache[key] = _layout(*key)
        if len(cache) > 128:
            cache.popitem(last=False)
    else:
        cache.move_to_end(key)
    return hit


def _layout(text, family, weight, italic, tracking, leading, wrap) -> Block:
    font = make_font(family, REF, weight, italic, tracking)
    fm = QFontMetricsF(font)
    option = QTextOption()
    option.setTextDirection(Qt.LayoutDirectionAuto)
    option.setAlignment(Qt.AlignLeft | Qt.AlignAbsolute)
    option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere if wrap > 0 else QTextOption.NoWrap)
    lines: list[Line] = []
    words = chars = 0
    trail = tracking * REF / 1000  # the space after the last letter is not part of the look
    # Characters Qt cannot place, such as half of a surrogate pair, become the usual mark for it.
    text = text.encode("utf-16", "replace").decode("utf-16", "replace").replace("\r\n", "\n").replace("\t", "    ").replace("\0", "")
    for para in text.split("\n"):
        tl = QTextLayout(para, font)
        tl.setTextOption(option)
        tl.beginLayout()
        got = []
        while (ln := tl.createLine()).isValid():
            ln.setLineWidth(max(wrap * REF, 1) if wrap > 0 else 1e7)
            got.append(ln)
        tl.endLayout()
        u16 = para.encode("utf-16-le")
        # Which word and which visible letter each UTF-16 position belongs to.
        word_at, char_at, in_word = [], [], False
        w, c = words - 1, chars - 1
        for ch in para:
            space = ch.isspace()
            if not space:
                if not in_word:
                    w += 1
                if not _joins(ch):
                    c += 1
            in_word = not space
            for _ in range(2 if ord(ch) > 0xFFFF else 1):
                word_at.append(max(w, 0))
                char_at.append(max(c, 0))
        words, chars = w + 1, c + 1
        if not got:
            lines.append(Line(len(lines) * leading * REF, 0.0, ""))
        for i in range(len(got)):
            ln = tl.lineAt(i)
            s, n = ln.textStart(), ln.textLength()
            line = Line(len(lines) * leading * REF, max(ln.naturalTextWidth() - trail, 0.0), u16[s * 2 : (s + n) * 2].decode("utf-16-le", "replace").rstrip())
            line.path.setFillRule(Qt.WindingFill)  # letters that touch must not cut holes in each other
            _glyphs(tl, ln, line, len(lines), word_at, char_at, u16, font)
            lines.append(line)
    return Block(lines, max((ln.width for ln in lines), default=0.0), fm.capHeight() or fm.ascent() * 0.72, fm.ascent(),
                 fm.descent(), leading * REF, max(words, 1), max(chars, 1))


def _has_colour(raw: QRawFont) -> bool:
    """True for an emoji font. Asking one for outlines also spoils the pictures Qt takes from it later."""
    name = raw.familyName()
    if name not in _colour:
        _colour[name] = any(raw.fontTable(t).size() for t in ("CBDT", "sbix", "COLR", "SVG "))
    return _colour[name]


def _joins(ch: str) -> bool:
    """Marks that belong to the letter before them, and the parts that glue an emoji together."""
    import unicodedata

    return unicodedata.combining(ch) != 0 or ch in "\u200d\ufe0f\ufe0e" or 0x1F3FB <= ord(ch) <= 0x1F3FF


def _glyphs(tl: QTextLayout, ln: QTextLine, line: Line, row: int, word_at, char_at, u16, font: QFont) -> None:
    left, base = ln.x(), ln.y() + ln.ascent()
    for run in ln.glyphRuns():
        raw = run.rawFont()
        ids = run.glyphIndexes()
        colour = _has_colour(raw)
        paths: dict[int, QPainterPath] = {}
        for gid, pos, adv in zip(ids, run.positions(), raw.advancesForGlyphIndexes(ids), strict=True):
            x, y = pos.x() - left, pos.y() - base
            at = min(max(ln.xToCursor(pos.x() + max(adv.x(), 1) / 2, QTextLine.CursorOnCharacter), 0), max(len(word_at) - 1, 0))
            if gid not in paths:
                paths[gid] = QPainterPath() if colour else raw.pathForGlyph(gid)
            p = paths[gid]
            g = Glyph(x, line.y + y, adv.x(), p, None, row, word_at[at] if word_at else 0, char_at[at] if char_at else 0)
            if p.isEmpty():
                if u16[at * 2 : at * 2 + 2].decode("utf-16-le", "replace").isspace():
                    continue
                end = max(tl.nextCursorPosition(at), at + 1)
                g.path, g.cluster = None, (u16[at * 2 : end * 2].decode("utf-16-le", "replace"), font)
                line.pictures.append(g)
            else:
                line.path.addPath(p.translated(x, y))
            line.glyphs.append(g)
