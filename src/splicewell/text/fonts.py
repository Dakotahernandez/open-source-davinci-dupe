"""Font families: what is installed, and what to use when a project names one that is not.

Three names always work and follow the computer: "Sans", "Serif" and "Mono". They are the
defaults, so a project opened on another machine still looks close to the same.
"""

from __future__ import annotations

import os
import sys
import threading
from functools import lru_cache

from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QFont, QFontDatabase, QGuiApplication

GENERIC = {
    "Sans": ("Inter", "Helvetica Neue", "Segoe UI", "Roboto", "Noto Sans", "Ubuntu", "Cantarell", "Liberation Sans",
             "Arial", "DejaVu Sans"),
    "Serif": ("Charter", "Bitstream Charter", "Iowan Old Style", "Georgia", "Source Serif 4", "Noto Serif", "Cambria",
              "Liberation Serif", "Times New Roman", "DejaVu Serif"),
    "Mono": ("SF Mono", "Menlo", "Cascadia Mono", "Consolas", "JetBrains Mono", "Noto Sans Mono", "Liberation Mono",
             "DejaVu Sans Mono", "Courier New"),
}
WEIGHTS = (("300", "Light"), ("400", "Regular"), ("500", "Medium"), ("600", "Semibold"), ("700", "Bold"),
           ("800", "Extra bold"), ("900", "Black"))
# A family with one of these endings is one weight of a bigger family that is listed as well.
_WEIGHT_WORDS = (" Thin", " ExtraLight", " Extra Light", " Light", " Medium", " SemiBold", " Semibold", " ExtraBold",
                 " Extra Bold", " Black")
_app = None


def ready() -> bool:
    """True when text can be drawn. Qt needs an application object, so make one if we may.

    A script or a headless export has none. It can only be made on the main thread. Elsewhere
    the caller gets False and draws nothing, where Qt itself would end the program.
    """
    global _app
    if QGuiApplication.instance() is not None:
        return True
    if QCoreApplication.instance() is not None or threading.current_thread() is not threading.main_thread():
        return False
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    _app = QApplication([sys.argv[0] if sys.argv else "splicewell"])
    return True


@lru_cache(maxsize=1)
def _installed() -> tuple[tuple[str, ...], dict[str, str]]:
    names = [n for n in QFontDatabase.families() if not n.startswith((".", "@"))]
    return tuple(names), {n.casefold(): n for n in names}


def families() -> list[str]:
    """Names for a font menu: the three that always work, then what is installed, weights left out."""
    if not ready():
        return list(GENERIC)
    names, index = _installed()
    out = []
    for n in names:
        base = next((n[: -len(w)] for w in _WEIGHT_WORDS if n.endswith(w)), None)
        if n in GENERIC or n in ("Monospace", "Sans Serif") or (base and base.casefold() in index):
            continue
        out.append(n)
    return list(GENERIC) + sorted(out, key=str.casefold)


@lru_cache(maxsize=256)
def resolve_family(name: str) -> str:
    """The installed family to draw ``name`` with. Never fails."""
    if not ready():
        return name
    _, index = _installed()
    if name not in GENERIC and name.casefold() in index:
        return index[name.casefold()]
    low = name.casefold()
    kind = name if name in GENERIC else "Mono" if "mono" in low or "code" in low or "courier" in low else (
        "Serif" if "serif" in low and "sans" not in low else "Sans")
    return next((index[f.casefold()] for f in GENERIC[kind] if f.casefold() in index), QFont().defaultFamily())


def is_missing(name: str) -> bool:
    """True when a project asks for a family this computer does not have."""
    return bool(name) and name not in GENERIC and ready() and name.casefold() not in _installed()[1]


def make_font(family: str, px: int, weight: int = 400, italic: bool = False, tracking: float = 0.0) -> QFont:
    """``tracking`` is in thousandths of the size, the way type is usually spaced."""
    f = QFont(resolve_family(family))
    f.setPixelSize(max(1, px))
    f.setWeight(QFont.Weight(min(max(int(weight), 100), 900) // 100 * 100))
    f.setItalic(bool(italic))
    f.setHintingPreference(QFont.PreferNoHinting)
    f.setStyleStrategy(QFont.PreferAntialias)
    if tracking:
        f.setLetterSpacing(QFont.AbsoluteSpacing, tracking * px / 1000)
    return f


__all__ = ["GENERIC", "WEIGHTS", "families", "is_missing", "make_font", "ready", "resolve_family"]
