"""Our own line icons, as path data on a 20 x 20 grid. Add yours here, sorted by name.

Keep to the look: a 1.5 line with round ends, inside 3..17, whole or half numbers. Fill only small
solid parts such as arrow heads and transport signs.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from .theme import C

log = logging.getLogger(__name__)

# Tiny path language: M x y, L x y, C x1 y1 x2 y2 x y, Z, O cx cy r (circle), R x y w h r (rounded
# box), A cx cy r start sweep (arc in degrees, anticlockwise from 3 o'clock).
# "F" fills what follows and "S" goes back to lines.
ICONS = {
    "add": "M 10 4 L 10 16 M 4 10 L 16 10",
    "align_center": "M 4 5 L 16 5 M 6.5 8.5 L 13.5 8.5 M 4 12 L 16 12 M 6.5 15.5 L 13.5 15.5",
    "align_left": "M 4 5 L 16 5 M 4 8.5 L 11 8.5 M 4 12 L 16 12 M 4 15.5 L 11 15.5",
    "align_right": "M 4 5 L 16 5 M 9 8.5 L 16 8.5 M 4 12 L 16 12 M 9 15.5 L 16 15.5",
    "arrow_down": "M 10 4 L 10 16 M 5 11 L 10 16 L 15 11",
    "arrow_left": "M 16 10 L 4 10 M 9 5 L 4 10 L 9 15",
    "arrow_right": "M 4 10 L 16 10 M 11 5 L 16 10 L 11 15",
    "arrow_up": "M 10 16 L 10 4 M 5 9 L 10 4 L 15 9",
    "audio": "M 3.5 8 L 3.5 12 M 6.75 5.5 L 6.75 14.5 M 10 3.5 L 10 16.5 M 13.25 6.5 L 13.25 13.5 M 16.5 8.5 L 16.5 11.5",
    "back": "M 12 5 L 7 10 L 12 15",
    "bold": "M 6 4 L 6 16 L 11.5 16 C 16 16 16 10 11.5 10 L 6 10 M 6 4 L 10.5 4 C 14.5 4 14.5 10 10.5 10",
    "bookmark": "M 5.5 3.5 L 14.5 3.5 L 14.5 16.5 L 10 13 L 5.5 16.5 Z",
    "check": "M 4 10.5 L 8 14.5 L 16 5.5",
    "chevron_down": "M 5.5 8 L 10 12.5 L 14.5 8",
    "chevron_left": "M 12 5.5 L 7.5 10 L 12 14.5",
    "chevron_right": "M 8 5.5 L 12.5 10 L 8 14.5",
    "chevron_up": "M 5.5 12 L 10 7.5 L 14.5 12",
    "circle": "O 10 10 6.5",
    "clock": "O 10 10 6.5 M 10 6 L 10 10 L 13 12",
    "close": "M 5 5 L 15 15 M 15 5 L 5 15",
    "color_wheel": "O 10 10 6.5 O 10 10 2 M 10 3.5 L 10 8 M 4.4 13.2 L 8.3 11 M 15.6 13.2 L 11.7 11",
    "compound": "R 3.5 6.5 9 10 1 M 7 3.5 L 15.5 3.5 C 16 3.5 16.5 4 16.5 4.5 L 16.5 13",
    "copy": "M 7.5 7.5 L 16 7.5 L 16 16 L 7.5 16 Z M 12.5 4 L 4 4 L 4 12.5",
    "crop": "M 6 3 L 6 14 L 17 14 M 3 6 L 14 6 L 14 17",
    "curve": "M 3.5 16.5 L 3.5 3.5 M 3.5 16.5 L 16.5 16.5 M 3.5 16.5 C 9 16 10 5 16.5 4",
    "cut": "O 5.5 14.5 2 O 14.5 14.5 2 M 6.7 12.9 L 14 3.5 M 13.3 12.9 L 6 3.5",
    "diamond": "M 10 4 L 16 10 L 10 16 L 4 10 Z",
    "diamond_filled": "F M 10 4 L 16 10 L 10 16 L 4 10 Z",
    "download": "M 10 3.5 L 10 12.5 M 6 9 L 10 13 L 14 9 M 4 16.5 L 16 16.5",
    "duplicate": "M 7.5 7.5 L 16 7.5 L 16 16 L 7.5 16 Z M 12.5 4 L 4 4 L 4 12.5 M 11.75 9.75 L 11.75 13.75 M 9.75 11.75 L 13.75 11.75",
    "edit": "M 4 16 L 4.8 12.5 L 13 4.3 L 15.7 7 L 7.5 15.2 Z M 11 6.3 L 13.7 9",
    "effects": "M 10 3 L 11.4 8.6 L 17 10 L 11.4 11.4 L 10 17 L 8.6 11.4 L 3 10 L 8.6 8.6 Z",
    "end": "F M 5 5 L 12 10 L 5 15 Z M 14 5 L 15.5 5 L 15.5 15 L 14 15 Z",
    "export": "M 10 12 L 10 3.5 M 6.5 7 L 10 3.5 L 13.5 7 M 4 10.5 L 4 16.5 L 16 16.5 L 16 10.5",
    "external": "M 8.5 4.5 L 4 4.5 L 4 16 L 15.5 16 L 15.5 11.5 M 11.5 3.5 L 16.5 3.5 L 16.5 8.5 M 16.5 3.5 L 9.5 10.5",
    "eye": "M 2.5 10 C 6 4 14 4 17.5 10 C 14 16 6 16 2.5 10 Z O 10 10 2.4",
    "eye_off": "M 2.5 10 C 6 4 14 4 17.5 10 C 14 16 6 16 2.5 10 Z M 4 16.5 L 16 3.5",
    "eyedropper": "M 4 16 L 5 12.5 L 11.5 6 L 14 8.5 L 7.5 15 Z M 10.5 5 L 15 9.5 M 13 7 L 15.5 4.5",
    "fade": "M 3.5 15.5 L 16.5 15.5 L 16.5 5 Z",
    "file": "M 5 3.5 L 11.5 3.5 L 15 7 L 15 16.5 L 5 16.5 Z M 11 3.5 L 11 7.5 L 15 7.5",
    "film": "R 3 4.5 14 11 1 M 6.5 4.5 L 6.5 15.5 M 13.5 4.5 L 13.5 15.5 M 3 8.2 L 6.5 8.2 M 3 11.8 L 6.5 11.8 M 13.5 8.2 L 17 8.2 M 13.5 11.8 L 17 11.8",
    "filter": "M 3.5 5 L 16.5 5 L 11.75 10.5 L 11.75 15 L 8.25 16.5 L 8.25 10.5 Z",
    "fit": "M 3.5 7 L 3.5 3.5 L 7 3.5 M 13 3.5 L 16.5 3.5 L 16.5 7 M 16.5 13 L 16.5 16.5 L 13 16.5 M 7 16.5 L 3.5 16.5 L 3.5 13",
    "flag": "M 5 17 L 5 3.5 L 15.5 3.5 L 13 7 L 15.5 10.5 L 5 10.5",
    "flip_h": "M 10 3.5 L 10 16.5 M 7.5 6 L 7.5 14 L 3 14 Z M 12.5 6 L 12.5 14 L 17 14 Z",
    "flip_v": "M 3.5 10 L 16.5 10 M 6 7.5 L 14 7.5 L 14 3 Z M 6 12.5 L 14 12.5 L 14 17 Z",
    "folder": "M 3.5 5.5 L 8 5.5 L 9.5 7.5 L 16.5 7.5 L 16.5 15 L 3.5 15 Z",
    "folder_add": "M 3.5 5.5 L 8 5.5 L 9.5 7.5 L 16.5 7.5 L 16.5 15 L 3.5 15 Z M 10 9 L 10 13.5 M 7.75 11.25 L 12.25 11.25",
    "folder_open": "M 3.5 15 L 3.5 5 L 8 5 L 9.5 7 L 15 7 L 15 9 M 3.5 15 L 6 9 L 17.5 9 L 15 15 Z",
    "forward": "M 8 5 L 13 10 L 8 15",
    "freeze": "M 10 3 L 10 17 M 3.9 6.5 L 16.1 13.5 M 16.1 6.5 L 3.9 13.5 M 8 4 L 10 6 L 12 4 M 8 16 L 10 14 L 12 16",
    "fullscreen": "M 11.5 3.5 L 16.5 3.5 L 16.5 8.5 M 16.5 3.5 L 11.5 8.5 M 8.5 16.5 L 3.5 16.5 L 3.5 11.5 M 3.5 16.5 L 8.5 11.5",
    "grade": "O 10 7.5 4 O 7 12.5 4 O 13 12.5 4",
    "grid": "R 3.5 3.5 5 5 0.75 R 11.5 3.5 5 5 0.75 R 3.5 11.5 5 5 0.75 R 11.5 11.5 5 5 0.75",
    "guides": "R 3 4.5 14 11 1 M 7.7 4.5 L 7.7 15.5 M 12.3 4.5 L 12.3 15.5 M 3 8.2 L 17 8.2 M 3 11.8 L 17 11.8",
    "hand": "M 6.5 11 L 6.5 5.5 C 6.5 4 8.5 4 8.5 5.5 L 8.5 9 L 8.5 4.5 C 8.5 3 10.5 3 10.5 4.5 L 10.5 9 L 10.5 5 C 10.5 3.6 12.5 3.6 12.5 5 L 12.5 9.5 L 12.5 6.8 C 12.5 5.5 14.5 5.5 14.5 6.8 L 14.5 12 C 14.5 18.5 7.5 18 5.5 14 L 3.8 10.8 C 3.4 9.6 5 9 5.7 10 Z",
    "headphones": "M 4 13 L 4 10 C 4 2.5 16 2.5 16 10 L 16 13 R 3.5 11.5 3 5 1 R 13.5 11.5 3 5 1",
    "help": "O 10 10 6.5 M 8 8.3 C 8 5.8 12 5.8 12 8.2 C 12 9.8 10 9.8 10 11.3 F O 10 13.4 0.9",
    "history": "M 3.5 4.5 L 3.5 8 L 7 8 M 3.8 7.8 C 5 4.5 8.5 3.3 11.5 4 C 14.5 4.8 16.5 7.3 16.5 10 C 16.5 13.6 13.6 16.5 10 16.5 C 7.4 16.5 5.2 15 4.1 12.8 M 10 6.8 L 10 10.2 L 12.5 11.8",
    "home": "M 3.5 10 L 10 4 L 16.5 10 M 5.5 8.5 L 5.5 16 L 14.5 16 L 14.5 8.5",
    "image": "R 3.5 4 13 12 1 O 7.5 8 1.3 M 3.5 14 L 8 11 L 10.5 13 L 13.5 9.5 L 16.5 12.5",
    "import": "M 10 3.5 L 10 12 M 6.5 8.5 L 10 12 L 13.5 8.5 M 4 10.5 L 4 16.5 L 16 16.5 L 16 10.5",
    "info": "O 10 10 6.5 M 10 9.5 L 10 13.5 F O 10 6.8 0.9",
    "insert": "M 10 3 L 10 10 M 7 7.5 L 10 10.5 L 13 7.5 R 3 13 5 4 0.75 R 12 13 5 4 0.75",
    "invert": "O 10 10 6.5 F M 10 3.5 C 18.5 3.5 18.5 16.5 10 16.5 Z",
    "italic": "M 8.5 4 L 14 4 M 6 16 L 11.5 16 M 11.5 4 L 8.5 16",
    "keyframe": "M 10 4 L 16 10 L 10 16 L 4 10 Z",
    "keyframe_next": "M 3.5 5.5 L 8 10 L 3.5 14.5 M 13 6 L 17 10 L 13 14 L 9 10 Z",
    "keyframe_prev": "M 16.5 5.5 L 12 10 L 16.5 14.5 M 7 6 L 11 10 L 7 14 L 3 10 Z",
    "layers": "M 10 3.5 L 17 7.25 L 10 11 L 3 7.25 Z M 3 10.75 L 10 14.5 L 17 10.75",
    "library": "R 3.5 3.5 13 13 1 M 3.5 7.5 L 16.5 7.5 M 7.5 7.5 L 7.5 16.5",
    "link": "M 8.5 11.5 L 11.5 8.5 M 9.5 6.5 L 11.5 4.5 C 13 3 17 7 15.5 8.5 L 13.5 10.5 M 10.5 13.5 L 8.5 15.5 C 7 17 3 13 4.5 11.5 L 6.5 9.5",
    "list": "M 7.5 5.5 L 16.5 5.5 M 7.5 10 L 16.5 10 M 7.5 14.5 L 16.5 14.5 F O 4.3 5.5 1 O 4.3 10 1 O 4.3 14.5 1",
    "lock": "R 4.5 9 11 7.5 1 M 7 9 L 7 6.5 C 7 2.5 13 2.5 13 6.5 L 13 9",
    "loop": "M 13.5 3 L 16.5 6 L 13.5 9 M 16.5 6 L 6.5 6 C 4.5 6 3.5 7 3.5 9 L 3.5 10 M 6.5 17 L 3.5 14 L 6.5 11 M 3.5 14 L 13.5 14 C 15.5 14 16.5 13 16.5 11 L 16.5 10",
    "magnet": "M 4 3.5 L 7.5 3.5 L 7.5 10 C 7.5 13.3 12.5 13.3 12.5 10 L 12.5 3.5 L 16 3.5 L 16 10 C 16 18 4 18 4 10 Z M 4 7 L 7.5 7 M 12.5 7 L 16 7",
    "mark_in": "M 14 3.5 L 8 3.5 L 8 16.5 L 14 16.5",
    "mark_out": "M 6 3.5 L 12 3.5 L 12 16.5 L 6 16.5",
    "marker": "M 6 3.5 L 14 3.5 L 14 11 L 10 16.5 L 6 11 Z",
    "mask": "R 3.5 3.5 13 13 1 O 10 10 3.5",
    "meter": "M 5 16.5 L 5 8 M 8.3 16.5 L 8.3 4 M 11.7 16.5 L 11.7 6 M 15 16.5 L 15 10.5",
    "mic": "R 7.5 3 5 8.5 2.5 M 4.5 10 C 4.5 16 15.5 16 15.5 10 M 10 14.5 L 10 17",
    "minus": "M 4 10 L 16 10",
    "mixer": "M 5 3.5 L 5 16.5 M 10 3.5 L 10 16.5 M 15 3.5 L 15 16.5 M 3 12 L 7 12 M 8 7 L 12 7 M 13 10 L 17 10",
    "more": "F O 4.8 10 1.5 O 10 10 1.5 O 15.2 10 1.5",
    "mute": "M 3.5 8 L 3.5 12 L 6.5 12 L 10 15.5 L 10 4.5 L 6.5 8 Z M 12.5 8 L 16.5 12 M 16.5 8 L 12.5 12",
    "nodes": "R 3 4 5 4 1 R 12 8 5 4 1 R 3 12 5 4 1 M 8 6 L 10 6 L 10 14 L 8 14 M 10 10 L 12 10",
    "note": "M 7 14.5 L 7 5 L 15.5 3.5 L 15.5 13 M 7 8 L 15.5 6.5 O 5.2 14.5 1.8 O 13.7 13 1.8",
    "overwrite": "M 10 3 L 10 9.5 M 7 7 L 10 10 L 13 7 F R 3 13 14 4 0.75",
    "paste": "M 7.5 5 L 5 5 L 5 16.5 L 15 16.5 L 15 5 L 12.5 5 M 7.5 3.5 L 12.5 3.5 L 12.5 6.5 L 7.5 6.5 Z",
    "pause": "F M 5.5 4.5 L 8.5 4.5 L 8.5 15.5 L 5.5 15.5 Z M 11.5 4.5 L 14.5 4.5 L 14.5 15.5 L 11.5 15.5 Z",
    "pin": "M 7 3.5 L 13 3.5 M 8 3.5 L 8 8.5 L 5.5 11.5 L 14.5 11.5 L 12 8.5 L 12 3.5 M 10 11.5 L 10 17",
    "play": "F M 6 4 L 16 10 L 6 16 Z",
    "play_around": "M 3.5 5 L 3.5 15 M 16.5 5 L 16.5 15 F M 7.5 6 L 13.5 10 L 7.5 14 Z",
    "play_reverse": "F M 14 4 L 4 10 L 14 16 Z",
    "proxy": "R 3 4.5 14 11 1 F R 9.5 9.5 5.5 4 0.5",
    "queue": "M 3.5 5 L 11.5 5 M 3.5 9.5 L 9 9.5 M 3.5 14 L 9 14 F M 11.5 8.5 L 17 12 L 11.5 15.5 Z",
    "razor": "R 3 6 14 8 1.5 M 5.5 10 L 7.5 10 M 12.5 10 L 14.5 10 O 10 10 1.2",
    "record": "F O 10 10 5.5",
    "redo": "M 12.5 3.5 L 16 7 L 12.5 10.5 M 16 7 L 8 7 C 2.5 7 2.5 15.5 8 15.5 L 12 15.5",
    "refresh": "M 16 4 L 16 8 L 12 8 M 15.8 7.8 C 13 2.5 4.5 3.5 3.7 9.5 M 4 16 L 4 12 L 8 12 M 4.2 12.2 C 7 17.5 15.5 16.5 16.3 10.5",
    "reset": "M 5 6 L 5 9.5 L 8.5 9.5 M 5.3 9.3 C 6.5 5.5 11.5 4.3 14.2 7.3 C 17 10.5 15 15.5 10.5 15.8 C 8.5 15.9 7 15 6 13.8",
    "ripple": "M 3.5 4 L 3.5 16 M 16.5 10 L 7 10 M 10.5 6.5 L 7 10 L 10.5 13.5",
    "roll": "M 10 3.5 L 10 16.5 M 7 7 L 4 10 L 7 13 M 13 7 L 16 10 L 13 13",
    "rotate": "M 15.5 3.5 L 15.5 7.5 L 11.5 7.5 M 15.2 7.2 C 13.5 4.3 9.5 3.4 6.5 5.4 C 3.5 7.5 3 11.5 5 14.2 C 7.2 17 11.5 17.2 14.2 14.8 C 15 14 15.6 13 15.9 12",
    "save": "M 4 4 L 13.5 4 L 16 6.5 L 16 16 L 4 16 Z M 7 4 L 7 8 L 12 8 L 12 4 M 6.5 16 L 6.5 11.5 L 13.5 11.5 L 13.5 16",
    "scopes": "M 3 10 L 5.5 10 L 7.5 4.5 L 10.5 15.5 L 13 7.5 L 14.5 10 L 17 10",
    "search": "O 8.8 8.8 5 M 12.5 12.5 L 16.5 16.5",
    "select": "M 5 3.5 L 15.5 9.5 L 10.8 11 L 8.5 15.8 Z",
    "settings": "M 3.5 6 L 9 6 M 13 6 L 16.5 6 O 11 6 2 M 3.5 14 L 7 14 M 11 14 L 16.5 14 O 9 14 2",
    "slide": "R 7 6 6 8 0.75 M 4.5 7.5 L 2.5 10 L 4.5 12.5 M 15.5 7.5 L 17.5 10 L 15.5 12.5",
    "slip": "M 3.5 4.5 L 3.5 15.5 M 16.5 4.5 L 16.5 15.5 M 9 7 L 6 10 L 9 13 M 11 7 L 14 10 L 11 13",
    "solo": "O 10 10 6.5 M 12.3 7.8 C 11.5 6.3 7.8 6.4 7.8 8.4 C 7.8 10.5 12.3 9.4 12.3 11.7 C 12.3 13.7 8.3 13.8 7.5 12",
    "speed": "A 10 11.5 6.5 -20 220 M 10 11.5 L 13.5 7.5",
    "split": "M 10 3 L 10 17 M 7.5 6 L 3.5 6 L 3.5 14 L 7.5 14 M 12.5 6 L 16.5 6 L 16.5 14 L 12.5 14",
    "star": "M 10 3.5 L 12 7.9 L 16.8 8.4 L 13.2 11.6 L 14.2 16.3 L 10 13.9 L 5.8 16.3 L 6.8 11.6 L 3.2 8.4 L 8 7.9 Z",
    "star_filled": "F M 10 3.5 L 12 7.9 L 16.8 8.4 L 13.2 11.6 L 14.2 16.3 L 10 13.9 L 5.8 16.3 L 6.8 11.6 L 3.2 8.4 L 8 7.9 Z",
    "start": "F M 15 5 L 8 10 L 15 15 Z M 4.5 5 L 6 5 L 6 15 L 4.5 15 Z",
    "step_back": "F M 11.5 5.5 L 5 10 L 11.5 14.5 Z S M 14.5 5.5 L 14.5 14.5",
    "step_forward": "F M 8.5 5.5 L 15 10 L 8.5 14.5 Z S M 5.5 5.5 L 5.5 14.5",
    "stop": "F R 5 5 10 10 1",
    "subtitle": "R 3 4.5 14 11 1 M 5.5 12.5 L 10 12.5 M 12 12.5 L 14.5 12.5",
    "sync": "M 4 8 L 16 8 M 13 5 L 16 8 M 16 12 L 4 12 M 7 15 L 4 12",
    "tag": "M 3.5 3.5 L 10 3.5 L 16.5 10 L 10 16.5 L 3.5 10 Z F O 7 7 1.1",
    "timeline": "M 3 6.5 L 12 6.5 M 14 6.5 L 17 6.5 M 3 13.5 L 6 13.5 M 8 13.5 L 17 13.5 M 10 3 L 10 17",
    "title": "M 4.5 6.5 L 4.5 4 L 15.5 4 L 15.5 6.5 M 10 4 L 10 16 M 7.5 16 L 12.5 16",
    "transition": "M 3.5 4.5 L 16.5 15.5 L 16.5 4.5 L 3.5 15.5 Z",
    "trash": "M 4.5 6 L 15.5 6 M 8 6 L 8 4 L 12 4 L 12 6 M 6 6 L 6.7 16 L 13.3 16 L 14 6",
    "trim": "M 8.5 4 L 5 4 L 5 16 L 8.5 16 M 16.5 10 L 9.5 10 M 12.5 7 L 9.5 10 L 12.5 13",
    "underline": "M 6 3.5 L 6 9 C 6 14.5 14 14.5 14 9 L 14 3.5 M 5 16.5 L 15 16.5",
    "undo": "M 7.5 3.5 L 4 7 L 7.5 10.5 M 4 7 L 12 7 C 17.5 7 17.5 15.5 12 15.5 L 8 15.5",
    "unlink": "M 9.5 6.5 L 11.5 4.5 C 13 3 17 7 15.5 8.5 L 13.5 10.5 M 10.5 13.5 L 8.5 15.5 C 7 17 3 13 4.5 11.5 L 6.5 9.5 M 4.5 4.5 L 15.5 15.5",
    "unlock": "R 4.5 9 11 7.5 1 M 7 9 L 7 6.5 C 7 2.5 12.3 2.3 13 5.5",
    "video": "R 3 5.5 10 9 1 M 13 9 L 17 6.5 L 17 13.5 L 13 11",
    "volume": "M 3.5 8 L 3.5 12 L 6.5 12 L 10 15.5 L 10 4.5 L 6.5 8 Z M 12.5 7.5 C 14 9 14 11 12.5 12.5 M 14.8 5.5 C 17.4 8 17.4 12 14.8 14.5",
    "warning": "M 10 3.5 L 17 16 L 3 16 Z M 10 8 L 10 11.5 F O 10 13.8 0.9",
    "zoom": "O 8.8 8.8 5 M 12.5 12.5 L 16.5 16.5 M 6.8 8.8 L 10.8 8.8 M 8.8 6.8 L 8.8 10.8",
    "zoom_in": "O 8.8 8.8 5 M 12.5 12.5 L 16.5 16.5 M 6.8 8.8 L 10.8 8.8 M 8.8 6.8 L 8.8 10.8",
    "zoom_out": "O 8.8 8.8 5 M 12.5 12.5 L 16.5 16.5 M 6.8 8.8 L 10.8 8.8",
}
_COUNT = {"M": 2, "L": 2, "C": 6, "O": 3, "R": 5, "A": 5, "Z": 0, "F": 0, "S": 0}


def _paths(data: str) -> tuple[QPainterPath, QPainterPath]:
    """(lines, solids)"""
    parts = data.split()
    lines, solids = QPainterPath(), QPainterPath()
    p, i = lines, 0
    while i < len(parts):
        op = parts[i]
        n = [float(x) for x in parts[i + 1 : i + 1 + _COUNT[op]]]
        i += 1 + _COUNT[op]
        if op == "F":
            p = solids
        elif op == "S":
            p = lines
        elif op == "M":
            p.moveTo(*n)
        elif op == "L":
            p.lineTo(*n)
        elif op == "C":
            p.cubicTo(*n)
        elif op == "O":
            p.addEllipse(QPointF(n[0], n[1]), n[2], n[2])
        elif op == "R":
            p.addRoundedRect(QRectF(*n[:4]), n[4], n[4])
        elif op == "A":
            box = QRectF(n[0] - n[2], n[1] - n[2], n[2] * 2, n[2] * 2)
            p.arcMoveTo(box, n[3])
            p.arcTo(box, n[3], n[4])
        else:
            p.closeSubpath()
    return lines, solids


@lru_cache(maxsize=1024)
def pixmap(name: str, size: int = 20, colour: str = C["text"], ratio: float = 2.0) -> QPixmap:
    if name not in ICONS:
        log.warning("no icon called %s", name)
    pm = QPixmap(int(size * ratio), int(size * ratio))
    pm.fill(Qt.transparent)
    q = QPainter(pm)
    q.setRenderHint(QPainter.Antialiasing)
    q.setWindow(QRectF(0, 0, 20, 20).toRect())
    lines, solids = _paths(ICONS.get(name, ICONS["circle"]))
    q.strokePath(lines, QPen(QColor(colour), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    q.fillPath(solids, QColor(colour))
    q.end()
    pm.setDevicePixelRatio(ratio)
    return pm


def icon(name: str, size: int = 20) -> QIcon:
    ic = QIcon(pixmap(name, size))
    ic.addPixmap(pixmap(name, size, C["text_faint"]), QIcon.Disabled)
    return ic
