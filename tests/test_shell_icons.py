import importlib
import re
from pathlib import Path

import splicewell
from splicewell.ui import icons


def test_every_icon_draws_inside_the_grid(qtbot):
    for name, data in icons.ICONS.items():
        lines, solids = icons._paths(data)
        box = lines.boundingRect().united(solids.boundingRect())
        assert box.left() >= 1.4 and box.top() >= 1.4 and box.right() <= 18.6 and box.bottom() <= 18.6, name
        assert not icons.pixmap(name).isNull()


def test_icons_the_panels_ask_for_exist():
    root = Path(splicewell.__file__).parent / "ui"
    for f in root.rglob("glyphs.py"):  # panels may add to the shared set
        importlib.import_module("splicewell.ui." + ".".join(f.relative_to(root).with_suffix("").parts))

    asked = {m for f in root.rglob("*.py") for m in re.findall(r"""\b(?:icon|pixmap)\(\s*["']([a-z_]+)["']""", f.read_text("utf-8"))}
    assert asked <= set(icons.ICONS), asked - set(icons.ICONS)
