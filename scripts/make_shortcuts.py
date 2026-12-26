"""Writes docs/SHORTCUTS.md from the commands that the app really has.

    python scripts/make_shortcuts.py           write the file
    python scripts/make_shortcuts.py --check   fail when it is out of date
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "docs" / "SHORTCUTS.md"
MENUS = ("File", "Edit", "Clip", "Timeline", "Mark", "View", "Playback", "Grade", "Sound", "Help")
HEAD = """# Keyboard shortcuts

This list is made from the app itself by `scripts/make_shortcuts.py`.
On a Mac, press Command where it says Ctrl, and Option where it says Alt.
{note}"""
EDITOR = "You can change any of them in the app with **{label}** in the {menu} menu.\n"


def nice(key: str) -> str:
    return key.replace("Meta+", "Ctrl+").replace("Num+", "Number pad ").replace("|", "\\|")


def text() -> str:
    from PySide6.QtGui import QKeySequence
    from PySide6.QtWidgets import QApplication

    from splicewell import APP_NAME
    from splicewell.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setApplicationName(f"{APP_NAME} shortcut list")  # the standard keys, not a person's own
    app.setOrganizationName(APP_NAME)
    w = MainWindow()
    for page in w.page_buttons:
        w.show_page(page)
    groups: dict[str, list[tuple[str, str]]] = {}
    commands = list(w.services.actions.commands.values())
    for c in commands:
        if c.default:
            keys = ", ".join(nice(QKeySequence(k.strip()).toString(QKeySequence.PortableText)) for k in [c.default])
            groups.setdefault(c.menu or "Other", []).append((c.label.replace("&", "").rstrip(".").removesuffix("…"), keys))
    editor = next((c for c in commands if "shortcut" in c.id and c.menu), None)
    out = [HEAD.format(note=EDITOR.format(label=editor.label.replace("&", "").rstrip(".…"), menu=editor.menu) if editor else "")]
    for menu in sorted(groups, key=lambda m: (MENUS.index(m) if m in MENUS else 99, m)):
        out.append(f"## {menu}\n\n| Command | Keys |\n| --- | --- |")
        out[-1] += "".join(f"\n| {label} | {keys} |" for label, keys in groups[menu]) + "\n"
    w.session.mark_saved("")
    w.close()
    return "\n".join(out)


def main() -> int:
    new = text()
    if "--check" in sys.argv:
        old = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if old != new:
            print("docs/SHORTCUTS.md is out of date. Run scripts/make_shortcuts.py.")
            return 1
        return 0
    OUT.write_text(new, encoding="utf-8")
    print(f"{OUT}: {new.count(chr(10) + '| ')} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
