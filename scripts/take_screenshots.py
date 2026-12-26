"""Saves a picture of every page of the real window, for the docs and for the automatic checks.

    python scripts/take_screenshots.py --out docs/images --project demo/demo.splicewell
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["SPLICEWELL_HOME"] = tempfile.mkdtemp(prefix="splicewell-")  # fresh settings, not a person's own
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def settle(app, seconds: float) -> None:
    """Let worker threads deliver thumbnails, waveforms and frames."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("screenshots"))
    ap.add_argument("--project", type=Path, help="a .splicewell file to open first")
    ap.add_argument("--size", default="1600x950")
    ap.add_argument("--frame", type=int, default=0, help="where to put the playhead")
    ap.add_argument("--grade-frame", type=int, help="where to put it on the Grade page")
    ap.add_argument("--wait", type=float, default=1.0, help="seconds to wait on each page")
    a = ap.parse_args()

    from PySide6.QtWidgets import QApplication

    from splicewell.ui import theme
    from splicewell.ui.main_window import MainWindow

    app = QApplication(sys.argv[:1])
    theme.install(app)
    w = MainWindow()
    if a.project:
        from splicewell.projectio import store

        w.session.open_project(store.load(a.project), str(a.project))
    w.resize(*(int(x) for x in a.size.split("x")))
    w.show()
    a.out.mkdir(parents=True, exist_ok=True)
    pages = list(w.page_buttons) or ["window"]
    for page in pages:
        w.show_page(page)
        w.session.set_selection(())
        w.session.set_playhead(a.grade_frame if page == "grade" and a.grade_frame is not None else a.frame)
        clip = w.session.current_clip()
        if clip and page == "edit":
            w.session.set_selection({clip.id})
        settle(app, a.wait)
        path = a.out / f"{page}.png"
        w.grab().save(str(path))
        print(path)
    w.session.mark_saved(w.session.path)  # nothing to ask about on the way out
    w.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
