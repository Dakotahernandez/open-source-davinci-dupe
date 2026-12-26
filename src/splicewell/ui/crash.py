"""What happens when something unexpected goes wrong: keep the work, log it, say so calmly."""

from __future__ import annotations

import contextlib
import faulthandler
import logging
import logging.handlers
import platform
import sys
import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal

from .. import APP_NAME, __version__
from ..config import data_dir

log = logging.getLogger(__name__)


def log_path() -> Path:
    return data_dir() / "logs" / "splicewell.log"


def start_log() -> None:
    """Log to a file that never grows past a few megabytes, and to the terminal when there is one."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers: list[logging.Handler] = []
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    try:
        log_path().parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.handlers.RotatingFileHandler(log_path(), maxBytes=1 << 20, backupCount=3, encoding="utf-8"))
        faulthandler.enable(open(log_path().with_name("hard-crash.log"), "a"))  # noqa: SIM115 (open for the whole run)
    except OSError:
        pass
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)
    log.info("%s %s starts on %s", APP_NAME, __version__, platform.platform())


class CrashGuard(QObject):
    """Installs itself as the hook for errors nobody caught, on any thread."""

    _seen_error = Signal(str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._told: set[str] = set()
        self._seen_error.connect(self._tell, Qt.QueuedConnection)
        sys.excepthook = self._hook
        threading.excepthook = lambda a: self._hook(a.exc_type, a.exc_value, a.exc_traceback)

    def _hook(self, tp, value, tb) -> None:
        if issubclass(tp, KeyboardInterrupt):
            sys.__excepthook__(tp, value, tb)
            return
        log.critical("unexpected error", exc_info=(tp, value, tb))
        last = traceback.extract_tb(tb)[-1:] or [None]
        with contextlib.suppress(RuntimeError):
            self._seen_error.emit(f"{tp.__name__} {last[0].filename}:{last[0].lineno}" if last[0] else tp.__name__)

    def _tell(self, what: str) -> None:
        if what in self._told:
            return  # one place that fails again and again says so once
        self._told.add(what)
        kept = self.window.documents.emergency_save()
        text = "Something went wrong and the last step may not have finished. "
        text += "Your unsaved work was put in a safe place." if kept else "Your project file is not affected."
        self.window.services.notify(text, "error")


def diagnostics(services=None) -> str:
    """Plain facts for a bug report. No project names and no file paths of the person's own."""
    import av
    import numpy
    import PySide6
    from PySide6.QtGui import QGuiApplication

    lines = [f"{APP_NAME} {__version__}", f"System: {platform.platform()} ({platform.machine()})",
             f"Python {platform.python_version()}, Qt {PySide6.__version__}, PyAV {av.__version__}, NumPy {numpy.__version__}",
             "FFmpeg: " + ", ".join(f"{k} {'.'.join(map(str, v))}" for k, v in sorted(av.library_versions.items()))]
    if services is not None:
        lines.append(f"Renderer: {type(services.renderer).__name__}")
        name = getattr(services.renderer, "adapter_name", "")
        if name:
            lines.append(f"Graphics: {name}")
    for s in QGuiApplication.screens():
        g = s.geometry()
        lines.append(f"Screen: {g.width()} x {g.height()} at {s.devicePixelRatio():g}x")
    with contextlib.suppress(OSError):
        home = str(Path.home())
        tail = log_path().read_text("utf-8", "replace").splitlines()[-60:]
        lines += ["", "Last lines of the log:"] + [t.replace(home, "~") for t in tail]
    return "\n".join(lines)
