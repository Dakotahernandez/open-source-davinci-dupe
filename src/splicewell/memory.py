"""Gives freed memory back to the system.

The C library on Linux keeps what threads have freed, and with many threads making large pictures that
grows to hundreds of megabytes the app no longer uses. The other systems hand it back by themselves.
"""

from __future__ import annotations

import ctypes
import sys
import threading

_busy = threading.Lock()


def _trimmer():
    if not sys.platform.startswith("linux"):
        return None
    try:
        return ctypes.CDLL(None).malloc_trim
    except (AttributeError, OSError):  # another C library
        return None


_trim = _trimmer()
useful = _trim is not None


def give_back() -> None:
    """Runs on a thread of its own, since it can take some tens of milliseconds. Call it at rest."""

    def work() -> None:
        with _busy:
            _trim(0)

    if useful and not _busy.locked():
        threading.Thread(target=work, name="give-memory-back", daemon=True).start()
