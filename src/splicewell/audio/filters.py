"""The few filters used from ``scipy.signal``, which takes most of a second to load, so it loads at the first use.

``warm`` loads it ahead of time, on a thread, so that the first play does not wait for it.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _signal():
    import scipy.signal

    return scipy.signal


def warm() -> None:
    _signal()
    section_loop()


def firwin(*a, **kw):
    return _signal().firwin(*a, **kw)


def lfilter(*a, **kw):
    return _signal().lfilter(*a, **kw)


def sosfilt(*a, **kw):
    return _signal().sosfilt(*a, **kw)


def upfirdn(*a, **kw):
    return _signal().upfirdn(*a, **kw)


@lru_cache(maxsize=1)
def section_loop():
    """scipy's own inner loop, without the checks around it, which cost more than the filter. None when it moved."""
    try:
        from scipy.signal._sosfilt import _sosfilt

        return _sosfilt
    except ImportError:
        return None


__all__ = ["firwin", "lfilter", "section_loop", "sosfilt", "upfirdn", "warm"]
