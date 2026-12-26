"""Picks the renderer: the graphics card when there is a usable one, else the processor."""

from __future__ import annotations

import logging
import os
import threading

from .cpu import CpuRenderer, FrameSource, Renderer

log = logging.getLogger(__name__)
_lock = threading.Lock()
_devices: dict[str, object] = {}  # one open device for each adapter, shared by all renderers


def list_adapters() -> list[dict]:
    """For Preferences: ``id`` (give it to make_renderer), ``name``, ``backend``, ``type``, ``software``. Best first."""
    from .gpu.device import list_adapters as found

    return [{k: v for k, v in a.items() if k != "adapter"} for a in found()]


def _open(prefer: str):
    from .gpu import device

    adapter = None
    if prefer:
        match = next((a for a in device.list_adapters() if a["id"] == prefer), None)
        if match is None:
            raise device.GpuUnavailable("The chosen graphics card is not here any more.")
        adapter = match["adapter"]
    with _lock:
        dev = _devices.get(prefer)
        if dev is None or dev.lost:
            dev = _devices[prefer] = device.Device(adapter)
    return dev


def make_renderer(source: FrameSource, prefer: str | None = None) -> Renderer:
    """A renderer for ``source``. Always returns one.

    ``prefer``: None picks the best graphics card, "cpu" the processor, "gpu" any adapter, even a slow
    software one, or an ``id`` from ``list_adapters``. SPLICEWELL_RENDERER sets it from outside.
    """
    prefer = prefer or os.environ.get("SPLICEWELL_RENDERER") or None
    if prefer == "cpu":
        return CpuRenderer(source)
    try:
        from .gpu.renderer import GpuRenderer

        try:
            dev = _open("" if prefer in (None, "gpu") else prefer)
        except Exception:
            if prefer in (None, "gpu"):
                raise
            log.warning("The chosen graphics card could not be used, taking the best one", exc_info=True)
            prefer, dev = None, _open("")
        # A software adapter runs the same shaders on the processor, with more overhead than numpy
        # for simple edits, but far faster than numpy for effects. It is worth using.
        r = GpuRenderer(source, dev)
        log.info("Rendering with %s", r.name)
        return r
    except Exception as e:
        log.warning("No graphics card can be used, rendering on the processor: %s", e)
        return CpuRenderer(source)
