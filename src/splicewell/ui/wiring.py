"""Makes settings count: at start, and again when one changes."""

from __future__ import annotations

import sys


def decoder(on: bool) -> str:
    """The way this system lets a graphics card decode video, or "" for the processor."""
    if not on:
        return ""
    return {"darwin": "videotoolbox", "win32": "d3d11va"}.get(sys.platform, "vaapi")


def apply_settings(services) -> None:
    """Call once, after ``services.attach``. The graphics card and the interface size need a new start."""
    s = services.settings

    def one(key: str, value) -> None:
        if key == "playback.cache_mb":
            services.media.set_limit(value << 20)
        elif key == "playback.hardware_decoding":
            services.media.hwaccel = decoder(value)  # for files opened from now on
        elif key == "playback.quality" and services.player is not None:
            if services.player.quality != value:
                services.player.quality = value
        elif key == "audio.device" and services.sound_device is not None:
            services.sound_device.set_device(value or None)

    for key in ("playback.cache_mb", "playback.hardware_decoding", "playback.quality", "audio.device"):
        one(key, s[key])
    s.on_change(one)
    if services.player is not None:  # the viewer's own menu changes it too, and that should last
        services.player.quality_changed.connect(lambda: s.set("playback.quality", services.player.quality))


def show_proxies_as_job(services) -> None:
    """Proxies have a thread of their own. This puts them in the list of background work."""
    from ..media.proxies import ProxyService

    proxies: ProxyService = services.proxies
    state = {"job": None, "total": 0}

    def changed(media_id: str) -> None:
        left, job = proxies.pending(), state["job"]
        if left and job is None:
            job = state["job"] = services.jobs.add("Making proxies", cancel=proxies.cancel)
            state["total"] = 0
        if job is None:
            return
        if not left:
            job.finish()
            state["job"] = None
            return
        state["total"] = total = max(state["total"], left)
        now = proxies.state(media_id) or 0.0
        job.report((total - left + now) / total, f"{total - left + 1} of {total}")

    proxies.changed.connect(changed)
