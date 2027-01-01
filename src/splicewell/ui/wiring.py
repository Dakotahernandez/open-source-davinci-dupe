"""Makes settings count: at start, and again when one changes."""

from __future__ import annotations

import sys

from ..engine.select import set_preferred


def decoder(on: bool) -> str:
    """The way this system lets a graphics card decode video, or "" for the processor."""
    if not on:
        return ""
    return {"darwin": "videotoolbox", "win32": "d3d11va"}.get(sys.platform, "vaapi")


def use_engine_settings(services) -> None:
    """Decoding and drawing. ``Services`` calls this at the start and after each change of a playback setting.

    The cache setting is shared out: half for decoded pictures, a quarter for finished frames and a quarter
    for the frames around the playhead (``use_player_settings``), which are mostly the same pictures.
    """
    s = services.settings
    cache = s["playback.cache_mb"] << 20
    services.media.set_limit(cache // 2)
    services.media.hwaccel = decoder(s["playback.hardware_decoding"])  # for files opened from now on
    if services.renderer is not None:
        services.renderer.limit = cache // 4
    set_preferred(s["playback.gpu_adapter"])  # needs a new start


def use_player_settings(services) -> None:
    """Both players: at the start, when the source viewer makes its own, and after each change."""
    s = services.settings
    for p in services.player.peers:
        p.store.budget = (s["playback.cache_mb"] << 20) // (4 if p is services.player else 16)
        p.scrub_sound, p.cache_when_idle = s["playback.scrub_sound"], s["playback.idle_cache"]
        if p.quality != s["playback.quality"]:
            p.quality = s["playback.quality"]
        if p.sound is not None and p.sound.device is not None:
            p.sound.device.volume = (s["playback.volume"] / 100) ** 2  # even steps to the ear
            p.sound.device.set_device(s["audio.device"] or None)


def follow_settings(services) -> None:
    """Call once, after ``services.attach``."""
    s = services.settings
    s.on_change(lambda key, _v: use_player_settings(services) if key.startswith(("playback.", "audio.")) else None)
    use_player_settings(services)
    # the viewer's own menu changes it too, and that should last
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
