"""Playback commands and their shortcuts. They act on the viewer that has the keyboard.

``services.transport()`` is the player they reach: the source viewer's while it has focus,
else the program's.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QObject


def install(session, services) -> None:
    a = services.actions

    def player():
        return services.transport()

    def second(sign: int) -> None:
        tl = player().timeline
        if tl:
            player().step(sign * math.ceil(tl.fps))

    def add(id, label, fn, key="", group="", **kw) -> None:
        a.add(id, label, fn, key, "Playback", group, **kw)

    add("playback.toggle", "Play or pause", lambda: player().toggle(), "Space", "play")
    add("playback.reverse", "Play backwards, faster each press", lambda: player().jkl(-1), "J", "play")
    add("playback.stop", "Stop", lambda: player().jkl(0), "K", "play")
    add("playback.forward", "Play forwards, faster each press", lambda: player().jkl(1), "L", "play")
    add("playback.in_to_out", "Play in to out", lambda: player().play_in_to_out(), "Alt+/", "range")
    add("playback.around", "Play around the playhead", lambda: player().play_around(), "/", "range")

    def loop() -> None:
        player().loop = not player().loop

    add("playback.loop", "Loop", loop, "Ctrl+/", "range", checked=lambda: player().loop)
    add("playback.back_one", "Back one frame", lambda: player().step(-1), "Left", "step")
    add("playback.forward_one", "Forward one frame", lambda: player().step(1), "Right", "step")
    add("playback.back_second", "Back one second", lambda: second(-1), "Shift+Left", "step")
    add("playback.forward_second", "Forward one second", lambda: second(1), "Shift+Right", "step")
    add("playback.start", "Go to the start", lambda: player().to_start(), "Home", "step")
    add("playback.end", "Go to the end", lambda: player().to_end(), "End", "step")

    def proxies() -> None:
        services.player.proxies = not services.player.proxies

    def flip(key: str):
        return lambda: services.settings.set(key, not services.settings[key])

    add("playback.proxies", "Use proxy media", proxies, "", "quality", checked=lambda: services.player.proxies)
    add("playback.idle_cache", "Draw ahead while resting", flip("playback.idle_cache"), "", "quality",
        checked=lambda: services.settings["playback.idle_cache"])
    add("playback.scrub_sound", "Sound while scrubbing", flip("playback.scrub_sound"), "", "quality",
        checked=lambda: services.settings["playback.scrub_sound"])
    services.settings.on_change(lambda key, _v: use_settings(services, a) if key.startswith(("playback.", "audio.")) else None)
    use_settings(services, a)
    services.player.loop_changed.connect(lambda _on: sync(services))
    services.player.quality_changed.connect(a.refresh)


def use_settings(services, actions=None) -> None:
    """Give the person's playback settings to both players."""
    st = services.settings
    for p in services.player.peers:
        p.store.budget = st["playback.cache_mb"] * 1024 * 1024 // (4 if p is services.player else 16)  # the rest is for decoding
        p.scrub_sound, p.cache_when_idle = st["playback.scrub_sound"], st["playback.idle_cache"]
        if p.quality != st["playback.quality"]:
            p.quality = st["playback.quality"]
        if p.sound is not None and p.sound.device is not None:
            p.sound.device.volume = (st["playback.volume"] / 100) ** 2  # even steps to the ear
            p.sound.device.set_device(st["audio.device"] or None)
    if actions is not None:
        actions.refresh()


def sync(services) -> None:
    """Match the ticked commands to the player that has the keyboard."""
    services.actions.refresh()


class Meter(QObject):
    """Reads the master level from the mixer, whichever way it gives it."""

    def __init__(self, player, mixer):
        super().__init__(player)
        self.player, self.mixer = player, mixer

    def __call__(self) -> tuple[float, float] | None:
        meters = getattr(self.mixer, "meters", None)
        if callable(meters):
            meters = meters()
        if not self.player.playing:
            return None
        m = meters.get("master") if meters else None
        return (float(m[0]), float(m[1])) if m else (0.0, 0.0)  # the first sound is still being made
