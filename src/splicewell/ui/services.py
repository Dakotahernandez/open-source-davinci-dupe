"""Long-lived objects shared by the panels: decoding, rendering, playback, jobs.

``main_window`` makes one ``Services`` and hands it, with the session, to every panel factory.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable

from ..audio.mixer import AudioSource, Mixer
from ..config import Settings
from ..engine.cache import CachedRenderer
from ..engine.cpu import Renderer
from ..engine.select import make_renderer, set_preferred
from ..media.proxies import ProxyService
from ..media.reader import MediaSource
from ..media.thumbs import ThumbService
from ..media.waves import WaveService
from .actions import ActionRegistry
from .jobs import JobManager

log = logging.getLogger(__name__)


class Services:
    def __init__(self) -> None:
        self.settings = Settings()  # settings["autosave.seconds"], see config.DEFAULTS
        self.actions = ActionRegistry()
        self.jobs = JobManager()  # long work with progress and cancel, see ui/jobs.py
        self.media = MediaSource()
        self._use_settings("playback.")
        self.settings.on_change(lambda key, _value: self._use_settings(key))
        self.thumbs = ThumbService()
        self.waves = WaveService()
        self.proxies = ProxyService()
        self.audio = AudioSource()
        self.mixer = Mixer(self.audio, preroll=1.0)  # short, so that play starts at once
        self.renderer: Renderer = CachedRenderer(lambda: make_renderer(self.media), self._cache_bytes() // 4)
        self.player = None  # playback.controller.PlaybackController, after attach
        self.sound_device = None  # the player's audio.device.AudioOut
        self.source_player = None  # the source viewer's own player
        self.source_focused = False  # playback commands reach the source viewer while this is on
        self.exports = None  # ui.export.service.ExportCenter with the render queue, after attach
        self.overlays = None  # viewer.overlays.OverlayManager, after attach

    def _cache_bytes(self) -> int:
        return int(self.settings["playback.cache_mb"]) * 1024 * 1024

    def _use_settings(self, key: str) -> None:
        """Pass the playback settings on to the parts that work by them, at the start and after a change."""
        if not key.startswith("playback."):
            return
        self.media.set_limit(self._cache_bytes() // 2)
        if "renderer" in self.__dict__:
            self.renderer.limit = self._cache_bytes() // 4
        fast = {"win32": "d3d11va", "darwin": "videotoolbox"}.get(sys.platform, "")
        self.media.hwaccel = fast if self.settings["playback.hardware_decoding"] else ""  # for files opened from now on
        set_preferred(self.settings["playback.gpu_adapter"])

    def attach(self, session) -> None:
        """Make the parts that follow the session. The main window calls this once, before any panel."""
        from ..audio.device import AudioOut
        from ..playback.controller import PlaybackController

        if self.player is None:
            from .export.service import ExportCenter
            from .viewer import commands, handles
            from .viewer.overlays import OverlayManager
            from .wiring import apply_settings, show_proxies_as_job

            self.proxies.bind(session)
            out = self.sound_device = AudioOut()
            self.player = PlaybackController(session, self, device=out)
            self.mixer.pending = lambda: out.pending  # the meters wait for the sound to be heard
            self.overlays = OverlayManager()
            handles.install(session, self)
            commands.install(session, self)
            from .mixer.commands import install as sound_commands

            sound_commands(session, self)
            self.exports = ExportCenter(session, self)
            apply_settings(self)
            show_proxies_as_job(self)

    def transport(self):
        """The player that playback commands act on: the source viewer's while it has the keyboard."""
        return self.source_player if self.source_focused and self.source_player is not None else self.player

    def notify(self, text: str, level: str = "warn", action: str = "", do: Callable[[], object] | None = None) -> None:
        """Tell the person something without stopping them. ``level`` is "info", "warn" or "error".

        ``action`` is the label of an optional button that runs ``do``. The window replaces this.
        """
        log.info("notice: %s", text)

    def edit_title(self, clip_id: str) -> None:
        """Select a title and put the cursor in its text. The window replaces this."""

    def close(self) -> None:
        self.jobs.close()
        for part in (self.exports, self.player, self.renderer, self.proxies, self.thumbs, self.waves, self.media):
            try:
                if part is not None:
                    part.close()
            except Exception:  # one part that fails must not keep the others open
                log.exception("closing %s", type(part).__name__)
