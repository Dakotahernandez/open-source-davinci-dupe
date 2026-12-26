"""Long-lived objects shared by the panels: decoding, rendering, playback, jobs.

``main_window`` makes one ``Services`` and hands it, with the session, to every panel factory.
"""

from __future__ import annotations

from ..audio.mixer import AudioSource, Mixer
from ..engine.cpu import CpuRenderer, Renderer
from ..media.reader import MediaSource
from ..media.thumbs import ThumbService
from ..media.waves import WaveService
from .actions import ActionRegistry


class Services:
    def __init__(self) -> None:
        self.actions = ActionRegistry()
        self.media = MediaSource()
        self.thumbs = ThumbService()
        self.waves = WaveService()
        self.audio = AudioSource()
        self.mixer = Mixer(self.audio)
        self.renderer: Renderer = CpuRenderer(self.media)
        self.player = None  # playback.controller.PlaybackController, after attach

    def attach(self, session) -> None:
        """Make the parts that follow the session. The main window calls this once, before any panel."""
        from ..audio.device import AudioOut
        from ..playback.controller import PlaybackController

        if self.player is None:
            self.player = PlaybackController(session, self, device=AudioOut())

    def close(self) -> None:
        if self.player is not None:
            self.player.close()
        self.thumbs.close()
        self.waves.close()
        self.media.close()
