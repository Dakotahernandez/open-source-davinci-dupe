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

    def close(self) -> None:
        self.thumbs.close()
        self.waves.close()
        self.media.close()
