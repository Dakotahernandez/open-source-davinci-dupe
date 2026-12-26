"""Offline and live share this mixer: samples in, samples out, no device and no clock."""

from __future__ import annotations

import threading
from fractions import Fraction

import av
import numpy as np

from ..model.params import evaluate
from ..model.types import Clip, Project, Timeline, source_time


def decode_audio(path: str, rate: int) -> np.ndarray:
    """The whole first audio stream as float32 stereo ``(n, 2)`` at ``rate``."""
    parts = []
    with av.open(path) as c:
        s = c.streams.audio[0]
        rs = av.AudioResampler("fltp", "stereo", rate)
        lead = None
        for frame in c.decode(s):
            if lead is None and frame.pts is not None:
                vs = c.streams.video[0].start_time * c.streams.video[0].time_base if c.streams.video and c.streams.video[0].start_time else 0
                lead = float(frame.pts * frame.time_base - vs)
            parts += [f.to_ndarray() for f in rs.resample(frame)]
        parts += [f.to_ndarray() for f in rs.resample(None)]
    if not parts:
        return np.zeros((0, 2), np.float32)
    out = np.concatenate(parts, 1).T.astype(np.float32)
    n = round((lead or 0) * rate)
    if n > 0:
        out = np.concatenate([np.zeros((n, 2), np.float32), out])
    return out[-n:] if n < 0 else out


class AudioSource:
    """Decoded sound by path. Thread safe."""

    def __init__(self):
        self._lock = threading.Lock()
        self._data: dict[tuple[str, int], np.ndarray] = {}

    def samples(self, path: str, rate: int) -> np.ndarray:
        with self._lock:
            if (path, rate) not in self._data:
                self._data[path, rate] = decode_audio(path, rate)
            return self._data[path, rate]


def db(x):
    return 10.0 ** (np.asarray(x, np.float64) / 20.0)


def frame_to_sample(frame: int, tl: Timeline) -> int:
    return round(Fraction(frame) * tl.sample_rate / tl.fps)


class Mixer:
    def __init__(self, source: AudioSource | None = None):
        self.source = source or AudioSource()

    def _clip(self, project: Project, tl: Timeline, clip: Clip, start: int, n: int) -> np.ndarray | None:
        item = project.media_item(clip.media_id)
        if item is None or item.audio is None or not clip.enabled:
            return None
        c0, c1 = frame_to_sample(clip.start, tl), frame_to_sample(clip.end, tl)
        lo, hi = max(start, c0), min(start + n, c1)
        if lo >= hi:
            return None
        src = self.source.samples(item.path, tl.sample_rate)
        t = np.arange(lo, hi)
        frames = (t - c0) * float(tl.fps) / tl.sample_rate
        s0 = float(source_time(clip, 0, tl.fps)) * tl.sample_rate
        speed = evaluate(clip.speed, 0)
        pos = s0 + (t - c0) * speed
        i = np.floor(pos + 1e-6).astype(np.int64)
        ok = (i >= 0) & (i < len(src) - 1)
        frac = np.clip(pos - i, 0, 1)[:, None]
        i = np.clip(i, 0, max(len(src) - 2, 0))
        if len(src) < 2:
            return None
        block = (src[i] * (1 - frac) + src[i + 1] * frac) * ok[:, None]
        g = db([evaluate(clip.audio.gain_db, f) for f in frames[:: 64]])
        gain = np.repeat(g, 64)[: len(t)]
        if clip.audio.fade_in:
            gain = gain * np.sin(np.clip(frames / clip.audio.fade_in, 0, 1) * np.pi / 2)
        if clip.audio.fade_out:
            gain = gain * np.sin(np.clip((clip.duration - frames) / clip.audio.fade_out, 0, 1) * np.pi / 2)
        out = np.zeros((n, 2), np.float32)
        out[lo - start : hi - start] = block * gain[:, None]
        return out

    def render(self, project: Project, timeline_id: str, start: int, n: int) -> np.ndarray:
        """``n`` samples of the finished stereo mix from sample ``start``, float32 ``(n, 2)``."""
        tl = project.timeline(timeline_id)
        tracks = tl.audio_tracks()
        solo = any(t.solo for t in tracks)
        mix = np.zeros((n, 2), np.float32)
        frame = start * tl.fps / tl.sample_rate
        for tr in tracks:
            if tr.muted or (solo and not tr.solo):
                continue
            for c in tr.clips:
                b = self._clip(project, tl, c, start, n)
                if b is not None:
                    mix += b * np.float32(db(evaluate(tr.gain_db, float(frame))))
        return mix * np.float32(db(evaluate(tl.master_gain_db, float(frame))))
