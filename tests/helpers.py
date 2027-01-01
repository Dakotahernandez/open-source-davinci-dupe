"""Shared test tools. Sample media is generated, never committed."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from splicewell.media.probe import probe
from splicewell.model import Clip, new_id, new_project, replace_track

GPU_TOLERANCE_MEAN = 2.0 / 255  # average difference allowed between numpy and WGSL output
GPU_TOLERANCE_MAX = 10.0 / 255


def numbered_frame(i: int, w: int, h: int) -> np.ndarray:
    """uint8 RGB with the frame number as 16 black or white blocks along the top."""
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = np.linspace(40, 200, w, dtype=np.uint8)
    img[..., 1] = np.linspace(40, 200, h, dtype=np.uint8)[:, None]
    img[..., 2] = 90
    bw = w // 16
    for b in range(16):
        img[: h // 6, b * bw : (b + 1) * bw] = 235 if i >> b & 1 else 16
    return img


def read_number(img: np.ndarray) -> int:
    """Inverse of numbered_frame, for uint8 or float pictures, at any size."""
    h, w = img.shape[:2]
    x = img[: h // 6, :, :3].astype(np.float32)
    if img.dtype != np.uint8:
        x = x / 257 if img.dtype == np.uint16 else x * 255
    return sum(1 << b for b in range(16) if x[h // 24 : h // 9, int((b + 0.3) * w / 16) : int((b + 0.7) * w / 16)].mean() > 126)


def make_clip(path: Path, frames: int = 48, size=(320, 180), fps=Fraction(24), audio: bool = True, codec="libx264",
              rate=48000, beep_at: tuple[float, ...] = (0.5, 1.0, 1.5), beep_hz: float = 1000.0, offset: int = 0) -> Path:
    """A clip whose frames carry their number, with 40 ms beeps at known times over silence."""
    fps = Fraction(fps)
    with av.open(str(path), "w") as c:
        v = c.add_stream(codec, rate=fps, options={"crf": "12", "preset": "veryfast"} if codec == "libx264" else {})
        v.width, v.height, v.pix_fmt = size[0], size[1], "yuv420p"
        a = c.add_stream("aac" if path.suffix in (".mp4", ".mov") else "pcm_s16le", rate=rate) if audio else None
        if a:
            a.layout = "stereo"
        for i in range(frames):
            c.mux(v.encode(av.VideoFrame.from_ndarray(numbered_frame(i + offset, *size), "rgb24")))
        c.mux(v.encode(None))
        if a:
            n = round(frames / fps * rate)
            t = np.arange(n) / rate
            env = np.zeros(n)
            for b in beep_at:
                env[(t >= b) & (t < b + 0.04)] = 0.5
            s = (np.sin(2 * np.pi * beep_hz * t) * env).astype(np.float32)
            for k in range(0, n, 1024):
                block = np.stack([s[k : k + 1024]] * 2)
                f = av.AudioFrame.from_ndarray(block, "fltp", "stereo")
                f.sample_rate, f.pts, f.time_base = rate, k, Fraction(1, rate)
                for g in av.AudioResampler(a.codec_context.format, "stereo", rate).resample(f):
                    c.mux(a.encode(g))
            c.mux(a.encode(None))
    return path


def project_with(paths: list[Path], frames: int = 24, **timeline_kw):
    """A project with each file laid end to end on V1 and A1, ``frames`` long each."""
    p = new_project(**timeline_kw)
    items = tuple(probe(x) for x in paths)
    tl = p.timelines[0]
    v, a = tl.video_tracks()[0], tl.audio_tracks()[0]
    vc, ac = [], []
    for i, m in enumerate(items):
        link = new_id()
        if m.video:
            vc.append(Clip(new_id(), "media", m.name, i * frames, frames, media_id=m.id, link_id=link))
        if m.audio:
            ac.append(Clip(new_id(), "media", m.name, i * frames, frames, media_id=m.id, link_id=link))
    tl = replace_track(replace_track(tl, replace(v, clips=tuple(vc))), replace(a, clips=tuple(ac)))
    return replace(p, media=items, timelines=(tl,)), tl.id


def decode_file(path) -> tuple[list[np.ndarray], np.ndarray, int]:
    """All frames as uint8 RGB, all sound as (n, channels) float32, and its rate."""
    frames, sound, rate = [], [], 0
    with av.open(str(path)) as c:
        if c.streams.video:
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    with av.open(str(path)) as c:
        if c.streams.audio:
            rate = c.streams.audio[0].rate
            rs = av.AudioResampler("fltp", "stereo", rate)
            for f in c.decode(audio=0):
                sound += [x.to_ndarray() for x in rs.resample(f)]
    return frames, np.concatenate(sound, 1).T if sound else np.zeros((0, 2), np.float32), rate


def beep_times(sound: np.ndarray, rate: int, threshold: float = 0.1) -> list[float]:
    """Start times of the beeps in seconds."""
    loud = np.abs(sound[:, 0]) > threshold
    idx = np.flatnonzero(loud)
    if len(idx) == 0:
        return []
    starts = [idx[0]] + [b for a, b in zip(idx[:-1], idx[1:], strict=False) if b - a > rate // 20]
    return [s / rate for s in starts]
