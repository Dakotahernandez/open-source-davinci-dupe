"""Writes a timeline to a file."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

import av
import numpy as np

from ..audio.mixer import Mixer, frame_to_sample
from ..engine.cpu import CpuRenderer, Renderer
from ..engine.plan import plan_frame
from ..media.reader import MediaSource
from ..model.types import Project


@dataclass(frozen=True, slots=True)
class ExportSettings:
    path: str
    container: str = "mp4"
    video_codec: str = "libx264"  # "" for sound only
    audio_codec: str = "aac"  # "" for picture only
    width: int = 0  # 0 is the timeline's own size
    height: int = 0
    fps: Fraction | None = None  # None is the timeline's rate
    pix_fmt: str = "yuv420p"
    video_options: dict[str, str] = field(default_factory=lambda: {"crf": "18", "preset": "medium"})
    video_bitrate: int = 0
    audio_bitrate: int = 320_000
    start: int | None = None  # timeline frames; None uses the whole timeline
    end: int | None = None


class ExportCancelled(Exception):
    pass


def export(
    project: Project, timeline_id: str, s: ExportSettings, renderer: Renderer | None = None, mixer: Mixer | None = None,
    progress: Callable[[int, int], None] | None = None, cancelled: Callable[[], bool] | None = None,
) -> str:
    """Render and write. Goes to a temporary name first, so a failed run leaves no broken file."""
    tl = project.timeline(timeline_id)
    renderer = renderer or CpuRenderer(MediaSource())
    mixer = mixer or Mixer()
    start, end = s.start or 0, tl.duration if s.end is None else s.end
    if end <= start:
        raise ValueError("There is nothing on the timeline to export.")
    fps = s.fps or tl.fps
    total = max(1, round(Fraction(end - start) / tl.fps * fps))
    w, h = s.width or tl.width, s.height or tl.height
    root, ext = os.path.splitext(s.path)
    tmp = f"{root}.partial{ext}"
    options = {"movflags": "+faststart"} if s.container in ("mp4", "mov") else {}
    try:
        with av.open(tmp, "w", format={"mkv": "matroska"}.get(s.container, s.container), options=options) as out:
            vs = as_ = None
            if s.video_codec:
                vs = out.add_stream(s.video_codec, rate=fps, options=dict(s.video_options))
                vs.width, vs.height, vs.pix_fmt = w, h, s.pix_fmt
                vs.codec_context.time_base = 1 / Fraction(fps)
                vs.codec_context.color_primaries = vs.codec_context.color_trc = vs.codec_context.colorspace = 1
                vs.codec_context.color_range = 1
                if s.video_bitrate:
                    vs.bit_rate = s.video_bitrate
            if s.audio_codec:
                as_ = out.add_stream(s.audio_codec, rate=tl.sample_rate)
                as_.layout = "stereo"
                if s.audio_bitrate:
                    as_.bit_rate = s.audio_bitrate
            a0, a1 = frame_to_sample(start, tl), frame_to_sample(end, tl)
            apos = a0

            def sound(until: int) -> None:
                nonlocal apos
                while as_ is not None and apos < until:
                    n = min(until - apos, 1024)
                    block = np.clip(mixer.render(project, timeline_id, apos, n), -1, 1)
                    f = av.AudioFrame.from_ndarray(np.ascontiguousarray(block.T), "fltp", "stereo")
                    f.sample_rate, f.pts, f.time_base = tl.sample_rate, apos - a0, Fraction(1, tl.sample_rate)
                    out.mux(as_.encode(f))
                    apos += n

            for i in range(total):
                if cancelled and cancelled():
                    raise ExportCancelled
                src = start + int(Fraction(i) / fps * tl.fps)
                if vs is not None:
                    img = renderer.render(plan_frame(project, timeline_id, src), w, h)
                    rgb = np.clip(img[..., :3] * img[..., 3:4] * 65535 + 0.5, 0, 65535).astype(np.uint16)
                    f = av.VideoFrame.from_ndarray(rgb, "rgb48le")
                    f = f.reformat(format=s.pix_fmt, dst_colorspace="ITU709")
                    f.pts, f.time_base = i, 1 / Fraction(fps)
                    out.mux(vs.encode(f))
                sound(min(a1, a0 + round(Fraction(i + 1) / fps * tl.sample_rate)))
                if progress:
                    progress(i + 1, total)
            sound(a1)
            for st in (vs, as_):
                if st is not None:
                    out.mux(st.encode(None))
        os.replace(tmp, s.path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return s.path
