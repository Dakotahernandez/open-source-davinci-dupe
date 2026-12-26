"""Writes a timeline to a file.

Frames are rendered and converted in threads (``pipeline``) and encoded in order in the caller's
thread. Everything goes to a temporary name first, so a failed or cancelled run leaves nothing.
"""

from __future__ import annotations

import contextlib
import errno
import io
import logging
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from fractions import Fraction

import av
import numpy as np

from ..audio.mixer import Mixer, frame_to_sample
from ..engine.cpu import Renderer, direct_u8
from ..engine.plan import plan_frame
from ..engine.select import make_renderer
from ..media.reader import MediaSource
from ..model.types import Project
from ..text import fonts
from . import encoders as enc
from . import level, sidecar
from .convert import has_alpha, to_frame
from .pipeline import Ordered, SoundFeed, threads_for
from .plan import ExportCancelled, ExportError, ExportSettings, Job, check_destination, prepare

log = logging.getLogger(__name__)
PREVIEW_SECONDS = 0.4

__all__ = ["ExportCancelled", "ExportError", "ExportSettings", "export", "partial_path"]


class _EncoderFailed(Exception):
    pass


def partial_path(path: str) -> str:
    """The temporary name used while writing. Keeps the ending, which some tools go by."""
    root, ext = os.path.splitext(path)
    return f"{root}.partial{ext}"


def export(
    project: Project, timeline_id: str, s: ExportSettings, renderer: Renderer | None = None, mixer: Mixer | None = None,
    progress: Callable[[int, int], None] | None = None, cancelled: Callable[[], bool] | None = None,
    preview: Callable[[np.ndarray, int], None] | None = None, message: Callable[[str], None] | None = None,
    allow_missing: bool = False, adapter: str = "",
) -> str:
    """Render and write, and return the path written (a folder for picture sequences).

    ``preview`` gets a small uint8 RGBA picture and its timeline frame now and then, from another thread.
    ``message`` gets notes such as a change of encoder. ``cancelled`` is asked before each frame and may
    block, which is how the queue pauses. ``adapter`` picks the graphics card, as in
    engine.select. Raises ExportError, ExportCancelled or, for an empty timeline, ValueError.
    """
    job = prepare(project, timeline_id, s, allow_missing)
    check_destination(job)
    say = message or (lambda _t: None)
    if job.codec is not None and not fonts.ready():  # before the render threads start: only the main thread can make it so
        say("Titles cannot be drawn here, because there is no Qt application.")
    own = None
    if renderer is None and job.codec is not None:
        own = MediaSource()
        renderer = make_renderer(own, adapter)
    sound = mixer.fork() if mixer else Mixer()
    run = _Run(project, timeline_id, job, renderer, sound, progress, cancelled, preview, say)
    try:
        while True:
            try:
                return run.go()
            except _EncoderFailed as e:
                soft = enc.software(job.codec) if job.codec else None
                if job.encoder is None or not job.encoder.hardware or soft is None:
                    raise ExportError(f"The {job.codec.label if job.codec else 'sound'} encoder stopped: {e}") from e
                log.warning("%s failed (%s), using %s", job.encoder.id, e, soft.id)
                say(f"The {job.encoder.label} encoder stopped, so this export uses software instead.")
                enc.forget(job.encoder.id)
                key = job.key if job.key in soft.formats else next(iter(soft.formats))
                job = replace(job, encoder=soft, key=key, pix_fmt=soft.formats[key])
                run.job = job
    except (OSError, MemoryError) as e:
        raise ExportError(explain(e, s.path)) from e
    finally:
        if mixer is None:
            sound.source.close()
        if own is not None:
            close = getattr(renderer, "close", None)
            if close:
                close()
            own.close()


def explain(e: BaseException, path: str) -> str:
    code = getattr(e, "errno", None)
    folder = os.path.dirname(os.path.abspath(path))
    if isinstance(e, MemoryError):
        return "The computer ran out of memory. Close other apps or export at a smaller size."
    if code in (errno.ENOSPC, errno.EDQUOT):
        return f"The disk is full. Free some space in {folder} and try again."
    if code == errno.EFBIG:
        return "The file grew past what this disk allows. Use a disk with another file system or a smaller size."
    if code in (errno.EACCES, errno.EPERM, errno.EROFS):
        return f"You may not write in {folder}. Choose another folder."
    return f"Could not write {os.path.basename(path)}: {getattr(e, 'strerror', None) or e}"


class _Run:
    def __init__(self, project, timeline_id, job: Job, renderer, mixer, progress, cancelled, preview, say):
        self.project, self.tid, self.job = project, timeline_id, job
        self.renderer, self.mixer = renderer, mixer
        self.shown = project  # what is drawn: without the subtitles when they go elsewhere
        if job.settings.subtitles:
            tl = replace(job.timeline, tracks=tuple(replace(t, muted=True) if t.kind == "subtitle" else t for t in job.timeline.tracks))
            self.shown = project.with_timeline(tl)
        self.progress, self.cancelled, self.preview, self.say = progress, cancelled, preview, say
        self._shown = 0.0
        self._lock = threading.Lock()
        self.level: level.Level | None = None  # found once, kept when a failed encoder makes us start again

    # ---- control
    def check(self) -> None:
        if self.cancelled and self.cancelled():
            raise ExportCancelled

    def step(self, done: int, total: int) -> None:
        if self.progress:
            self.progress(done, total)

    # ---- picture
    def render(self, frame: int) -> tuple[int, np.ndarray]:
        f = self.job.framing
        plan = plan_frame(self.shown, self.tid, frame)
        keep = has_alpha(self.job.pix_fmt)
        if keep:
            plan = replace(plan, background=(0.0, 0.0, 0.0, 0.0))
        if not keep and self._eight_bit(plan) and (img := direct_u8(self.renderer.source, plan, f.rw, f.rh)) is not None:
            pass  # an untouched 8 bit picture needs no drawing
        elif hasattr(self.renderer, "begin") and not self._on_cpu:  # numbers with 16 bits only help on the way back from a card
            img = self.renderer.begin(plan, f.rw, f.rh, "u16", alpha=keep).result()
        else:
            img = self.renderer.render(plan, f.rw, f.rh)
        img = f.place(img, (0.0, 0.0, 0.0, 0.0 if keep else 1.0))
        if self.preview:
            now = time.monotonic()
            with self._lock:
                due = now - self._shown >= PREVIEW_SECONDS
                if due:
                    self._shown = now
            if due:
                k = max(1, img.shape[1] // 480)
                small = img[::k, ::k]
                small = small.copy() if small.dtype == np.uint8 else (small >> 8).astype(np.uint8) if small.dtype == np.uint16 else np.clip(small * 255 + 0.5, 0, 255).astype(np.uint8)
                self.preview(small, frame)
        return frame, img

    def _eight_bit(self, plan) -> bool:
        """One picture whose file has no more than 8 bits, so going through 8 bits loses nothing."""
        if len(plan.items) != 1 or getattr(plan.items[0], "source", "") != "media" or not hasattr(self.renderer, "source"):
            return False
        item = self.project.media_item(plan.items[0].media_id)
        return item is not None and item.video is not None and item.video.bit_depth <= 8

    @property
    def _on_cpu(self) -> bool:
        return getattr(self.renderer, "name", "").startswith("CPU")

    def convert(self, got: tuple[int, np.ndarray]) -> av.VideoFrame:
        c, s = self.job.codec, self.job.settings
        return to_frame(got[1], self.job.pix_fmt, c.matrix, s.full_range or c.full_range, s.dither, c.matrix == "bt601")

    def frames(self, last_step: Callable | None = None) -> Ordered:
        f = self.job.framing
        most = 6 if self._on_cpu else 3 if getattr(self.renderer, "parallel", False) else 1
        r, c, depth = threads_for(most, f.rw, f.rh)
        finish = self.convert if last_step is None else lambda got: last_step(self.convert(got))
        return Ordered(self.job.frames, [(self.render, r), (finish, c)], depth)

    # ---- sound
    def sound(self) -> SoundFeed | contextlib.nullcontext:
        j = self.job
        if j.sound is None:
            return contextlib.nullcontext()
        a0, a1 = frame_to_sample(j.start, j.timeline), frame_to_sample(j.end, j.timeline)
        render = self._mix()
        if j.settings.loudness is not None:
            if self.level is None:
                self.say("Measuring loudness")
                self.level = level.find(self._mix, j.timeline.sample_rate, a0, a1, j.settings.loudness, j.settings.peak, self.cancelled)
                if self.level is None:
                    raise ExportCancelled
                quiet = self.level.before <= -70
                self.say("" if quiet else f"Loudness {self.level.before:.1f} to {self.level.after:.1f} LUFS")
            render = level.apply(self.level, level.bounded(render, a1), j.timeline.sample_rate, a0)
        return SoundFeed(render, a0, a1)

    def _mix(self) -> level.Render:
        """The mix from a clean start, so that two passes give the same samples."""
        self.mixer.reset()
        return lambda start, n: self.mixer.render(self.project, self.tid, start, n)

    def _sound_frames(self, feed: SoundFeed, until: int | None) -> Iterator[av.AudioFrame]:
        j = self.job
        rate = j.timeline.sample_rate
        for pos, block in feed.until(until):
            if j.sound.id != "pcm32f":
                block = np.clip(block, -1, 1)
            layout = "stereo"
            if j.settings.channels == 1:
                block, layout = block.mean(axis=1, keepdims=True), "mono"
            f = av.AudioFrame.from_ndarray(np.ascontiguousarray(block.T, np.float32), "fltp", layout)
            f.sample_rate, f.pts, f.time_base = rate, pos, Fraction(1, rate)
            yield f

    # ---- the ways to write
    def go(self) -> str:
        self.check()
        j = self.job
        if j.codec is not None and j.codec.id in enc.PICTURES:
            return self.pictures()
        path = j.settings.path
        tmp = partial_path(path)
        try:
            if j.codec is not None and j.codec.id == "gif":
                self.gif(tmp)
            else:
                self.movie(tmp)
            final = _move(tmp, path)
        finally:
            with contextlib.suppress(OSError):
                os.remove(tmp)
        if final != path:
            self.say(f"{os.path.basename(path)} is open in another app, so this was saved as {os.path.basename(final)}.")
        if j.settings.subtitles in ("srt", "vtt"):
            sidecar.write(j, os.path.splitext(final)[0] + "." + j.settings.subtitles, j.settings.subtitles)
        return final

    def _open(self, path: str) -> av.container.OutputContainer:
        j = self.job
        s, options = j.settings, {}
        if j.container.id in ("mp4", "mov", "m4a"):
            options["movflags"] = "+faststart+write_colr"
            if j.codec is not None:
                # Edit lists count in this unit. The frame rate's own keeps them exact.
                scale = j.fps.numerator
                while scale < 10000:
                    scale *= 2
                options["movie_timescale"] = str(scale)
                options["video_track_timescale"] = str(scale)
        elif j.container.id == "wav":
            options["rf64"] = "auto"
        elif j.container.id == "webp":
            options["loop"] = "0"
        out = av.open(path, "w", format=j.container.muxer, options=options)
        if s.title:
            out.metadata["title"] = s.title
        return out

    def _add_video(self, out) -> av.VideoStream:
        j = self.job
        s, e, c, f = j.settings, j.encoder, j.codec, j.framing
        opts = enc.options_for(e, s.quality, s.speed, s.level, 0 if c.fixed_rate else s.video_bitrate)
        opts.update(j.profile_options)
        opts.update(s.video_options)
        vs = out.add_stream(e.id, rate=j.fps, options=opts)
        ctx = vs.codec_context
        ctx.width, ctx.height, ctx.pix_fmt = f.w, f.h, j.pix_fmt
        ctx.time_base = 1 / j.fps
        if j.container.id != "webp":
            ctx.color_primaries = ctx.color_trc = 1
            ctx.colorspace = 5 if c.matrix == "bt601" else 1
            ctx.color_range = 2 if s.full_range or c.full_range else 1
            if j.key[1] == "420" and not c.full_range and hasattr(ctx, "chroma_sample_location"):  # PyAV 19 and newer
                ctx.chroma_sample_location = 1  # left
        if s.video_bitrate and not c.fixed_rate:
            ctx.bit_rate = s.video_bitrate
        if s.keyframe_seconds and not c.intra:
            ctx.gop_size = max(1, round(s.keyframe_seconds * j.fps))
        tag = c.tag.get(j.container.id)
        if tag:
            ctx.codec_tag = tag
        if s.timecode and j.container.timecode:
            vs.metadata["timecode"] = sidecar.start_timecode(j)
        return vs

    def _add_sound(self, out) -> av.AudioStream:
        j = self.job
        s, a = j.settings, j.sound
        st = out.add_stream(a.encoder, rate=j.sample_rate, options=dict(a.options))
        st.codec_context.layout = "mono" if s.channels == 1 else "stereo"
        if a.id in ("flac", "alac"):
            st.codec_context.format = "s32" if a.id == "flac" else "s32p"
        if a.lossy:
            st.codec_context.bit_rate = (s.audio_bitrate or a.bit_rate) // (2 if s.channels == 1 and not s.audio_bitrate else 1)
        return st

    def movie(self, tmp: str) -> None:
        j = self.job
        rate = j.timeline.sample_rate
        total = len(j.frames) if j.codec else max(1, round((j.end - j.start) / j.timeline.fps))
        out = self._open(tmp)
        ok = False
        try:
            try:
                vs = self._add_video(out) if j.codec else None
                st = self._add_sound(out) if j.sound else None
            except ValueError as e:
                raise ExportError(f"This cannot go in a {j.container.label} file: {e}") from e
            subs = sidecar.SoftTrack(out, j) if j.settings.subtitles == "soft" and j.container.subtitles else None
            if j.settings.chapters and j.container.chapters:
                out.set_chapters(sidecar.chapters(j))
            with _encoding():
                out.start_encoding()
            with self.sound() as feed, (self.frames() if vs else contextlib.nullcontext()) as pipe:
                def write_sound(until: int | None) -> None:
                    for f in self._sound_frames(feed, until):
                        with _encoding():
                            packets = st.encode(f)
                        out.mux(packets)

                if vs is None:
                    for i in range(total):
                        self.check()
                        write_sound(None if i == total - 1 else (i + 1) * rate)
                        self.step(i + 1, total)
                for i, frame in enumerate(pipe or ()):
                    self.check()
                    frame.pts, frame.time_base, frame.duration = i, 1 / j.fps, 1
                    with _encoding():
                        packets = vs.encode(frame)
                    out.mux(packets)
                    now = Fraction(i + 1) / j.fps
                    if st is not None:
                        write_sound(int(now * rate))
                    if subs is not None:
                        subs.until(now)
                    self.step(i + 1, total)
                if vs is not None:
                    with _encoding():
                        packets = vs.encode(None)
                    out.mux(packets)
                if st is not None:
                    write_sound(None)
                    with _encoding():
                        packets = st.encode(None)
                    out.mux(packets)
                if subs is not None:
                    subs.until(None)
            ok = True
        finally:
            if ok:
                out.close()
            else:
                with contextlib.suppress(Exception):
                    out.close()

    def gif(self, tmp: str) -> None:
        """Two passes: the best 256 colours need every frame first, so frames wait in a raw file on disk."""
        j = self.job
        w, h = j.framing.w, j.framing.h
        n = len(j.frames)
        alpha = has_alpha(j.pix_fmt)
        size = w * h * (4 if alpha else 3)
        tb = 1 / j.fps
        graph = av.filter.Graph()
        src = graph.add_buffer(width=w, height=h, format=av.VideoFormat(j.pix_fmt), time_base=tb)
        pal = graph.add("palettegen", f"stats_mode=full:reserve_transparent={int(alpha)}")
        sink = graph.add("buffersink")
        src.link_to(pal)
        pal.link_to(sink)
        graph.configure()

        def raw(i: int) -> av.VideoFrame:
            f = av.VideoFrame.from_ndarray(np.frombuffer(store.read(size), np.uint8).reshape(h, w, -1), j.pix_fmt)
            f.pts, f.time_base = i, tb
            return f

        with tempfile.TemporaryFile(dir=os.path.dirname(os.path.abspath(tmp))) as store:
            with self.frames(last_step=lambda f: f.to_ndarray()) as pipe:
                for i, arr in enumerate(pipe):
                    self.check()
                    store.write(arr.tobytes())
                    f = av.VideoFrame.from_ndarray(arr, j.pix_fmt)
                    f.pts, f.time_base = i, tb
                    src.push(f)
                    self.step(i + 1, n + n // 4 + 1)
            src.push(None)
            palette = sink.pull()
            store.seek(0)
            graph = av.filter.Graph()
            a = graph.add_buffer(width=w, height=h, format=av.VideoFormat(j.pix_fmt), time_base=tb, name="pictures")
            b = graph.add_buffer(width=palette.width, height=palette.height, format=palette.format, time_base=tb, name="palette")
            use = graph.add("paletteuse", "dither=sierra2_4a:diff_mode=rectangle" + (":alpha_threshold=128" if alpha else ""))
            sink = graph.add("buffersink")
            a.link_to(use, 0, 0)
            b.link_to(use, 0, 1)
            use.link_to(sink)
            graph.configure()
            palette.pts, palette.time_base = 0, tb
            b.push(palette)
            b.push(None)
            with self._open(tmp) as out:
                vs = out.add_stream("gif", rate=j.fps)
                ctx = vs.codec_context
                ctx.width, ctx.height, ctx.pix_fmt, ctx.time_base = w, h, "pal8", tb
                done = 0
                for i in range(n + 1):
                    self.check()
                    a.push(raw(i) if i < n else None)
                    while True:
                        try:
                            f = sink.pull()
                        except (av.error.BlockingIOError, av.error.EOFError):
                            break
                        f.pts, f.time_base, f.duration = done, tb, 1
                        done += 1
                        out.mux(vs.encode(f))
                    if i % 4 == 3:
                        self.step(n + i // 4, n + n // 4 + 1)
                out.mux(vs.encode(None))
        self.step(n, n)

    def _picture_bytes(self, frame: av.VideoFrame) -> bytes:
        j = self.job
        s, e = j.settings, j.encoder
        ctx = av.CodecContext.create(e.id, "w")
        ctx.width, ctx.height, ctx.pix_fmt, ctx.time_base = frame.width, frame.height, j.pix_fmt, Fraction(1, 25)
        if j.codec.full_range:
            ctx.color_range = 2
        ctx.options = {**enc.options_for(e, s.quality, s.speed, s.level), **s.video_options}
        frame.pts, frame.time_base = 0, Fraction(1, 25)
        buf = io.BytesIO()
        for p in ctx.encode(frame) + ctx.encode(None):
            buf.write(bytes(p))
        return buf.getvalue()

    def pictures(self) -> str:
        """One picture goes to the path itself. Several go in a folder named after it, numbered from 1."""
        j = self.job
        n = len(j.frames)
        root, ext = os.path.splitext(j.settings.path)
        name = os.path.basename(root)
        tmp = root + ".partial"
        shutil.rmtree(tmp, ignore_errors=True)
        digits = max(5, len(str(n)))
        try:
            os.makedirs(tmp)
            with self.frames(last_step=self._picture_bytes) as pipe:
                for i, data in enumerate(pipe):
                    self.check()
                    with open(os.path.join(tmp, f"{name}_{i + 1:0{digits}d}{ext}"), "wb") as f:
                        f.write(data)
                    self.step(i + 1, n)
            if n == 1:
                return _move(os.path.join(tmp, f"{name}_{1:0{digits}d}{ext}"), j.settings.path)
            os.makedirs(root, exist_ok=True)
            for f in sorted(os.listdir(tmp)):
                os.replace(os.path.join(tmp, f), os.path.join(root, f))
            return root
        except av.error.FFmpegError as e:
            raise _EncoderFailed(str(e)) from e
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


@contextlib.contextmanager
def _encoding():
    """Marks errors that come from an encoder, not from the disk."""
    try:
        yield
    except av.error.FFmpegError as e:
        if getattr(e, "errno", None) in (errno.ENOSPC, errno.EDQUOT, errno.EFBIG, errno.EACCES, errno.EROFS):
            raise
        raise _EncoderFailed(getattr(e, "strerror", None) or str(e)) from e
    except (ValueError, RuntimeError) as e:
        raise _EncoderFailed(str(e)) from e


def _move(tmp: str, path: str) -> str:
    """Rename over ``path``. When another app holds that file open (Windows), use a free name beside it."""
    try:
        os.replace(tmp, path)
        return path
    except PermissionError:
        root, ext = os.path.splitext(path)
        for i in range(2, 100):
            other = f"{root} {i}{ext}"
            if not os.path.exists(other):
                os.replace(tmp, other)
                return other
        raise
