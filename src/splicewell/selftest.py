"""``splicewell --self-test``: does this copy of the app work on this computer?

It opens the window without showing it, draws and exports one second of moving picture with sound, reads
the file back and prints what it found. The automatic builds run it on every packaged app.
"""

from __future__ import annotations

import ctypes
import os
import platform
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np

ENCODERS = {
    "On the processor": ("libx264", "libx265", "libsvtav1", "libvpx-vp9", "prores_ks", "dnxhd", "ffv1"),
    "On the graphics card": (
        "h264_videotoolbox", "hevc_videotoolbox", "prores_videotoolbox", "h264_nvenc", "hevc_nvenc", "av1_nvenc",
        "h264_qsv", "hevc_qsv", "av1_qsv", "h264_amf", "hevc_amf", "av1_amf", "h264_mf", "hevc_mf", "h264_vaapi", "hevc_vaapi"),
    "Sound": ("aac", "aac_at", "libopus", "libmp3lame", "flac", "pcm_s16le", "pcm_s24le"),
}
SIZE, FPS, FRAMES = (640, 360), 24, 24


class Report:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.failed: list[str] = []

    def say(self, text: str) -> None:
        self.lines.append(text)
        if sys.stdout is not None:  # a windowed app on Windows has no console
            print(text, flush=True)

    def check(self, name: str, fn: Callable[[], str]) -> None:
        t = time.perf_counter()
        try:
            detail = fn()
        except Exception as e:
            self.failed.append(name)
            self.say(f"FAILED  {name}: {type(e).__name__}: {e}")
            self.say(traceback.format_exc().rstrip())
        else:
            self.say(f"ok      {name}: {detail} ({time.perf_counter() - t:.1f} s)")


def encoder_works(name: str) -> bool:
    """True when ``name`` opens and takes a frame here, not only when it is compiled in."""
    import av

    try:
        cc = av.CodecContext.create(name, "w")
        if cc.type == "video":
            formats = [f.name for f in cc.codec.video_formats or ()]
            cc.width, cc.height = 640, 360
            if name == "dnxhd":
                cc.options = {"profile": "dnxhr_sq"}
                cc.width, cc.height = 1280, 720
            cc.pix_fmt = next((f for f in ("yuv420p", "nv12", "yuv422p", "yuv422p10le") if f in formats), "yuv420p")
            cc.framerate, cc.time_base = Fraction(24), Fraction(1, 24)
            cc.bit_rate = 2_000_000
            if name == "libx265":
                cc.options = {"x265-params": "log-level=none"}
            frame = av.VideoFrame.from_ndarray(np.zeros((cc.height, cc.width, 3), np.uint8), "rgb24")
            frame = frame.reformat(format=cc.pix_fmt)
            frame.pts, frame.time_base = 0, cc.time_base
            cc.encode(frame)
            cc.encode(None)
        else:
            cc.sample_rate, cc.layout = 48000, "stereo"
            cc.format = (cc.codec.audio_formats or [av.AudioFormat("s16")])[0]
            # Two seconds to the end: PyAV 19.2's MP3 encoder opens and runs, then fails as it finishes.
            cc.time_base, cc.bit_rate = Fraction(1, 48000), 192_000
            hiss = np.random.default_rng(0).normal(0, 0.1, (2, 96000)).astype(np.float32)
            to = av.AudioResampler(cc.format, "stereo", 48000, cc.frame_size or 1024)
            cc.open()
            for k in range(0, hiss.shape[1], 4800):
                frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(hiss[:, k : k + 4800]), "fltp", "stereo")
                frame.sample_rate, frame.pts, frame.time_base = 48000, k, cc.time_base
                for f in to.resample(frame):
                    cc.encode(f)
            cc.encode(None)
        return True
    except (av.error.FFmpegError, ValueError, TypeError, OSError, RuntimeError):
        return False


def encoders() -> dict[str, tuple[list[str], list[str]]]:
    """For each group: names that work here, and names this copy has but this computer cannot use."""
    import av
    import av.codec

    av.logging.set_level(av.logging.PANIC)
    os.environ.setdefault("SVT_LOG", "0")
    out = {}
    for group, names in ENCODERS.items():
        have = [n for n in names if n in av.codec.codecs_available]
        works = [n for n in have if encoder_works(n)]
        out[group] = (works, [n for n in have if n not in works])
    return out


def ffmpeg_build() -> tuple[str, str]:
    """(licence line, build options) of the FFmpeg inside PyAV, read from the library itself."""
    import av

    base = Path(av.__file__).parent
    for folder in (base.parent / "av.libs", base / ".dylibs", base):
        for f in sorted(folder.glob("*avcodec*")) if folder.is_dir() else ():
            try:
                lib = ctypes.CDLL(str(f))
                lib.avcodec_license.restype = lib.avcodec_configuration.restype = ctypes.c_char_p
                return lib.avcodec_license().decode(), lib.avcodec_configuration().decode()
            except (OSError, AttributeError):
                continue
    return "unknown", ""


def sample_clip(path: Path) -> None:
    """One second of moving colour with a 440 Hz tone."""
    import av

    w, h = SIZE
    x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=FPS, options={"crf": "16", "preset": "ultrafast"})
        v.width, v.height, v.pix_fmt = w, h, "yuv420p"
        a = c.add_stream("aac", rate=48000)
        a.layout = "stereo"
        for i in range(FRAMES):
            p = 2 * np.pi * i / FRAMES
            rgb = np.stack([0.5 + 0.4 * np.sin(6 * x + p), 0.5 + 0.4 * np.sin(5 * y - p), 0.5 + 0.4 * np.cos(4 * (x + y) + p)], -1)
            c.mux(v.encode(av.VideoFrame.from_ndarray((rgb * 255).astype(np.uint8), "rgb24")))
        c.mux(v.encode(None))
        tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(48000) / 48000).astype(np.float32)
        for k in range(0, 48000, 1024):
            f = av.AudioFrame.from_ndarray(np.ascontiguousarray(np.stack([tone[k : k + 1024]] * 2)), "fltp", "stereo")
            f.sample_rate, f.pts, f.time_base = 48000, k, Fraction(1, 48000)
            c.mux(a.encode(f))
        c.mux(a.encode(None))


def sample_project(clip: Path):
    """The clip on V1 and A1 with a half transparent colour above its second half."""
    from .media.probe import probe
    from .model import Clip, EffectInstance, new_id, new_project, replace_track

    item = probe(clip)
    p = new_project("Self-test", width=SIZE[0], height=SIZE[1], fps=Fraction(FPS))
    tl, link = p.timelines[0], new_id()
    v1, v2 = tl.video_tracks()[:2]
    a1 = tl.audio_tracks()[0]
    media = Clip(new_id(), "media", item.name, 0, FRAMES, media_id=item.id, link_id=link)
    colour = Clip(new_id(), "generator", "Colour", FRAMES // 2, FRAMES // 2, opacity=0.25,
                  generator=EffectInstance("generator.solid", {"color": (0.1, 0.6, 0.6, 1.0)}))
    for t in (replace(v1, clips=(media,)), replace(v2, clips=(colour,)), replace(a1, clips=(replace(media, id=new_id()),))):
        tl = replace_track(tl, t)
    return replace(p, media=(item,)).with_timeline(tl), tl.id


def read_back(path: Path) -> tuple[list[np.ndarray], float, float]:
    """Frames, and the length and loudest level of the sound."""
    import av

    with av.open(str(path)) as c:
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    with av.open(str(path)) as c:
        sound = [f.to_ndarray() for f in c.decode(audio=0)]
        rate = c.streams.audio[0].codec_context.sample_rate
    return frames, sum(s.shape[-1] for s in sound) / rate, max(float(np.abs(s).max()) for s in sound)


def run(report_path: str = "") -> int:
    """Everything, in order. Returns 0 when all of it worked."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if sys.platform == "win32":  # without a screen Qt does not look for the system's fonts by itself
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    r = Report()
    import av
    import PySide6

    from . import APP_NAME, __version__

    packed = "packaged app" if getattr(sys, "frozen", False) else "from source"
    r.say(f"{APP_NAME} {__version__} self-test, {packed}")
    r.say(f"{platform.platform()}, {platform.machine()}, Python {platform.python_version()}, Qt {PySide6.__version__}, "
          f"PyAV {av.__version__}, {os.cpu_count()} processor threads")
    state: dict = {}

    def window() -> str:
        from PySide6.QtWidgets import QApplication

        from .ui import theme
        from .ui.main_window import MainWindow

        state["app"] = app = QApplication.instance() or QApplication(["splicewell"])
        app.setApplicationName(f"{APP_NAME} self-test")  # its own settings, never the person's
        app.setOrganizationName(APP_NAME)
        theme.install(app)
        state["window"] = w = MainWindow()
        w.show()
        for page in w.page_buttons:
            w.show_page(page)
            app.processEvents()
        broken = [k for k, p in w.panels.items() if p is None]
        if broken:
            raise RuntimeError(f"panels that did not start: {', '.join(broken)}")
        if w.grab().isNull():
            raise RuntimeError("the window has no picture")
        return f"{len(w.page_buttons)} pages, {len(w.panels)} panels"

    def effects() -> str:
        from .effects import BUILTIN, registry

        n = len(registry.all_effects())
        if n < 1:
            raise RuntimeError("none found")
        return f"{n} from {len(BUILTIN)} modules"

    def gpu() -> str:
        import wgpu

        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        info = adapter.info
        return ", ".join(str(info.get(k)) for k in ("device", "adapter_type", "backend_type", "description") if info.get(k))

    def codecs() -> str:
        licence, options = ffmpeg_build()
        r.say(f"        FFmpeg {av.ffmpeg_version_info}, {licence}")
        r.say(f"        built with {options}")
        found = encoders()
        for group, (works, missing) in found.items():
            r.say(f"        {group}: {', '.join(works) or 'none'}" + (f" (not on this computer: {', '.join(missing)})" if missing else ""))
        lost = {"libx264", "aac", "libmp3lame", "flac"} - {n for works, _ in found.values() for n in works}
        if lost:
            raise RuntimeError(f"These do not work: {', '.join(sorted(lost))}")
        return "listed above"

    def sound() -> str:
        try:
            import sounddevice
        except (ImportError, OSError):
            raise  # the library is missing from this copy
        except Exception as e:  # it is there, but this computer has no sound server
            return f"PortAudio is here, but there is nothing to play on ({str(e).splitlines()[0]})"
        n = sum(d["max_output_channels"] > 0 for d in sounddevice.query_devices())
        return f"{sounddevice.get_portaudio_version()[1]}, {n} output devices"

    def draw(folder: Path) -> str:
        """Both ways of drawing give the same picture. Leaves the better one for the export."""
        from .engine.cpu import CpuRenderer
        from .engine.plan import plan_frame
        from .engine.select import make_renderer
        from .media.reader import MediaSource

        clip = folder / "clip.mp4"
        sample_clip(clip)
        state["project"], tid = sample_project(clip)
        project = state["project"]
        state["source"] = source = MediaSource()
        ways = [("processor", CpuRenderer(source))]
        best = make_renderer(source, "gpu")  # also when it is a slow one made of software, to test the shaders
        if not isinstance(best, CpuRenderer):
            ways.append((best.name, best))
        state["renderer"] = best
        pictures, speeds = [], []
        for name, renderer in ways:
            pictures.append(renderer.render(plan_frame(project, tid, 18), *SIZE))  # also builds the shaders
            t = time.perf_counter()
            for i in range(FRAMES):
                renderer.render(plan_frame(project, tid, i), 1920, 1080)
            speeds.append(f"{name} {FRAMES / (time.perf_counter() - t):.0f}")
        state["picture"] = np.clip(pictures[-1][..., :3] * 255, 0, 255)
        off = float(np.abs(pictures[-1] - pictures[0]).mean() * 255)
        if off > 2:
            raise RuntimeError(f"the graphics card draws something else than the processor, off by {off:.1f} of 255")
        return f"frames a second at 1920x1080: {', '.join(speeds)}"

    def export(folder: Path) -> str:
        from .export.exporter import export as write
        from .export.plan import ExportSettings

        project, tid = state["project"], state["project"].timelines[0].id
        out = folder / "export.mp4"
        write(project, tid, ExportSettings(str(out)), renderer=state["renderer"])
        frames, seconds, peak = read_back(out)
        off = np.abs(frames[18].astype(np.float32) - state["picture"]).mean() if len(frames) > 18 else 255.0
        if len(frames) != FRAMES or off > 4 or abs(seconds - 1) > 0.1 or not 0.15 < peak < 0.4:
            raise RuntimeError(f"{len(frames)} frames, picture off by {off:.1f} of 255, {seconds:.2f} s of sound at level {peak:.2f}")
        return f"{len(frames)} frames and the sound match what was asked for"

    r.check("Window", window)
    r.check("Effects", effects)
    try:
        r.say(f"ok      Graphics card: {gpu()}")
    except Exception as e:  # not a failure: the app then draws on the processor
        r.say(f"note    Graphics card: not used, {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
    r.check("Encoders", codecs)
    r.check("Sound output", sound)
    with tempfile.TemporaryDirectory(prefix="splicewell-test-", ignore_cleanup_errors=True) as d:
        r.check("Draw", lambda: draw(Path(d)))
        if "picture" in state:
            r.check("Export", lambda: export(Path(d)))
        if "source" in state:
            state["source"].close()
    w = state.pop("window", None)
    if w is not None:
        w.session.mark_saved("")
        w.close()
    r.say(f"Result: {'all good' if not r.failed else 'failed: ' + ', '.join(r.failed)}")
    if report_path:
        Path(report_path).write_text("\n".join(r.lines) + "\n", encoding="utf-8")
    return 1 if r.failed else 0
