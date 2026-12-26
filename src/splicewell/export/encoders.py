"""Every format we write, in one table: codecs, the encoders that make them, and the containers that take them.

A *codec* is what a person picks ("H.264"). An *encoder* is the code or chip that makes it. Hardware
encoders count as present only after one really encoded a frame here, because FFmpeg lists them
on machines that have no such chip.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

import av

log = logging.getLogger(__name__)
os.environ.setdefault("SVT_LOG", "1")  # the AV1 encoder prints its settings otherwise

QUALITIES = ("draft", "good", "high", "best")
QUALITY_LABELS = {"draft": "Draft", "good": "Good", "high": "High", "best": "Best"}
SPEEDS = ("fast", "balanced", "slow")
SPEED_LABELS = {"fast": "Fast", "balanced": "Balanced", "slow": "Slow, smaller files"}

# (bits, chroma, alpha) -> pixel format handed to the encoder
Formats = dict[tuple[int, str, bool], str]


def _planar(*keys: tuple[int, str]) -> Formats:
    return {(b, c, False): f"yuv{c}p" + ("" if b == 8 else f"{b}le") for b, c in keys}


@dataclass(frozen=True, slots=True)
class Encoder:
    id: str  # FFmpeg's name
    label: str  # who makes it: "Software", "NVIDIA"
    formats: Formats
    hardware: bool = False
    levels: tuple[float, float, float, float] = (28, 23, 18, 14)  # for QUALITIES, in its own scale
    quality: Callable[[float], dict[str, str]] = lambda q: {"crf": f"{q:g}"}
    speeds: tuple[dict[str, str], dict[str, str], dict[str, str]] = ({}, {}, {})
    base: dict[str, str] = field(default_factory=dict)  # always set
    bitrate: dict[str, str] = field(default_factory=dict)  # set when a bit rate is asked for
    range_hint: str = ""  # how the number runs, for the advanced field


@dataclass(frozen=True, slots=True)
class Codec:
    id: str
    label: str
    note: str
    encoders: tuple[Encoder, ...]  # best first; software is the last resort
    profiles: tuple[tuple[str, str, dict[str, str], tuple[int, str, bool]], ...] = ()  # id, label, options, format key
    tag: dict[str, str] = field(default_factory=dict)  # container -> four letter code
    lossless: bool = False
    fixed_rate: bool = False  # the profile sets the data rate: no quality choice
    intra: bool = False
    matrix: str = "bt709"
    full_range: bool = False
    bpp: tuple[float, float, float, float] = (0.03, 0.06, 0.12, 0.25)  # bits per pixel at each quality, for estimates


def _none(_q: float) -> dict[str, str]:
    return {}


def _scale(q: float) -> dict[str, str]:
    return {"flags": "+qscale", "global_quality": str(int(q * 118))}  # 118 is FF_QP2LAMBDA


def _nv(q: float) -> dict[str, str]:
    return {"rc": "vbr", "cq": f"{q:g}", "b": "0"}


def _qsv(q: float) -> dict[str, str]:
    return {"global_quality": f"{q:.0f}"}


def _amf(q: float) -> dict[str, str]:
    return {"rc": "cqp", "qp_i": f"{q:.0f}", "qp_p": f"{q + 2:.0f}"}


NV_SPEED = ({"preset": "p2"}, {"preset": "p5"}, {"preset": "p7", "multipass": "qres"})
NV_BASE = {"tune": "hq", "spatial-aq": "1"}
QSV_SPEED = ({"preset": "veryfast"}, {"preset": "medium"}, {"preset": "slower"})
AMF_SPEED = ({"quality": "speed"}, {"quality": "balanced"}, {"quality": "quality"})
F420 = _planar((8, "420"))
HW10 = {(8, "420", False): "yuv420p", (10, "420", False): "p010le"}
NV12 = {(8, "420", False): "nv12", (10, "420", False): "p010le"}
NV422 = {**HW10, (8, "422", False): "nv16", (10, "422", False): "p210le"}
ALL_YUV = _planar((8, "420"), (8, "422"), (8, "444"), (10, "420"), (10, "422"), (10, "444"))


def _x26(name: str) -> tuple[dict[str, str], ...]:
    return tuple({"preset": p} for p in ("veryfast", "medium", "slow"))


CODECS: dict[str, Codec] = {c.id: c for c in (
    Codec("h264", "H.264", "Plays everywhere", (
        Encoder("h264_nvenc", "NVIDIA", F420, True, (31, 26, 21, 17), _nv, NV_SPEED, NV_BASE, {"rc": "vbr"}, "0 best to 51"),
        Encoder("h264_videotoolbox", "Apple", F420, True, (45, 58, 70, 82), _scale, range_hint="100 best to 1"),
        Encoder("h264_amf", "AMD", F420, True, (30, 25, 20, 16), _amf, AMF_SPEED, {}, {"rc": "vbr_peak"}, "0 best to 51"),
        Encoder("h264_qsv", "Intel", {(8, "420", False): "nv12"}, True, (31, 26, 21, 17), _qsv, QSV_SPEED, range_hint="1 best to 51"),
        Encoder("libx264", "Software", ALL_YUV, speeds=_x26("x264"), range_hint="0 best to 51"),
    ), bpp=(0.025, 0.05, 0.11, 0.24)),
    Codec("hevc", "H.265", "Smaller than H.264, plays on most newer devices", (
        Encoder("hevc_nvenc", "NVIDIA", NV422, True, (33, 28, 23, 19), _nv, NV_SPEED, NV_BASE, {"rc": "vbr"}, "0 best to 51"),
        Encoder("hevc_videotoolbox", "Apple", HW10, True, (40, 52, 65, 78), _scale, range_hint="100 best to 1"),
        Encoder("hevc_amf", "AMD", NV12, True, (32, 27, 22, 18), _amf, AMF_SPEED, {}, {"rc": "vbr_peak"}, "0 best to 51"),
        Encoder("hevc_qsv", "Intel", NV12, True, (32, 27, 22, 18), _qsv, QSV_SPEED, range_hint="1 best to 51"),
        Encoder("libx265", "Software", ALL_YUV, levels=(30, 25, 20, 16), speeds=_x26("x265"),
                base={"x265-params": "log-level=error"}, range_hint="0 best to 51"),
    ), tag={"mp4": "hvc1", "mov": "hvc1"}, bpp=(0.015, 0.032, 0.07, 0.15)),
    Codec("av1", "AV1", "Smallest files, plays in browsers and on recent devices", (
        Encoder("av1_nvenc", "NVIDIA", HW10, True, (44, 37, 30, 23), _nv, NV_SPEED, NV_BASE, {"rc": "vbr"}, "0 best to 63"),
        Encoder("av1_amf", "AMD", NV12, True, (150, 110, 75, 45), _amf, AMF_SPEED, {}, {"rc": "vbr_peak"}, "0 best to 255"),
        Encoder("av1_qsv", "Intel", NV12, True, (40, 34, 28, 22), _qsv, QSV_SPEED, range_hint="1 best to 63"),
        Encoder("libsvtav1", "Software", _planar((8, "420"), (10, "420")), levels=(46, 36, 27, 20),
                speeds=({"preset": "10"}, {"preset": "8"}, {"preset": "5"}), range_hint="1 best to 63"),
    ), bpp=(0.012, 0.025, 0.055, 0.12)),
    Codec("vp9", "VP9", "For web pages, can keep transparency", (
        Encoder("libvpx-vp9", "Software", {**_planar((8, "420"), (8, "422"), (8, "444")), (8, "420", True): "yuva420p"}, levels=(42, 33, 25, 18),
                quality=lambda q: {"crf": f"{q:g}", "b": "0"},
                speeds=({"cpu-used": "6"}, {"cpu-used": "4"}, {"cpu-used": "2"}),
                base={"deadline": "good", "row-mt": "1", "tile-columns": "2", "frame-parallel": "0"}, range_hint="0 best to 63"),
    ), bpp=(0.016, 0.035, 0.075, 0.16)),
    Codec("prores", "ProRes", "Fast to edit again, large files", (
        Encoder("prores_ks", "Software", {**_planar((10, "422"), (10, "444")), (10, "444", True): "yuva444p10le"}, quality=_none),
    ), profiles=(
        ("proxy", "Proxy", {"profile": "proxy"}, (10, "422", False)), ("lt", "LT", {"profile": "lt"}, (10, "422", False)),
        ("standard", "422", {"profile": "standard"}, (10, "422", False)), ("hq", "422 HQ", {"profile": "hq"}, (10, "422", False)),
        ("4444", "4444, keeps transparency", {"profile": "4444", "alpha_bits": "16"}, (10, "444", True)),
    ), fixed_rate=True, intra=True),
    Codec("dnxhr", "DNxHR", "Fast to edit again, large files", (
        Encoder("dnxhd", "Software", _planar((8, "422"), (10, "422"), (10, "444")), quality=_none),
    ), profiles=(
        ("lb", "LB", {"profile": "dnxhr_lb"}, (8, "422", False)), ("sq", "SQ", {"profile": "dnxhr_sq"}, (8, "422", False)),
        ("hq", "HQ", {"profile": "dnxhr_hq"}, (8, "422", False)), ("hqx", "HQX", {"profile": "dnxhr_hqx"}, (10, "422", False)),
        ("444", "444", {"profile": "dnxhr_444"}, (10, "444", False)),
    ), fixed_rate=True, intra=True),
    Codec("ffv1", "FFV1", "Loses nothing, very large files", (
        Encoder("ffv1", "Software", {**ALL_YUV, (10, "444", True): "yuva444p10le", (8, "444", True): "yuva444p"},
                quality=_none, base={"level": "3", "slices": "16", "slicecrc": "1", "coder": "1", "context": "1", "g": "1"}),
    ), lossless=True, fixed_rate=True, intra=True),
    Codec("mjpeg", "Motion JPEG", "Old and simple, plays on almost anything", (
        Encoder("mjpeg", "Software", _planar((8, "420"), (8, "422"), (8, "444")), levels=(12, 6, 3, 2),
                quality=_scale, range_hint="1 best to 31"),
    ), intra=True, matrix="bt601", full_range=True, bpp=(0.5, 0.9, 1.6, 2.2)),
    Codec("gif", "GIF", "Short silent loops, 256 colours", (
        Encoder("gif", "Software", {(8, "444", False): "rgb24", (8, "444", True): "rgba"}, quality=_none),
    ), fixed_rate=True, intra=True),
    Codec("webp", "Animated WebP", "Short silent loops, better than GIF", (
        Encoder("libwebp_anim", "Software", {(8, "444", True): "bgra", (8, "420", False): "yuv420p", (8, "420", True): "yuva420p"}, levels=(50, 70, 85, 95),
                quality=lambda q: {"quality": f"{q:g}"}, range_hint="100 best to 0"),
    ), matrix="bt601", bpp=(0.12, 0.2, 0.35, 0.6)),
    Codec("png", "PNG pictures", "One file for each frame, loses nothing", (
        Encoder("png", "Software", {(8, "444", False): "rgb24", (8, "444", True): "rgba", (16, "444", False): "rgb48be", (16, "444", True): "rgba64be"},
                quality=_none, base={"pred": "mixed", "compression_level": "4"}),
    ), lossless=True, fixed_rate=True, intra=True),
    Codec("tiff", "TIFF pictures", "One file for each frame, loses nothing", (
        Encoder("tiff", "Software", {(8, "444", False): "rgb24", (8, "444", True): "rgba", (16, "444", False): "rgb48le", (16, "444", True): "rgba64le"},
                quality=_none, base={"compression_algo": "lzw"}),
    ), lossless=True, fixed_rate=True, intra=True),
    Codec("jpeg", "JPEG pictures", "One small file for each frame", (
        Encoder("mjpeg", "Software", _planar((8, "420"), (8, "422"), (8, "444")), levels=(12, 6, 3, 2),
                quality=_scale, range_hint="1 best to 31"),
    ), intra=True, matrix="bt601", full_range=True, bpp=(0.5, 0.9, 1.6, 2.2)),
)}
PICTURES = ("png", "tiff", "jpeg")  # written as separate files


@dataclass(frozen=True, slots=True)
class SoundCodec:
    id: str
    label: str
    encoder: str
    rates: tuple[int, ...] = ()  # () takes any
    lossy: bool = False
    bit_rate: int = 0  # default
    bits: int = 0  # for a sample, where nothing is lost
    options: dict[str, str] = field(default_factory=dict)


SOUND: dict[str, SoundCodec] = {c.id: c for c in (
    SoundCodec("aac", "AAC", "aac", (8000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000), True, 256_000),
    SoundCodec("opus", "Opus", "libopus", (48000, 24000, 16000), True, 160_000),
    SoundCodec("mp3", "MP3", "libmp3lame", (32000, 44100, 48000), True, 256_000),
    SoundCodec("pcm16", "Uncompressed 16 bit", "pcm_s16le", bits=16),
    SoundCodec("pcm24", "Uncompressed 24 bit", "pcm_s24le", bits=24),
    SoundCodec("pcm32f", "Uncompressed 32 bit float", "pcm_f32le", bits=32),
    SoundCodec("flac", "FLAC, loses nothing", "flac", bits=24),
    SoundCodec("alac", "Apple Lossless", "alac", bits=24),
)}


@dataclass(frozen=True, slots=True)
class Container:
    id: str
    label: str
    ext: str
    muxer: str  # "" writes separate picture files
    video: tuple[str, ...]
    sound: tuple[str, ...]
    subtitles: str = ""  # codec for a soft track
    chapters: bool = False
    timecode: bool = False


CONTAINERS: dict[str, Container] = {c.id: c for c in (
    Container("mp4", "MP4", ".mp4", "mp4", ("h264", "hevc", "av1", "vp9"), ("aac", "opus", "mp3", "flac", "alac"), "mov_text", True, True),
    Container("mov", "QuickTime MOV", ".mov", "mov", ("h264", "hevc", "prores", "dnxhr", "mjpeg"), ("aac", "pcm16", "pcm24", "pcm32f", "alac"), "mov_text", True, True),
    Container("mkv", "Matroska MKV", ".mkv", "matroska", ("h264", "hevc", "av1", "vp9", "prores", "ffv1", "mjpeg"),
              ("aac", "opus", "flac", "mp3", "pcm16", "pcm24", "pcm32f"), "subrip", True, True),
    Container("webm", "WebM", ".webm", "webm", ("vp9", "av1"), ("opus",), "webvtt", True),
    Container("mxf", "MXF", ".mxf", "mxf", ("dnxhr",), ("pcm16", "pcm24"), timecode=True),
    Container("gif", "GIF", ".gif", "gif", ("gif",), ()),
    Container("webp", "WebP", ".webp", "webp", ("webp",), ()),
    Container("png", "PNG", ".png", "", ("png",), ()),
    Container("tiff", "TIFF", ".tif", "", ("tiff",), ()),
    Container("jpeg", "JPEG", ".jpg", "", ("jpeg",), ()),
    Container("wav", "WAV", ".wav", "wav", (), ("pcm24", "pcm16", "pcm32f")),
    Container("flac", "FLAC", ".flac", "flac", (), ("flac",)),
    Container("mp3", "MP3", ".mp3", "mp3", (), ("mp3",)),
    Container("m4a", "M4A", ".m4a", "ipod", (), ("aac", "alac"), chapters=True),
    Container("ogg", "Ogg", ".ogg", "ogg", (), ("opus",), chapters=True),
)}
_ALIASES = {"matroska": "mkv", "quicktime": "mov", "jpg": "jpeg", "tif": "tiff"}


def container(name: str) -> Container:
    c = CONTAINERS.get(_ALIASES.get(name, name))
    if c is None:
        raise KeyError(name)
    return c


def keeps_alpha(codec_id: str, container_id: str) -> bool:
    """Some encoder here takes transparency and the file can carry it. MP4 drops VP9's."""
    if codec_id == "vp9" and container_id not in ("webm", "mkv"):
        return False
    return any(k[2] for e in CODECS[codec_id].encoders for k in e.formats)


def container_for_path(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    ext = {".jpeg": ".jpg", ".tiff": ".tif"}.get(ext, ext)
    return next((c.id for c in CONTAINERS.values() if c.ext == ext), "")


# ---------------------------------------------------------------- what this machine can do

_lock = threading.Lock()
_works: dict[tuple[str, str], bool] = {}


def find(name: str) -> tuple[Codec, Encoder | None]:
    """A codec by its own id ("h264", no encoder chosen) or by an encoder's ("libx264", "h264_nvenc")."""
    if name in CODECS:
        return CODECS[name], None
    for c in CODECS.values():
        for e in c.encoders:
            if e.id == name:
                return c, e
    raise KeyError(name)


def find_sound(name: str) -> SoundCodec:
    for c in SOUND.values():
        if name in (c.id, c.encoder):
            return c
    raise KeyError(name)


def present(encoder_id: str) -> bool:
    """FFmpeg was built with it."""
    try:
        av.Codec(encoder_id, "w")
    except ValueError:
        return False
    return True


def _try(e: Encoder, pix_fmt: str) -> bool:
    """Encode a few grey frames for real."""
    try:
        ctx = av.CodecContext.create(e.id, "w")
        ctx.width, ctx.height, ctx.pix_fmt = 640, 368, pix_fmt
        ctx.framerate, ctx.time_base = Fraction(30), Fraction(1, 30)
        if find(e.id)[0].full_range:
            ctx.color_range = 2
        ctx.options = {**e.base, **e.speeds[1], **e.quality(e.levels[1])}
        n = 0
        for i in range(3):
            f = av.VideoFrame(640, 368, pix_fmt)
            for p in f.planes:
                p.update(bytes([128]) * p.buffer_size)
            f.pts, f.time_base = i, Fraction(1, 30)
            n += len(ctx.encode(f))
        return n + len(ctx.encode(None)) > 0
    except (av.error.FFmpegError, OSError, ValueError, MemoryError):
        return False


def works(e: Encoder, pix_fmt: str = "") -> bool:
    """Software: it is in this FFmpeg. Hardware: it has just encoded something here. Remembered, thread safe."""
    if not e.hardware:
        return present(e.id)
    pix_fmt = pix_fmt or next(iter(e.formats.values()))
    with _lock:
        key = (e.id, pix_fmt)
        if key not in _works:
            _works[key] = present(e.id) and _try(e, pix_fmt)
            if _works[key]:
                log.info("Hardware encoder %s works with %s", e.id, pix_fmt)
        return _works[key]


def checked(e: Encoder) -> bool | None:
    """The answer if it is known already, else None. Never slow, for the window."""
    if not e.hardware:
        return present(e.id)
    return next((v for (i, _), v in _works.items() if i == e.id), None)


def forget(encoder_id: str) -> None:
    """An encoder failed in real use: stop offering it until the next start."""
    with _lock:
        for e in (e for c in CODECS.values() for e in c.encoders if e.id == encoder_id):
            for f in e.formats.values():
                _works[encoder_id, f] = False


def check_all() -> dict[str, bool]:
    """Try every hardware encoder. Takes up to a few seconds the first time."""
    return {e.id: works(e) for c in CODECS.values() for e in c.encoders if e.hardware}


def available(codec_id: str) -> list[Encoder]:
    """Encoders of a codec known to work here. Hardware appears once ``check_all`` has run."""
    return [e for e in CODECS[codec_id].encoders if checked(e)]


def software(codec: Codec) -> Encoder | None:
    return next((e for e in codec.encoders if not e.hardware and present(e.id)), None)


def choose(codec: Codec, key: tuple[int, str, bool], hardware: bool) -> Encoder | None:
    """The encoder "Automatic" stands for: a working chip that takes this pixel format, else software."""
    for e in codec.encoders:
        if key in e.formats and (hardware or not e.hardware) and works(e, e.formats[key]):
            return e
    return software(codec)


# ---------------------------------------------------------------- settings to options


def options_for(e: Encoder, quality: str = "high", speed: str = "balanced", level: float | None = None, bit_rate: int = 0) -> dict[str, str]:
    """Encoder options for a quality step, an exact ``level`` in the encoder's own scale, or a bit rate."""
    opts = {**e.base, **e.speeds[SPEEDS.index(speed)]}
    if bit_rate:
        opts.update(e.bitrate)
        if e.id not in ("libsvtav1", "mjpeg", "libwebp_anim"):
            opts.update({"maxrate": str(bit_rate * 3 // 2), "bufsize": str(bit_rate * 2)})
    else:
        opts.update(e.quality(e.levels[QUALITIES.index(quality)] if level is None else level))
    return opts


# Megabits a second at 1920 x 1080 and 30 frames for codecs whose profile sets the rate.
FIXED_MBPS = {
    ("prores", "proxy"): 45, ("prores", "lt"): 102, ("prores", "standard"): 147, ("prores", "hq"): 220, ("prores", "4444"): 330,
    ("dnxhr", "lb"): 45, ("dnxhr", "sq"): 145, ("dnxhr", "hq"): 220, ("dnxhr", "hqx"): 220, ("dnxhr", "444"): 440,
}


def video_bits_per_second(codec: Codec, w: int, h: int, fps: float, quality: str, profile: str, key: tuple[int, str, bool]) -> float:
    """A rough guess, for the size estimate."""
    px = w * h * fps
    if (codec.id, profile) in FIXED_MBPS:
        return FIXED_MBPS[codec.id, profile] * 1e6 * px / (1920 * 1080 * 30)
    bits, chroma, alpha = key
    planes = {"420": 1.5, "422": 2.0, "444": 3.0}[chroma] + (0.3 if alpha else 0)
    if codec.lossless:
        return px * planes * bits * (0.45 if codec.id == "ffv1" else 0.55)
    if codec.id == "gif":
        return px * 3.5
    return px * codec.bpp[QUALITIES.index(quality)] * planes / 1.5
