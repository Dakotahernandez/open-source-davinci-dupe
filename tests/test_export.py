import contextlib
import json
import os
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from helpers import beep_times, decode_file, project_with, read_number
from splicewell.export import encoders as enc
from splicewell.export.convert import LAYOUTS, to_frame
from splicewell.export.exporter import ExportCancelled, ExportError, ExportSettings, explain, export
from splicewell.export.plan import framing, missing_media, output_size, prepare, split_ranges
from splicewell.model import (
    Clip,
    EffectInstance,
    Marker,
    Track,
    new_id,
    new_project,
    new_timeline,
    replace_track,
)

FFMPEG, FFPROBE = "/usr/local/bin/ffmpeg", "/usr/local/bin/ffprobe"
needs_ffmpeg = pytest.mark.skipif(not (os.path.exists(FFMPEG) and os.path.exists(FFPROBE)), reason="needs the ffmpeg tools")
PATCHES = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (0, 0, 0), (0.5, 0.5, 0.5), (0.75, 0.25, 0.5), (0.1, 0.6, 0.9)]


def solid(color, start, n):
    return Clip(new_id(), "generator", "Colour", start, n, generator=EffectInstance("generator.solid", {"color": (*color, 1.0)}))


def patches(n=4, **kw):
    """A timeline that shows each patch for ``n`` frames. No media, no sound."""
    p = new_project(width=256, height=144, **kw)
    tl = p.timelines[0]
    v = replace(tl.video_tracks()[0], clips=tuple(solid(c, i * n, n) for i, c in enumerate(PATCHES)))
    tl = replace_track(tl, v)
    return p.with_timeline(tl), tl.id


def ffprobe(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-count_frames", "-show_streams", "-show_format", "-show_chapters", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def ffmpeg_rgb(path, w, h, pix="rgb48le"):
    """Decode with the ffmpeg tool, which converts by the file's own colour tags."""
    r = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-sws_flags", "accurate_rnd+full_chroma_int+bicubic",
                        "-f", "rawvideo", "-pix_fmt", pix, "-"], capture_output=True, check=True)
    n = 4 if "a" in pix else 3
    return np.frombuffer(r.stdout, "<u2" if "le" in pix else np.uint8).reshape(-1, h, w, n) / (65535 if "le" in pix else 255)


# ---------------------------------------------------------------- pixels


@pytest.mark.parametrize("fmt", [f for f, l in LAYOUTS.items() if l.family == "yuv" and l.bits < 12])
@pytest.mark.parametrize("full", [False, True])
def test_conversion_is_exact(fmt, full):
    lay = LAYOUTS[fmt]
    rng = np.random.default_rng(3)
    px = rng.random((4, 4, 4)).astype(np.float32)
    img = np.repeat(np.repeat(px, 8, 0), 8, 1)
    if not lay.alpha:
        img[..., 3] = 1
    f = to_frame(img, fmt, "bt709", full)
    r, g, b = (img[4::8, 4::8, k].astype(float) for k in range(3))
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    u, v = (b - y) / 1.8556, (r - y) / 1.5748
    k, top = 2 ** (lay.bits - 8), 2**lay.bits - 1
    want = [y * top, u * top + 128 * k, v * top + 128 * k] if full else [y * 219 * k + 16 * k, u * 224 * k + 128 * k, v * 224 * k + 128 * k]
    want.append(img[4::8, 4::8, 3] * top)
    for i, p in enumerate(f.planes):
        a = np.frombuffer(p, np.uint8 if lay.bits == 8 else "<u2").reshape(p.height, -1)[:, : p.width]
        sy, sx = p.height // 4, p.width // 4
        assert np.abs(a[sy // 2 :: sy, sx // 2 :: sx] - want[i]).max() <= 0.51


@pytest.mark.parametrize("fmt", ["rgb24", "bgra", "rgb48be", "rgba64le", "gbrp10le", "gbrap16le"])
def test_other_layouts_survive_a_round_trip(fmt):
    img = np.zeros((32, 48, 4), np.float32)
    img[...] = (0.8, 0.4, 0.2, 1.0)
    f = to_frame(img, fmt)
    back = f.reformat(format="rgb24", src_colorspace=1, dst_colorspace=1).to_ndarray()
    assert np.abs(back[8:-8, 8:-8].astype(int) - (204, 102, 51)).max() <= 2


def test_interleaved_chroma_matches_planar():
    img = np.random.default_rng(1).random((34, 48, 4)).astype(np.float32)
    for semi, planar, shift in (("nv12", "yuv420p", 0), ("p010le", "yuv420p10le", 6), ("nv16", "yuv422p", 0), ("p210le", "yuv422p10le", 6)):
        dt = np.uint8 if not shift else np.uint16
        read = lambda f, i, w, dt=dt: np.frombuffer(f.planes[i], dt).reshape(f.planes[i].height, -1)[:, :w]  # noqa: E731
        a, b = to_frame(img, semi), to_frame(img, planar)
        assert (read(a, 0, 48) >> shift == read(b, 0, 48)).all()
        assert (read(a, 1, 48)[:, 0::2] >> shift == read(b, 1, 24)).all() and (read(a, 1, 48)[:, 1::2] >> shift == read(b, 2, 24)).all()


def test_transparent_pictures_go_over_black_when_the_format_has_no_alpha():
    img = np.ones((8, 8, 4), np.float32)
    img[..., 3] = 0.5
    assert to_frame(img, "rgb24").to_ndarray()[0, 0, 0] == 128
    out = to_frame(img, "rgba").to_ndarray()
    assert out[0, 0, 0] == 255 and out[0, 0, 3] == 128


@needs_ffmpeg
@pytest.mark.parametrize("codec,box,depth,chroma,profile,tolerance", [
    ("libx264", "mp4", 8, "420", "", 2), ("libx264", "mov", 10, "422", "", 1.5), ("libx264", "mp4", 8, "444", "", 2), ("libx265", "mp4", 10, "420", "", 1.5),
    ("libsvtav1", "mp4", 10, "420", "", 1.5), ("vp9", "webm", 8, "420", "", 2), ("prores", "mov", 10, "422", "hq", 1.5),
    ("dnxhr", "mov", 10, "422", "hqx", 1.5), ("ffv1", "mkv", 10, "444", "", 1.5), ("mjpeg", "mov", 8, "420", "", 3),
])
def test_colours_and_tags(tmp_path, codec, box, depth, chroma, profile, tolerance):
    p, tid = patches()
    out = tmp_path / f"out{enc.CONTAINERS[box].ext}"
    export(p, tid, ExportSettings(str(out), box, codec, "", bit_depth=depth, chroma=chroma, profile=profile, quality="best", speed="fast"))
    v = ffprobe(out)["streams"][0]
    assert (v["width"], v["height"], int(v["nb_read_frames"])) == (256, 144, 32)
    assert v["color_primaries"] == v["color_transfer"] == "bt709"
    if codec != "mjpeg":
        assert v["color_space"] == "bt709" and v.get("color_range", "tv") == "tv"
    got = ffmpeg_rgb(out, 256, 144)
    for i, c in enumerate(PATCHES):
        mid = got[i * 4 + 2, 40:100, 60:200].reshape(-1, 3)
        assert np.abs(mid.mean(0) - c).max() * 255 <= tolerance, (i, c, mid.mean(0))


@needs_ffmpeg
def test_full_range_is_tagged_and_right(tmp_path):
    p, tid = patches()
    out = tmp_path / "out.mp4"
    export(p, tid, ExportSettings(str(out), audio_codec="", full_range=True, quality="best"))
    assert ffprobe(out)["streams"][0]["color_range"] == "pc"
    got = ffmpeg_rgb(out, 256, 144)
    assert np.abs(got[22, 72, 128] - 0.5).max() * 255 <= 2


# ---------------------------------------------------------------- transparency


@needs_ffmpeg
@pytest.mark.parametrize("codec,box", [("prores", "mov"), ("vp9", "webm"), ("ffv1", "mkv"), ("png", "png"), ("tiff", "tiff")])
def test_alpha_survives(tmp_path, codec, box):
    p = new_project(width=128, height=72)
    tl = p.timelines[0]
    c = replace(solid((1, 0.5, 0), 0, 3), opacity=0.5)
    c = replace(c, transform=replace(c.transform, crop_left=0.5))
    p = p.with_timeline(replace_track(tl, replace(tl.tracks[0], clips=(c,))))
    out = tmp_path / f"out{enc.CONTAINERS[box].ext}"
    done = export(p, tl.id, ExportSettings(str(out), box, codec, "", alpha=True, bit_depth=16 if codec in ("png", "tiff") else 8, profile="4444" if codec == "prores" else "", quality="best"))
    path = done if os.path.isfile(done) else str(Path(done) / "out_00002.png" if box == "png" else Path(done) / "out_00002.tif")
    cmd = [FFMPEG, "-v", "error", *(["-c:v", "libvpx-vp9"] if codec == "vp9" else []), "-i", path, "-f", "rawvideo", "-pix_fmt", "rgba", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, 72, 128, 4)[-1]
    assert a[36, 20, 3] <= 1 and abs(int(a[36, 100, 3]) - 128) <= 2
    assert np.abs(a[36, 100, :3].astype(int) - (255, 128, 0)).max() <= 3


# ---------------------------------------------------------------- time


@pytest.mark.parametrize("box,sound", [("mp4", "aac"), ("mov", "pcm24"), ("mkv", "opus")])
def test_frames_and_beeps(clips, tmp_path, box, sound):
    p, tid = project_with([clips["a"], clips["b"]], frames=36, width=320, height=180)
    out = tmp_path / f"o.{box}"
    export(p, tid, ExportSettings(str(out), box, audio_codec=sound, speed="fast"))
    frames, snd, rate = decode_file(out)
    assert [read_number(f) for f in frames] == list(range(36)) + list(range(1000, 1036))
    start = 0.0
    with av.open(str(out)) as c:
        a = next(c.decode(audio=0))
        start = float(a.pts * a.time_base)
    # Opus and AAC decoders that keep their run-in give the first sample a time before zero.
    assert np.allclose(np.array(beep_times(snd, rate)) + start, [0.5, 1.0, 2.0, 2.5], atol=0.004)


@needs_ffmpeg
def test_durations_are_exact(clips, tmp_path):
    p, tid = project_with([clips["a"]], frames=47, width=320, height=180, fps=Fraction(30000, 1001))
    out = tmp_path / "o.mp4"
    export(p, tid, ExportSettings(str(out), speed="fast"))
    info = ffprobe(out)
    v, a = info["streams"]
    want = 47 * 1001 / 30000
    assert int(v["nb_read_frames"]) == 47 and v["avg_frame_rate"] == "30000/1001"
    assert abs(float(v["duration"]) - want) < 1e-4 and abs(float(a["duration"]) - want) < 0.001
    assert float(v["start_time"]) == float(a["start_time"]) == 0


@pytest.mark.parametrize("fps,want", [(12, list(range(0, 48, 2))), (48, [i // 2 for i in range(96)])])
def test_other_frame_rates(clips, tmp_path, fps, want):
    p, tid = project_with([clips["a"]], frames=48, width=320, height=180)
    out = tmp_path / "o.mp4"
    export(p, tid, ExportSettings(str(out), fps=Fraction(fps), speed="fast"))
    frames, snd, rate = decode_file(out)
    assert [read_number(f) for f in frames] == want
    assert np.allclose(beep_times(snd, rate), [0.5, 1.0, 1.5], atol=0.004)


def test_range_and_sample_rate(clips, tmp_path):
    p, tid = project_with([clips["a"]], frames=48, width=320, height=180)
    out = tmp_path / "o.mp4"
    export(p, tid, ExportSettings(str(out), start=6, end=30, sample_rate=44100, speed="fast"))
    frames, snd, rate = decode_file(out)
    assert [read_number(f) for f in frames] == list(range(6, 30)) and rate == 44100
    assert np.allclose(beep_times(snd, rate), [0.25, 0.75], atol=0.004)
    assert len(snd) == 44100


# ---------------------------------------------------------------- size


def test_sizes():
    wide, tall = new_timeline(width=1920, height=1080), new_timeline(width=1080, height=1920)
    s = ExportSettings("x")
    assert output_size(wide, replace(s, short_side=720)) == (1280, 720)
    assert output_size(tall, replace(s, short_side=720)) == (720, 1280)
    assert output_size(wide, replace(s, width=1000)) == (1000, 562)
    assert output_size(new_timeline(width=1921, height=1081), s) == (1920, 1080)
    f = framing(wide, 1080, 1920, "fit")
    assert (f.rw, f.rh) == (1080, 608)
    f = framing(wide, 1080, 1920, "fill")
    assert f.rh == 1920 and f.rw > 1080
    f = framing(new_timeline(width=1921, height=1081), 1920, 1080, "fit")
    assert (f.rw, f.rh) == (1921, 1081)


def test_fit_and_fill(tmp_path):
    p, tid = patches(1)
    for fit, edge in (("fit", 0), ("fill", 255)):
        out = tmp_path / f"{fit}.png"
        done = export(p, tid, ExportSettings(str(out), "png", "png", "", width=100, height=200, fit=fit, start=3, end=4))
        img = av.open(done).decode(video=0).__next__().to_ndarray(format="rgb24")
        assert img.shape == (200, 100, 3) and img[5, 50, 0] == edge and img[100, 50, 0] == 255


def test_odd_timeline_sizes(tmp_path):
    p = new_project(width=321, height=181)
    tl = p.timelines[0]
    p = p.with_timeline(replace_track(tl, replace(tl.tracks[0], clips=(solid((0.5, 0.5, 0.5), 0, 3),))))
    export(p, tl.id, ExportSettings(str(tmp_path / "o.mp4")))
    frames, _, _ = decode_file(tmp_path / "o.mp4")
    assert len(frames) == 3 and frames[0].shape == (180, 320, 3)


# ---------------------------------------------------------------- other kinds of file


def test_gif(clips, tmp_path):
    p, tid = project_with([clips["a"]], frames=24, width=320, height=180)
    out = tmp_path / "o.gif"
    export(p, tid, ExportSettings(str(out), "gif", "gif", "", fps=Fraction(12)))
    frames, _, _ = decode_file(out)
    assert [read_number(f) for f in frames] == list(range(0, 24, 2))
    assert sorted(os.listdir(tmp_path)) == ["o.gif"]


def test_picture_sequence(clips, tmp_path):
    p, tid = project_with([clips["a"]], frames=6, width=320, height=180)
    for box in ("png", "jpeg", "tiff"):
        ext = enc.CONTAINERS[box].ext
        done = export(p, tid, ExportSettings(str(tmp_path / f"shot{box}{ext}"), box, box, ""))
        files = sorted(os.listdir(done))
        assert files == [f"shot{box}_{i:05d}{ext}" for i in range(1, 7)]
        with av.open(os.path.join(done, files[4])) as c:
            assert read_number(next(c.decode(video=0)).to_ndarray(format="rgb24")) == 4


@pytest.mark.parametrize("box,sound", [("wav", "pcm24"), ("wav", "pcm32f"), ("flac", "flac"), ("mp3", "mp3"), ("m4a", "aac"), ("m4a", "alac"), ("ogg", "opus")])
def test_sound_only(clips, tmp_path, box, sound):
    p, tid = project_with([clips["a"]], frames=48, width=320, height=180)
    out = tmp_path / f"o.{box}"
    export(p, tid, ExportSettings(str(out), box, "h264", sound))
    frames, snd, rate = decode_file(out)
    assert not frames and np.allclose(beep_times(snd, rate), [0.5, 1.0, 1.5], atol=0.03 if box in ("mp3", "ogg") else 0.004)
    assert abs(len(snd) / rate - 2) < 0.06
    if sound in ("pcm24", "pcm32f", "flac", "alac"):
        assert len(snd) == 96000


@needs_ffmpeg
def test_titles_chapters_timecode_and_subtitles(clips, tmp_path):
    p, tid = project_with([clips["a"]], frames=48, width=320, height=180, start_timecode="01:00:00:00")
    tl = p.timelines[0]
    subs = Track(new_id(), "subtitle", "S1", (Clip(new_id(), "subtitle", "s", 6, 12, text="Hello\n\nthere"), Clip(new_id(), "subtitle", "s", 24, 12, text="Üben")))
    tl = replace(tl, tracks=tl.tracks + (subs,), markers=(Marker(24, "Second half"),))
    p = p.with_timeline(tl)
    for box in ("mp4", "mkv", "mov"):
        out = tmp_path / f"o.{box}"
        export(p, tid, ExportSettings(str(out), box, audio_codec="aac", title="My film", chapters=True, timecode=True, subtitles="soft", speed="fast"))
        info = ffprobe(out)
        assert info["format"]["tags"]["title"] == "My film"
        assert [(c["tags"]["title"], float(c["start_time"])) for c in info["chapters"]] == [("Start", 0.0), ("Second half", 1.0)]
        assert "01:00:00:00" in json.dumps(info)
        got = subprocess.run([FFMPEG, "-v", "error", "-copyts", "-i", str(out), "-map", "0:s", "-f", "srt", "-"], capture_output=True, text=True, check=True).stdout
        assert "00:00:00,250 --> 00:00:00,750\nHello" in got and "00:00:01,000 --> 00:00:01,500\nÜben" in got
    export(p, tid, ExportSettings(str(tmp_path / "side.mp4"), subtitles="srt", start=24, speed="fast"))
    text = lambda name: decode_file(tmp_path / name)[0][2][90:].mean(-1).max()  # noqa: E731
    export(p, tid, ExportSettings(str(tmp_path / "burnt.mp4"), start=24, end=30, speed="fast"))
    assert text("burnt.mp4") > text("side.mp4") + 25  # white words, or only the picture
    assert (tmp_path / "side.srt").read_text(encoding="utf-8") == "1\n00:00:00,000 --> 00:00:00,500\nÜben\n\n"


# ---------------------------------------------------------------- trouble


def test_cancel_leaves_nothing(clips, tmp_path):
    p, tid = project_with([clips["a"]], frames=48, width=320, height=180)
    for box, codec in (("mp4", "h264"), ("mp4", "libsvtav1"), ("gif", "gif"), ("png", "png")):
        seen = []
        out = tmp_path / f"o{enc.CONTAINERS[box].ext}"
        with pytest.raises(ExportCancelled):
            export(p, tid, ExportSettings(str(out), box, codec, hardware=False), progress=lambda i, n, s=seen: s.append(i), cancelled=lambda s=seen: len(s) >= 5)
        assert len(seen) == 5 and not list(tmp_path.iterdir())


def test_missing_media_is_named_before_starting(clips, tmp_path):
    p, tid = project_with([clips["a"], clips["b"]])
    p = replace(p, media=(replace(p.media[0], path="/gone/holiday.mp4"), p.media[1]))
    assert missing_media(p, p.timelines[0], 0, 48) == ["/gone/holiday.mp4"]
    assert missing_media(p, p.timelines[0], 24, 48) == []
    with pytest.raises(ExportError, match="holiday.mp4"):
        export(p, tid, ExportSettings(str(tmp_path / "o.mp4")))


def test_clear_errors(clips, tmp_path):
    p, tid = project_with([clips["a"]])
    with pytest.raises(ExportError, match="WebM files cannot hold H.264"):
        prepare(p, tid, ExportSettings("o.webm", "webm", "h264"))
    with pytest.raises(ExportError, match="own media files"):
        prepare(p, tid, ExportSettings(p.media[0].path))
    with pytest.raises(ExportError, match="nothing to write"):
        prepare(p, tid, ExportSettings("o.mp4", video_codec="", audio_codec=""))
    empty = new_project()
    with pytest.raises(ValueError, match="nothing on the timeline"):
        export(empty, empty.timelines[0].id, ExportSettings("o.mp4"))
    assert "disk is full" in explain(OSError(28, "No space left on device"), "/x/o.mp4")
    assert "may not write" in explain(PermissionError(13, "no"), "/x/o.mp4")
    (tmp_path / "file").write_text("x")
    with pytest.raises(ExportError, match="Could not make the folder"):
        export(p, tid, ExportSettings(str(tmp_path / "file" / "o.mp4")))


def test_a_broken_hardware_encoder_falls_back(clips, tmp_path, monkeypatch):
    if not enc.present("h264_nvenc"):
        pytest.skip("this system's PyAV has no NVIDIA encoder to fail")
    p, tid = project_with([clips["a"]], frames=6, width=320, height=180)
    notes = []
    real = enc.works
    monkeypatch.setattr(enc, "works", lambda e, f="": True if e.id == "h264_nvenc" and enc._works.get((e.id, "yuv420p")) is not False else real(e, f))
    monkeypatch.setitem(enc._works, ("h264_nvenc", "yuv420p"), True)
    if real(enc.find("h264_nvenc")[1]) and enc._try(enc.find("h264_nvenc")[1], "yuv420p"):
        pytest.skip("this machine has the real one")
    export(p, tid, ExportSettings(str(tmp_path / "o.mp4"), video_codec="h264"), message=notes.append)
    assert len(decode_file(tmp_path / "o.mp4")[0]) == 6 and "software" in notes[0]


def test_split_ranges():
    p, tid = patches(4)
    tl = replace(p.timelines[0], in_point=3, out_point=9, markers=(Marker(8, "Two"), Marker(20)))
    assert split_ranges(tl, "marks") == [("", 3, 9)]
    assert split_ranges(tl, "sections") == [("Section 1", 0, 8), ("Two", 8, 20), ("Section 3", 20, 32)]
    each = split_ranges(tl, "clips")
    assert len(each) == 8 and each[1] == ("Colour 2", 4, 8)


def test_encoder_table_holds_together():
    for box in enc.CONTAINERS.values():
        assert all(c in enc.CODECS for c in box.video) and all(c in enc.SOUND for c in box.sound)
    for codec in enc.CODECS.values():
        assert enc.software(codec) and not codec.encoders[-1].hardware
        for e in codec.encoders:
            assert all(f in LAYOUTS for f in e.formats.values())
            for q in enc.QUALITIES:
                with contextlib.suppress(IndexError):
                    assert all(isinstance(v, str) for v in enc.options_for(e, q).values())


# ---------------------------------------------------------------- loudness


@pytest.mark.parametrize("limited", [False, True])
def test_loudness_target_is_met_without_clipping(limited):
    from splicewell.audio.loudness import measure
    from splicewell.export import level

    rate = 48000
    t = np.arange(rate * 6) / rate
    x = np.sin(2 * np.pi * 220 * t) * (0.05 + 0.02 * np.sin(2 * np.pi * 0.7 * t))
    if limited:
        x[:: rate // 2] += 0.9  # sharp clicks far over the rest
    x = np.repeat(x[:, None], 2, 1).astype(np.float32)
    render = lambda s, n: x[s : s + n]  # noqa: E731
    found = level.find(lambda: render, rate, 1000, len(x), -14.0, -1.0)
    assert (found.ceiling is not None) == limited
    run = level.apply(found, level.bounded(render, len(x)), rate, 1000)
    out = np.concatenate([run(s, min(5000, len(x) - s)) for s in range(1000, len(x), 5000)])
    assert len(out) == len(x) - 1000
    r = measure(out, rate)
    assert abs(r.integrated + 14) < 0.3 and r.true_peak <= -0.95
    lag = np.argmax(np.correlate(out[40000:44000, 0], x[41000:44000, 0], "valid")) if not limited else 0
    assert lag == 0


def test_export_at_a_loudness(clips, tmp_path):
    from splicewell.audio.loudness import measure

    p, tid = project_with([clips["a"]], frames=48, width=320, height=180)
    notes = []
    out = tmp_path / "o.wav"
    export(p, tid, ExportSettings(str(out), "wav", "", "pcm24", loudness=-20.0), message=notes.append)
    _f, snd, rate = decode_file(out)
    assert abs(measure(snd, rate).integrated + 20) < 0.3 and notes[0] == "Measuring loudness" and "-20.0 LUFS" in notes[1]
    assert np.allclose(beep_times(snd, rate), [0.5, 1.0, 1.5], atol=0.004)
