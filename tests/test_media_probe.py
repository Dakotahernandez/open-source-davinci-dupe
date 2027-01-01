from fractions import Fraction

import av
import numpy as np
import pytest
from PIL import Image

from helpers import make_clip, numbered_frame, read_number
from splicewell.media.probe import probe, probe_sequence, tidy_rate
from splicewell.media.reader import MediaSource
from splicewell.media.sequence import group_sequences, reader_kind


def test_video_with_sound(clips):
    m = probe(clips["a"])
    assert (m.kind, m.duration, m.video.fps, m.video.nb_frames) == ("video", 2, 24, 48)
    assert (m.audio.sample_rate, m.audio.channels) == (48000, 2) and not m.video.has_alpha
    assert m.video.matrix == "bt601", "small untagged pictures are BT.601"


def test_sound_only_and_cover_art_is_not_a_picture(tmp_path):
    path = tmp_path / "song.m4a"
    cover = np.zeros((64, 64, 3), np.uint8)
    with av.open(str(path), "w", format="mp4") as c:
        a = c.add_stream("aac", rate=44100)
        a.codec_context.layout = "stereo"
        v = c.add_stream("mjpeg", rate=1)
        v.codec_context.width = v.codec_context.height = 64
        v.codec_context.pix_fmt = "yuvj420p"
        v.disposition = type(v.disposition).attached_pic
        c.mux(v.encode(av.VideoFrame.from_ndarray(cover, "rgb24").reformat(format="yuvj420p")))
        c.mux(v.encode(None))
        for k in range(40):
            f = av.AudioFrame.from_ndarray(np.zeros((2, 1024), np.float32), "fltp", "stereo")
            f.sample_rate, f.pts, f.time_base = 44100, k * 1024, Fraction(1, 44100)
            c.mux(a.encode(f))
        c.mux(a.encode(None))
    m = probe(path)
    assert m.kind == "audio" and m.video is None and m.audio.sample_rate == 44100 and 0.8 < m.duration < 1.1


@pytest.mark.parametrize("suffix", [".png", ".jpg", ".webp", ".bmp", ".tiff"])
def test_stills(tmp_path, suffix):
    path = tmp_path / f"still{suffix}"
    img = numbered_frame(77, 320, 180)
    Image.fromarray(img).save(path, **({"quality": 95} if suffix in (".jpg", ".webp") else {}))
    m = probe(path)
    assert (m.kind, m.duration, m.video.width, m.video.height, m.video.has_alpha) == ("image", 0, 320, 180, False)
    got = MediaSource().picture(str(path), "image", Fraction(9))
    assert read_number(got) == 77 and np.abs(got[..., :3] * 255 - img).mean() < 2


def test_transparent_png_and_solid_alpha(tmp_path):
    a = np.full((40, 60, 4), 255, np.uint8)
    Image.fromarray(a).save(tmp_path / "solid.png")
    a[:20, :, 3] = 0
    Image.fromarray(a).save(tmp_path / "clear.png")
    assert not probe(tmp_path / "solid.png").video.has_alpha and probe(tmp_path / "clear.png").video.has_alpha


def test_photo_turned_by_its_camera_tag(tmp_path):
    img = numbered_frame(9, 160, 320)
    exif = Image.Exif()
    exif[0x0112] = 6  # turn a quarter clockwise to show
    Image.fromarray(np.ascontiguousarray(np.rot90(img))).save(tmp_path / "phone.jpg", quality=95, exif=exif)
    m = probe(tmp_path / "phone.jpg")
    assert (m.video.width, m.video.height, m.video.rotation) == (160, 320, 90)
    assert read_number(MediaSource().picture(m.path, "image", Fraction(0))) == 9


def write_still(path, codec, fmt, arr, src):
    with av.open(str(path), "w", format="image2") as c:
        v = c.add_stream(codec, rate=1)
        v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = arr.shape[1], arr.shape[0], fmt
        c.mux(v.encode(av.VideoFrame.from_ndarray(arr, src).reformat(format=fmt)))
        c.mux(v.encode(None))


def test_sixteen_bit_tiff_keeps_its_depth(tmp_path):
    ramp = np.repeat(np.repeat(np.linspace(0, 65535, 256).astype(np.uint16)[None, :, None], 16, 0), 3, 2)
    write_still(tmp_path / "deep.tif", "tiff", "rgb48le", ramp, "rgb48le")
    m = probe(tmp_path / "deep.tif")
    assert m.video.bit_depth == 16
    got = MediaSource().picture_u8(m.path, "image", Fraction(0))
    assert got.dtype == np.uint16 and np.array_equal(got[..., :3], ramp)


def test_exr_linear_light_is_shown_as_srgb(tmp_path):
    grey = np.full((16, 32, 3), 0.2140, np.float32)  # sRGB 0.5
    write_still(tmp_path / "linear.exr", "exr", "gbrpf32le", grey, "rgbf32le")
    m = probe(tmp_path / "linear.exr")
    assert m.kind == "image" and m.video.bit_depth == 32
    assert abs(MediaSource().picture(m.path, "image", Fraction(0))[8, 8, 0] - 0.5) < 0.01


def test_numbered_pictures_become_one_item(tmp_path):
    files = []
    for n in [*range(101, 111), 112]:  # 111 is missing
        p = tmp_path / f"shot_{n:04d}.png"
        Image.fromarray(numbered_frame(n, 160, 90)).save(p)
        files.append(str(p))
    other = tmp_path / "notes7.png"
    Image.fromarray(numbered_frame(7, 160, 90)).save(other)
    firsts, rest = group_sequences([str(other), *reversed(files)])
    assert firsts == [files[0]] and rest == [str(other)]
    m = probe_sequence(firsts[0], Fraction(12))
    assert (m.kind, m.name, m.duration, m.video.nb_frames) == ("sequence", "shot_[0101-0112].png", 1, 12)
    assert m.path == files[0] and m.meta["missing_frames"] == 1
    s = MediaSource()
    got = [read_number(s.picture(m.path, reader_kind(m), Fraction(i, 12))) for i in (0, 5, 9, 10, 11, 40)]
    assert got == [101, 106, 110, 110, 112, 112]


def test_photos_with_scattered_numbers_stay_apart():
    paths = [f"/p/IMG_{n}.jpg" for n in (12, 40, 77, 130, 131, 900)]
    assert group_sequences(paths) == ([], paths)


def test_gif_plays_with_its_transparency(tmp_path):
    frames = [Image.fromarray(numbered_frame(i, 160, 90)) for i in range(8)]
    frames[0].save(tmp_path / "loop.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
    m = probe(tmp_path / "loop.gif")
    assert m.kind == "video" and m.video.fps == 10 and m.duration == Fraction(8, 10)
    s = MediaSource()
    assert [read_number(s.picture(m.path, "video", Fraction(i, 10))) for i in (0, 5, 2, 7, 6, 0)] == [0, 5, 2, 7, 6, 0]


def test_start_timecode_and_extra_streams(tmp_path):
    path = tmp_path / "cam.mov"
    with av.open(str(path), "w", options={"write_tmcd": "1"}) as c:
        v = c.add_stream("libx264", rate=25)
        v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = 160, 90, "yuv420p"
        v.metadata["timecode"] = "10:20:30:05"
        for i in range(10):
            c.mux(v.encode(av.VideoFrame.from_ndarray(numbered_frame(i, 160, 90), "rgb24")))
        c.mux(v.encode(None))
    with av.open(str(path)) as c:
        assert len(c.streams) == 2, "the file should carry a timecode stream"
    m = probe(path)
    assert m.start_timecode == "10:20:30:05" and m.kind == "video" and m.duration == Fraction(2, 5)


def test_broken_files_say_why(tmp_path, clips):
    cases = {
        "empty.mp4": (b"", "is empty"),
        "text.mp4": (b"hello there " * 400, "damaged or is not a media file"),
        "cut.mp4": (clips["a"].read_bytes()[:3000], "damaged or is not a media file"),
        "bad.png": (b"\x89PNG\r\n\x1a\n" + bytes(200), "damaged or is not"),
    }
    for name, (data, want) in cases.items():
        (tmp_path / name).write_bytes(data)
        with pytest.raises(ValueError, match=want) as e:
            probe(tmp_path / name)
        assert name in str(e.value)
    with pytest.raises(ValueError, match="was not found"):
        probe(tmp_path / "nothing.mov")


def test_odd_names_open(tmp_path, clips):
    p = tmp_path / "50% done, it's: \u00e9\u4e2d [a].mp4"
    p.write_bytes(clips["a"].read_bytes())
    m = probe(p)
    assert m.name == p.name and MediaSource().picture_u8(m.path, "video", Fraction(0)) is not None


def test_rates_are_tidied():
    f = Fraction
    assert tidy_rate(f(24000, 1001), f(24000, 1001)) == (f(24000, 1001), False)
    assert tidy_rate(f(2997, 100), f(2997, 100)) == (f(30000, 1001), False)
    assert tidy_rate(f(19001, 635), f(30)) == (f(30), True)  # a phone
    assert tidy_rate(None, None)[0] == 24
    assert tidy_rate(f(90000), f(90000))[0] == 24


def test_longer_sound_does_not_stretch_the_picture(tmp_path):
    p = make_clip(tmp_path / "x.mkv", 24)
    assert probe(p).duration == 1


def test_matroska_without_a_stated_rate_is_counted(tmp_path):
    """Screen recorders write MKV files with times but no rate, and FFmpeg then says 1000 a second."""
    path = tmp_path / "recording.mkv"
    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=1000, options={"preset": "ultrafast"})
        v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = 160, 90, "yuv420p"
        v.codec_context.time_base = Fraction(1, 1000)
        for i in range(45):
            f = av.VideoFrame.from_ndarray(numbered_frame(i, 160, 90), "rgb24")
            f.pts, f.time_base = round(i * 1000 / 30), Fraction(1, 1000)
            c.mux(v.encode(f))
        c.mux(v.encode(None))
    m = probe(path)
    assert m.video.fps == 30
    assert abs(m.duration - Fraction(3, 2)) < Fraction(1, 20)
    src = MediaSource()
    for i in (0, 31, 7, 44, 20):
        assert read_number(src.picture(str(path), "video", Fraction(i, 30) + Fraction(1, 200))) == i
    src.close()
