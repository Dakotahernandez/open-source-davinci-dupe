import random
import threading
from fractions import Fraction

import av
import numpy as np
import pytest

from helpers import make_clip, numbered_frame, read_number
from splicewell.media.convert import matrix_turns
from splicewell.media.probe import probe
from splicewell.media.reader import MediaSource, VideoReader

SIZE = (320, 180)


def write(path, frames=60, fps=Fraction(24), codec="libx264", pix="yuv420p", opts=None, pts=None, tb=None, size=SIZE,
          setup=None, container=None, numbers=None):
    """Numbered frames with full control over codec options and times (``pts`` in ticks of ``tb``)."""
    with av.open(str(path), "w", options=container or {}) as c:
        v = c.add_stream(codec, rate=fps, options=opts or {})
        cc = v.codec_context
        cc.width, cc.height, cc.pix_fmt = *size, pix
        if tb:
            cc.time_base = tb
        if setup:
            setup(v)
        for i in range(frames):
            f = av.VideoFrame.from_ndarray(numbered_frame(numbers[i] if numbers else i, *size), "rgb24")
            if pts is not None:
                f.pts, f.time_base = pts[i], tb
            c.mux(v.encode(f))
        c.mux(v.encode(None))
    return str(path)


X264 = {"preset": "veryfast", "crf": "14"}
KINDS = {
    "long_gop.mp4": dict(frames=90, opts=X264 | {"bf": "3", "g": "250"}),
    "open_gop.mp4": dict(frames=90, opts=X264 | {"x264-params": "bframes=3:keyint=15:min-keyint=15:open-gop=1:scenecut=0"}),
    "ntsc.mkv": dict(frames=90, fps=Fraction(24000, 1001), opts=X264 | {"g": "30"}),
    "sixty.mov": dict(frames=90, fps=Fraction(60000, 1001), opts=X264 | {"g": "48", "bf": "2"}),
    "stream.ts": dict(frames=90, fps=Fraction(25), opts=X264 | {"g": "20", "bf": "2"}),
    "old.avi": dict(frames=60, codec="mpeg4", opts={"q": "3"}),
    "intra.mov": dict(frames=40, codec="prores_ks", pix="yuv422p10le"),
    "hevc_open.mp4": dict(frames=60, codec="libx265", opts={"preset": "ultrafast", "x265-params": "log-level=0:keyint=12:min-keyint=12:open-gop=1:bframes=3"}),
    "av1.mkv": dict(frames=40, codec="libsvtav1", opts={"preset": "12", "g": "20", "crf": "30"}),
    "bare.h264": dict(frames=30, fps=Fraction(25), opts=X264 | {"g": "10", "bf": "2"}),
    "vp9.webm": dict(frames=40, codec="libvpx-vp9", opts={"deadline": "realtime", "cpu-used": "8", "b": "2M"}),
}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("reader")
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = write(d / name, **KINDS[name])
        return cache[name]

    return get


@pytest.mark.parametrize("name", KINDS)
def test_every_access_pattern_is_exact(made, name):
    path, spec = made(name), KINDS[name]
    n, fps = spec["frames"], Fraction(spec.get("fps", 24))
    rng = random.Random(1)
    orders = {
        "forward": range(n),
        "backward": range(n - 1, -1, -1),
        "random": [rng.randrange(n) for _ in range(40)],
        "scrub": [max(0, min(n - 1, 40 + round(25 * np.sin(i / 3)))) for i in range(40)],
        "skipping": range(0, n, 7),
        "past the end": [n + 50, n - 1, n + 1],
    }
    for label, order in orders.items():
        r = VideoReader(path)
        for i in order:
            frame, _look, a, b = r.fetch(Fraction(i) / fps)
            assert read_number(frame.to_ndarray(format="rgb24")) == min(i, n - 1), f"{name} {label} frame {i}"
            assert a <= Fraction(i) / fps + r.eps < b
            if i < n - 1 and name != "ntsc.mkv":
                assert abs(b - Fraction(i + 1) / fps) <= r.tb, f"{name} {label} frame {i} says it lasts until {b * fps}"
        r.close()


def test_uneven_frame_lengths(tmp_path):
    tb = Fraction(1, 1000)
    pts = [0]
    rng = random.Random(3)
    for _ in range(69):
        pts.append(pts[-1] + rng.choice([16, 33, 41, 100, 900]))
    for name in ("vfr.mp4", "vfr.mkv"):
        path = write(tmp_path / name, 70, Fraction(30), opts=X264 | {"g": "40", "bf": "2"}, pts=pts, tb=tb)
        r = VideoReader(path)
        times = [rng.randrange(0, pts[-1] + 500) for _ in range(60)]
        for t in times + sorted(times) + sorted(times, reverse=True):
            want = max(i for i, p in enumerate(pts) if p <= t)
            assert read_number(r.frame_at(Fraction(t, 1000)).to_ndarray(format="rgb24")) == want, (name, t)
        r.close()


def test_file_that_does_not_start_at_zero(tmp_path):
    tb = Fraction(1, 24000)
    path = write(tmp_path / "late.mkv", 48, opts=X264, pts=[240_000 + i * 1000 for i in range(48)], tb=tb)
    m = probe(path)
    assert abs(m.duration - 2) < Fraction(1, 20)
    s = MediaSource()
    for i in (0, 30, 5, 47):
        assert read_number(s.picture(path, "video", Fraction(i, 24))) == i


def test_backwards_does_not_decode_everything_again(made):
    r = VideoReader(made("long_gop.mp4"))
    count = 0
    real = r._pictures

    def counted(*a):
        nonlocal count
        for x in real(*a):
            count += 1
            yield x

    r._pictures = counted
    for i in range(89, -1, -1):
        r.frame_at(Fraction(i, 24))
    assert count < 90 * 3


def test_damaged_file_keeps_going(made, tmp_path):
    data = bytearray(open(made("long_gop.mp4"), "rb").read())
    at = data.find(b"mdat") + len(data) // 2
    data[at : at + 400] = bytes(400)
    p = tmp_path / "bad.mp4"
    p.write_bytes(data)
    s = MediaSource()
    assert all(s.picture_u8(str(p), "video", Fraction(i, 24), (160, 90)) is not None for i in range(0, 90, 11))


# ---- colour

K = {"bt709": (1, 0.2126, 0.0722), "bt601": (6, 0.299, 0.114), "bt2020": (9, 0.2627, 0.0593)}


@pytest.mark.parametrize("pix", ["yuv420p", "yuv420p10le"])
@pytest.mark.parametrize("matrix", K)
@pytest.mark.parametrize("full", [False, True])
def test_tagged_matrix_and_range(tmp_path, pix, matrix, full):
    """Flat patches of known YUV must come out as the standard's own formula says."""
    tag, kr, kb = K[matrix]
    bits = 10 if "10" in pix else 8
    s = 1 << (bits - 8)
    rng = np.random.default_rng(5)
    planes = [np.kron(rng.integers(lo * s, hi * s, (6, 8)), np.ones((32, 32), int)) for lo, hi in ((40, 220), (108, 148), (108, 148))]
    f = av.VideoFrame(256, 192, pix)
    for p, a in zip(f.planes, planes, strict=True):
        a = a[:: 192 // p.height, :: 256 // p.width].astype("u1" if bits == 8 else "<u2")
        raw = np.zeros((p.height, p.line_size), np.uint8)
        raw[:, : p.width * a.itemsize] = np.ascontiguousarray(a).view(np.uint8)
        p.update(raw.tobytes())
    path = tmp_path / "patch.mkv"
    with av.open(str(path), "w") as c:
        v = c.add_stream("ffv1", rate=24)
        cc = v.codec_context
        cc.width, cc.height, cc.pix_fmt = 256, 192, pix
        cc.colorspace, cc.color_range, cc.color_primaries, cc.color_trc = tag, 2 if full else 1, 1, 1
        f.colorspace, f.color_range, f.color_primaries, f.color_trc = tag, 2 if full else 1, 1, 1
        c.mux(v.encode(f))
        c.mux(v.encode(None))
    y, u, w = (a.astype(float) for a in planes)
    if full:
        top = (1 << bits) - 1
        y, u, w = y / top, (u - 128 * s) / top, (w - 128 * s) / top
    else:
        y, u, w = (y - 16 * s) / (219 * s), (u - 128 * s) / (224 * s), (w - 128 * s) / (224 * s)
    red, blue = y + 2 * (1 - kr) * w, y + 2 * (1 - kb) * u
    green = (y - kr * red - kb * blue) / (1 - kr - kb)
    want = np.clip(np.stack([red, green, blue], -1), 0, 1)[16::32, 16::32]
    got = MediaSource().picture(str(path), "video", Fraction(0))[16::32, 16::32, :3]
    assert np.abs(got - want).max() * 255 < (0.6 if bits == 8 else 0.3)
    info = probe(path).video
    assert (info.matrix, info.full_range, info.bit_depth) == (matrix, full, bits)


def test_white_is_white_and_black_is_black(tmp_path):
    for pix in ("yuv420p", "yuv420p10le"):
        path = tmp_path / f"{pix}.mkv"
        with av.open(str(path), "w") as c:
            v = c.add_stream("ffv1", rate=24)
            v.codec_context.width, v.codec_context.height, v.codec_context.pix_fmt = 64, 64, pix
            a = np.zeros((64, 64, 3), np.uint8)
            a[:, 32:] = 255
            c.mux(v.encode(av.VideoFrame.from_ndarray(a, "rgb24")))
            c.mux(v.encode(None))
        img = MediaSource().picture(str(path), "video", Fraction(0))
        assert img[5, 60].tolist() == [1, 1, 1, 1] and img[5, 5].tolist() == [0, 0, 0, 1]


@pytest.mark.parametrize("trc", [16, 18])
def test_hdr_comes_down_to_the_working_space(tmp_path, trc):
    path = tmp_path / "hdr.mkv"
    ramp = np.linspace(0, 65535, 512).astype(np.uint16)
    a = np.repeat(np.repeat(ramp[None, :, None], 64, 0), 3, 2)
    with av.open(str(path), "w") as c:
        v = c.add_stream("ffv1", rate=24)
        cc = v.codec_context
        cc.width, cc.height, cc.pix_fmt = 512, 64, "yuv420p10le"
        cc.colorspace, cc.color_range, cc.color_primaries, cc.color_trc = 9, 1, 9, trc
        f = av.VideoFrame.from_ndarray(a, "rgb48le").reformat(format="yuv420p10le", dst_colorspace=9, dst_color_range=1)
        f.colorspace, f.color_range, f.color_primaries, f.color_trc = 9, 1, 9, trc
        c.mux(v.encode(f))
        c.mux(v.encode(None))
    row = MediaSource().picture(str(path), "video", Fraction(0))[30, :, :3]
    assert np.ptp(row, axis=1).max() < 0.01, "grey stays grey"
    assert (np.diff(row[:, 0]) > -0.004).all() and row[0, 0] < 0.02 and row[-1, 0] > 0.99
    white = row[int(512 * (0.75 if trc == 18 else 0.58)), 0]
    assert 0.8 < white < 0.97, "diffuse white leaves room for highlights"
    assert probe(path).video.transfer == ("hlg" if trc == 18 else "pq")


# ---- shape


@pytest.mark.parametrize("degrees", [90, 180, 270])
def test_rotated_phone_video_is_upright(tmp_path, degrees):
    """The stored picture is turned; the tag says how to turn it back."""
    path = tmp_path / "turned.mp4"
    upright = numbered_frame(5, 160, 320)
    stored = np.rot90(upright, degrees // 90)  # numpy turns anticlockwise, so clockwise puts it back
    with av.open(str(path), "w") as c:
        v = c.add_stream("libx264", rate=24, options=X264)
        cc = v.codec_context
        cc.width, cc.height, cc.pix_fmt = stored.shape[1], stored.shape[0], "yuv420p"
        a = np.deg2rad(degrees)
        cos, sin = round(np.cos(a)), round(np.sin(a))
        v.set_display_matrix([cos * 65536, sin * 65536, 0, -sin * 65536, cos * 65536, 0, 0, 0, 1 << 30])
        for _ in range(3):
            c.mux(v.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(stored), "rgb24")))
        c.mux(v.encode(None))
    m = probe(path)
    assert (m.video.width, m.video.height, m.video.rotation) == (160, 320, degrees)
    img = MediaSource().picture(str(path), "video", Fraction(0))
    assert img.shape == (320, 160, 4) and read_number(img) == 5
    assert np.abs(img[..., :3] * 255 - upright).mean() < 4


def test_display_matrix_reading():
    def m(a, b, c, d):
        return np.array([a, b, 0, c, d, 0, 0, 0, 1 << 14], np.int32) * 65536

    for args, want in {(1, 0, 0, 1): (0, False), (0, 1, -1, 0): (1, False), (-1, 0, 0, -1): (2, False), (0, -1, 1, 0): (3, False),
                       (-1, 0, 0, 1): (0, True), (1, 0, 0, -1): (2, True), (0, 1, 1, 0): (3, True)}.items():
        assert matrix_turns(m(*args).tobytes()) == want, args
    assert matrix_turns(None) == (0, False)


def test_wide_pixels_become_square(tmp_path):
    def wide(v):
        v.codec_context.sample_aspect_ratio = Fraction(4, 3)

    path = write(tmp_path / "wide.mp4", 5, size=(240, 180), opts=X264, setup=wide)
    m = probe(path)
    assert (m.video.width, m.video.height, m.video.pixel_aspect) == (320, 180, Fraction(4, 3))
    s = MediaSource()
    assert s.picture(path, "video", Fraction(1, 24)).shape == (180, 320, 4)
    assert s.picture(path, "video", Fraction(1, 24), (160, 90)).shape == (90, 160, 4)


def test_transparent_webm(tmp_path):
    path = tmp_path / "clear.webm"
    with av.open(str(path), "w") as c:
        v = c.add_stream("libvpx-vp9", rate=24, options={"deadline": "realtime", "cpu-used": "8", "b": "1M", "auto-alt-ref": "0"})
        v.metadata["alpha_mode"] = "1"
        cc = v.codec_context
        cc.width, cc.height, cc.pix_fmt = 128, 64, "yuva420p"
        a = np.full((64, 128, 4), 200, np.uint8)
        a[:, :64, 3], a[:, 64:, 3] = 0, 255
        for _ in range(4):
            c.mux(v.encode(av.VideoFrame.from_ndarray(a, "rgba").reformat(format="yuva420p")))
        c.mux(v.encode(None))
    assert probe(path).video.has_alpha
    s = MediaSource()
    for i in (0, 3, 1):
        img = s.picture_u8(str(path), "video", Fraction(i, 24))
        assert img[30, 20, 3] < 10 and img[30, 100, 3] > 245


# ---- the shared front


def test_pictures_are_shared_and_read_only(clips):
    s = MediaSource()
    path = str(clips["a"])
    a = s.picture_u8(path, "video", Fraction(5, 24))
    assert a.dtype == np.uint8 and not a.flags.writeable
    assert s.picture_u8(path, "video", Fraction(5, 24) + Fraction(1, 60)) is a, "the same frame, asked at another time"
    f = s.picture(path, "video", Fraction(5, 24))
    assert f.dtype == np.float32 and s.picture(path, "video", Fraction(5, 24)) is f
    s.close()
    assert s.picture(path, "video", Fraction(0)) is None


def test_cache_and_open_files_are_limited(clips, tmp_path):
    s = MediaSource(cache_bytes=3_000_000, max_open=3)
    paths = [make_clip(tmp_path / f"{i}.mp4", 4, audio=False, offset=i * 10) for i in range(6)]
    for i in range(24):
        p = i % 6
        assert read_number(s.picture_u8(str(paths[p]), "video", Fraction(i // 6, 24))) == p * 10 + i // 6
    assert s._bytes <= 3_000_000 and s._open <= 3
    assert sum(len(x.starts) for x in s._shelves.values()) == len(s._lru)
    for p in paths:
        s.forget(str(p))
    assert s._bytes == 0 and s._open == 0 and not s._lru


def test_two_places_in_one_file_use_two_readers(clips):
    s = MediaSource()
    path = str(clips["a"])
    for i in range(20):
        for base in (0, 26):
            assert read_number(s.picture_u8(path, "video", Fraction(base + i, 24))) == base + i
    assert 1 <= len(s._idle[path]) <= 3


def test_prefetch_fills_the_cache(clips):
    s = MediaSource()
    path = str(clips["a"])
    s.prefetch(path, "video", [Fraction(i, 24) for i in range(20)], (160, 90))
    assert read_number(s.picture_u8(path, "video", Fraction(10, 24), (160, 90))) == 10
    for _ in range(300):
        if s.cached(path, "video", Fraction(19, 24), (160, 90)):
            break
        threading.Event().wait(0.01)
    assert all(s.cached(path, "video", Fraction(i, 24), (160, 90)) for i in range(20))
    s.prefetch(path, "video", [Fraction(i, 24) for i in range(20, 48)], (160, 90))
    s.prefetch(path, "video", [], (160, 90))
    assert not s._jobs
    s.close()
    assert not any(t.is_alive() for t in s._threads)


def test_many_threads_at_once(clips):
    s = MediaSource(cache_bytes=2_000_000)
    wrong = []

    def run(seed):
        rng = random.Random(seed)
        for _ in range(25):
            k, i = rng.choice("ab"), rng.randrange(48)
            if read_number(s.picture_u8(str(clips[k]), "video", Fraction(i, 24))) != i + (1000 if k == "b" else 0):
                wrong.append((k, i))

    ts = [threading.Thread(target=run, args=(i,)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not wrong


def test_neighbouring_frames_share_one_reader(made):
    """Several frames drawn at once must not each decode the file from the last key picture."""
    s = MediaSource()
    path = made("long_gop.mp4")
    wrong = []

    together = threading.Barrier(4)

    def run(k):
        for i in range(k, 80, 4):
            together.wait(20)
            if read_number(s.picture_u8(path, "video", Fraction(i, 24), (160, 90))) != i:
                wrong.append(i)

    ts = [threading.Thread(target=run, args=(k,)) for k in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not wrong and len(s._idle[path]) == 1 and not s._reading and not s._doing


def test_missing_and_replaced_files(clips, tmp_path):
    s = MediaSource()
    p = tmp_path / "x.mp4"
    assert s.picture(str(p), "video", Fraction(0)) is None and s._open == 0
    p.write_bytes(clips["b"].read_bytes())
    s.forget(str(p))
    assert read_number(s.picture(str(p), "video", Fraction(0))) == 1000


def test_hardware_setting_falls_back(clips):
    s = MediaSource(hwaccel="cuda")
    assert read_number(s.picture_u8(str(clips["a"]), "video", Fraction(7, 24))) == 7


def test_decoders_of_large_pictures_are_not_all_kept_open(clips):
    """Each open decoder holds many pictures, which are not in the picture cache's own count."""
    s = MediaSource(256 << 20)
    path = str(clips["a"])
    readers = [s._take(path, "video", Fraction(0)) for _ in range(3)]
    assert 0 < readers[0].weight < 64 << 20
    for i, r in enumerate(readers):
        r.used = i
    type(readers[0]).weight, real = property(lambda r: 200 << 20), type(readers[0]).weight
    try:
        for r in readers:
            s._give(path, "video", r, 0, Fraction(0))
        assert s._idle[path] == [readers[2]] and s._open == 1
    finally:
        type(readers[0]).weight = real
        s.close()
