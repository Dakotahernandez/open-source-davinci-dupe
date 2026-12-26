"""Commands for a terminal or a server, with no window and no display.

    splicewell render film.splicewell -o film.mp4 --preset online-1080
    splicewell presets
    splicewell encoders
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from fractions import Fraction
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="splicewell", description="Splicewell without its window.")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("render", help="write a timeline to a file")
    r.add_argument("project", help="a .splicewell file")
    r.add_argument("-o", "--output", required=True, help="the file to write; its ending picks the format when no preset is given")
    r.add_argument("-p", "--preset", help="id or name of an export preset, see 'splicewell presets'")
    r.add_argument("-t", "--timeline", help="name or number (from 1) of the timeline, the first one if left out")
    r.add_argument("--range", choices=("all", "marks"), default="all", help="marks writes only from the in point to the out point")
    r.add_argument("--start", help="first frame, as a frame number or a timecode from the start of the timeline")
    r.add_argument("--end", help="the frame to stop before")
    r.add_argument("--size", help="such as 1920x1080")
    r.add_argument("--fit", choices=("fit", "fill"), help="what to do when the shape differs: add bars or cut the edges")
    r.add_argument("--fps", help="such as 25, 23.976 or 30000/1001")
    r.add_argument("--codec", help="video format or encoder, see 'splicewell encoders'")
    r.add_argument("--quality", choices=("draft", "good", "high", "best"))
    r.add_argument("--software", action="store_true", help="do not use the graphics chip to encode")
    r.add_argument("--loudness", type=float, help="target loudness in LUFS, such as -14")
    r.add_argument("--subtitles", choices=("none", "soft", "srt", "vtt"))
    r.add_argument("--allow-missing", action="store_true", help="go on when media files are missing")
    r.add_argument("-y", "--overwrite", action="store_true", help="replace the file if it is there")
    r.add_argument("-q", "--quiet", action="store_true", help="print only errors")
    sub.add_parser("presets", help="list the export presets")
    sub.add_parser("encoders", help="list the video formats and the encoders that work here")
    return p


def _frame(text: str, fps) -> int:
    from .model.timecode import parse_tc

    return int(text) if text.isdigit() else parse_tc(text, fps)


def _qt() -> object:
    """Titles need Qt's fonts, which need an application object but no display."""
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication(["splicewell"])


def _settings(a: argparse.Namespace, tl):
    from .export import encoders as enc
    from .export import presets
    from .export.exporter import ExportError
    from .model.timecode import exact_fps

    preset = None
    if a.preset:
        preset = presets.find(a.preset)
        if preset is None:
            raise ExportError(f"No preset is called {a.preset}. Run 'splicewell presets' to see them.")
    over: dict = {}
    box = enc.container_for_path(a.output)
    if preset is None:
        if not box:
            raise ExportError(f"The ending of {a.output} does not say what to write. Use one such as .mp4, or give a preset.")
        c = enc.CONTAINERS[box]
        over = dict(container=box, video_codec=c.video[0] if c.video else "", audio_codec=c.sound[0] if c.sound else "")
    elif box and box != preset.settings().container:
        raise ExportError(f"The preset {preset.name} writes {presets.extension(preset.settings())} files, not {Path(a.output).suffix}.")
    start = end = None
    if a.range == "marks":
        start, end = tl.in_point, tl.out_point
    if a.start:
        start = _frame(a.start, tl.fps)
    if a.end:
        end = _frame(a.end, tl.fps)
    if preset is not None and preset.id == "still":
        start = start or 0
        end = start + 1
    if a.size:
        try:
            w, h = (int(x) for x in a.size.lower().split("x"))
        except ValueError:
            raise ExportError(f"{a.size} is not a size. Write it like 1920x1080.") from None
        over |= dict(width=w, height=h, short_side=0)
    for key, value in (("fit", a.fit), ("video_codec", a.codec), ("quality", a.quality), ("loudness", a.loudness)):
        if value is not None:
            over[key] = value
    if a.fps:
        over["fps"] = exact_fps(Fraction(a.fps))
    if a.subtitles:
        over["subtitles"] = "" if a.subtitles == "none" else a.subtitles
    if a.software:
        over["hardware"] = False
    out = os.path.abspath(a.output)
    if not os.path.splitext(out)[1]:
        out += presets.extension(preset.settings())
    return (preset or presets.PRESETS["custom"]).settings(out, start=start, end=end, **over)


def _render(a: argparse.Namespace) -> int:
    from .export.exporter import export
    from .export.plan import duration_text, prepare, size_text
    from .projectio.store import load

    project = load(a.project)
    tls = project.timelines
    if a.timeline:
        tl = next((t for t in tls if t.name == a.timeline), None)
        if tl is None and a.timeline.isdigit() and 0 < int(a.timeline) <= len(tls):
            tl = tls[int(a.timeline) - 1]
    else:
        tl = tls[0] if tls else None
    if tl is None:
        names = ", ".join(t.name for t in tls) or "none"
        print(f"That timeline is not in the project. It has: {names}", file=sys.stderr)
        return 2
    s = _settings(a, tl)
    if os.path.exists(s.path) and not a.overwrite:
        print(f"{s.path} is already there. Add -y to replace it.", file=sys.stderr)
        return 2
    app = _qt()  # noqa: F841  kept alive until the end
    job = prepare(project, tl.id, s, a.allow_missing)
    began = shown = time.monotonic()
    live = sys.stderr.isatty() and not a.quiet
    if not a.quiet:
        what = [f"{tl.name}: {duration_text(job.seconds)}"]
        if job.codec:
            what.append(f"{job.framing.w} x {job.framing.h}, {float(job.fps):.3f}".rstrip("0").rstrip(".") + f" fps, {job.codec.label} ({job.encoder.label})")
        if job.sound:
            what.append(job.sound.label)
        print(", ".join(what), file=sys.stderr)

    def progress(done: int, total: int) -> None:
        nonlocal shown
        now = time.monotonic()
        if a.quiet or (now - shown < (0.2 if live else 10) and done < total):
            return
        shown = now
        left = (now - began) / done * (total - done)
        print(f"{done * 100 // total:3d}%  {done / max(now - began, 1e-6):.1f} fps  {duration_text(left)} left      ", end="\r" if live and done < total else "\n",
              file=sys.stderr, flush=True)

    path = export(project, tl.id, s, progress=progress, message=lambda t: print(t, file=sys.stderr), allow_missing=a.allow_missing)
    if not a.quiet:
        size = sum(f.stat().st_size for f in Path(path).iterdir()) if os.path.isdir(path) else os.path.getsize(path)
        print(f"{path}  {size_text(size)} in {duration_text(time.monotonic() - began)}")
    return 0


def main(argv: list[str]) -> int:
    import av

    from .export import encoders as enc
    from .export import presets
    from .export.exporter import ExportError

    a = _parser().parse_args(argv)
    av.logging.set_level(av.logging.ERROR if a.command == "render" else None)
    if a.command == "presets":
        for p in presets.usable([*presets.PRESETS.values(), *presets.load_mine()]):
            print(f"{p.id:22} {p.name}. {p.note}")
        return 0
    if a.command == "encoders":
        enc.check_all()
        for c in enc.CODECS.values():
            have = [f"{e.label} ({e.id})" for e in enc.available(c.id)]
            if have:
                print(f"{c.id:8} {c.label}: {', '.join(have)}")
        return 0
    try:
        return _render(a)
    except (ExportError, ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Nothing was written.", file=sys.stderr)
        return 130
