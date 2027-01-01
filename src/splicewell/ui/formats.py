"""Picture sizes and frame rates offered for new projects and timelines."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from ..model.types import Project

SIZES = (
    ((1920, 1080), "HD 1080p"),
    ((3840, 2160), "UHD 4K"),
    ((2560, 1440), "QHD 1440p"),
    ((1280, 720), "HD 720p"),
    ((1080, 1920), "Vertical 9:16"),
    ((1080, 1350), "Portrait 4:5"),
    ((1080, 1080), "Square 1:1"),
    ((2048, 1080), "Cinema 2K"),
    ((4096, 2160), "Cinema 4K"),
    ((1920, 804), "Wide 2.39:1"),
)
RATES = tuple(Fraction(*x) for x in (
    (24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (48, 1), (50, 1), (60000, 1001), (60, 1), (120, 1)))
SAMPLE_RATES = (44100, 48000, 96000)


def rate_text(fps: Fraction) -> str:
    """"23.976", "25", "59.94"."""
    return f"{float(fps):.3f}".rstrip("0").rstrip(".")


def size_key(w: int, h: int) -> str:
    return f"{w}x{h}"


def size_choices() -> list[tuple[str, str]]:
    """For a drop-down: ("1920x1080", "HD 1080p   1920 x 1080"). Read one back with ``parse_size``."""
    return [(size_key(*s), f"{name}   {s[0]} x {s[1]}") for s, name in SIZES]


def parse_size(key: str) -> tuple[int, int]:
    w, h = key.split("x")
    return int(w), int(h)


def rate_choices() -> list[tuple[str, str]]:
    """For a drop-down: ("24000/1001", "23.976 fps"). ``Fraction(key)`` reads one back."""
    return [(str(r), f"{rate_text(r)} fps") for r in RATES]


# What belongs to a project and travels with it, in ``project.settings``.
PROJECT_DEFAULTS: dict[str, Any] = {
    "timeline.width": 1920, "timeline.height": 1080, "timeline.fps": Fraction(24), "timeline.sample_rate": 48000,
    "audio.pan_law": 0.0,  # dB in the middle
    "proxy.folder": "",  # "" is beside the project file
}


def project_setting(project: Project, key: str) -> Any:
    """The project's own value, else what its first timeline uses, else the default."""
    if key in project.settings:
        return project.settings[key]
    if key.startswith("timeline.") and project.timelines:
        return getattr(project.timelines[0], key.split(".")[1])
    return PROJECT_DEFAULTS.get(key)


def timeline_format(project: Project) -> dict[str, Any]:
    """Arguments for ``new_timeline`` that follow the project's settings."""
    return {k: project_setting(project, f"timeline.{k}") for k in ("width", "height", "fps", "sample_rate")}
