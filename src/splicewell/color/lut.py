"""Lookup tables: read .cube, .3dl and Hald pictures, apply them, bake a grade and write .cube.

A cube is an array ``(n, n, n, 3)`` indexed ``[blue][green][red]``, so red runs fastest when it is
flattened, which is the order of a .cube file.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import numpy as np

from .images import file_key, load_image

MAX_3D = 129
MAX_1D = 65536
SUFFIXES = (".cube", ".3dl", ".png", ".tif", ".tiff")


class LutError(ValueError):
    """The file can't be used. The message is written for the person who picked it."""


@dataclass(frozen=True, eq=False)
class Lut:
    title: str = ""
    shaper: np.ndarray | None = None  # (n, 3), applied first
    cube: np.ndarray | None = None  # (n, n, n, 3)
    shaper_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    shaper_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    cube_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cube_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
    comments: tuple[str, ...] = field(default=())

    @property
    def size(self) -> int:
        return len(self.cube) if self.cube is not None else len(self.shaper) if self.shaper is not None else 0

    def describe(self) -> str:
        parts = []
        if self.shaper is not None:
            parts.append(f"1D, {len(self.shaper)} steps")
        if self.cube is not None:
            parts.append(f"3D, {len(self.cube)} points a side")
        return " and ".join(parts)

    def apply(self, rgb: np.ndarray) -> np.ndarray:
        """Values outside the table's input range are held at its edge, as LUT boxes do."""
        x = np.asarray(rgb, np.float32)
        if self.shaper is not None:
            lo, hi = np.float32(self.shaper_min), np.float32(self.shaper_max)
            n = len(self.shaper)
            t = np.clip((x - lo) / (hi - lo), 0, 1) * (n - 1)
            i = np.minimum(t.astype(np.int32), n - 2)
            f = t - i
            ch = np.arange(3)
            a = self.shaper[i, ch]
            x = a + (self.shaper[i + 1, ch] - a) * f
        if self.cube is not None:
            lo, hi = np.float32(self.cube_min), np.float32(self.cube_max)
            x = tetrahedral(self.cube, (x - lo) / (hi - lo))
        return x


def tetrahedral(cube: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Tetrahedral interpolation in 0..1. Greys use only the grey diagonal, so neutrals stay clean."""
    n = len(cube)
    flat = cube.reshape(-1, 3)
    t = np.clip(x, 0, 1) * (n - 1)
    i = np.minimum(t.astype(np.int32), n - 2)
    f = t - i
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    base = i[..., 0] + n * i[..., 1] + n * n * i[..., 2]
    # Walk from the low corner to the high one, along the axis with the largest fraction first.
    first = np.where((r >= g) & (r >= b), 1, np.where(g >= b, n, n * n))
    last = np.where((b <= r) & (b <= g), n * n, np.where(g <= r, n, 1))
    top = base + 1 + n + n * n
    f1 = np.maximum(np.maximum(r, g), b)
    f3 = np.minimum(np.minimum(r, g), b)
    f2 = r + g + b - f1 - f3
    out = flat[base] * (1 - f1)[..., None]
    out += flat[base + first] * (f1 - f2)[..., None]
    out += flat[top - last] * (f2 - f3)[..., None]
    out += flat[top] * f3[..., None]
    return out


def identity_cube(n: int) -> np.ndarray:
    v = np.linspace(0, 1, n, dtype=np.float32)
    b, g, r = np.meshgrid(v, v, v, indexing="ij")
    return np.stack([r, g, b], -1)


def bake(fn: Callable[[np.ndarray], np.ndarray], size: int = 33, title: str = "") -> Lut:
    """Sample ``fn``, which takes and gives (h, w, 3) colours, on a regular cube over 0..1."""
    grid = identity_cube(size)
    out = np.asarray(fn(grid.reshape(size, size * size, 3)), np.float32).reshape(size, size, size, 3)
    return Lut(title, cube=out)


# ---------------------------------------------------------------- files


def read(path: str | os.PathLike) -> Lut:
    """Any supported LUT file. Raises LutError with a message fit to show."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUFFIXES:
        raise LutError(f"{p.name} is not a LUT this app can read. Use a .cube or .3dl file, or a Hald picture.")
    if ext in (".png", ".tif", ".tiff"):
        return _read_hald(p)
    try:
        if p.stat().st_size > 200_000_000:
            raise LutError(f"{p.name} is too large to be a LUT.")
        text = p.read_text("utf-8-sig", errors="replace")
    except OSError as e:
        raise LutError(f"{p.name} could not be opened: {e.strerror or e}.") from e
    return parse_cube(text, p.name) if ext == ".cube" else parse_3dl(text, p.name)


def _rows(lines: list[tuple[int, str]], name: str) -> np.ndarray:
    try:
        a = np.array(" ".join(s for _, s in lines).split(), np.float32)
        if a.size == 3 * len(lines):
            if not np.isfinite(a).all():
                raise LutError(f"{name} holds values that are not numbers.")
            return a.reshape(-1, 3)
    except ValueError:
        pass
    for at, s in lines:  # find the line to name in the message
        parts = s.split()
        try:
            ok = len([float(q) for q in parts]) == 3
        except ValueError:
            ok = False
        if not ok:
            raise LutError(f"{name}, line {at}: expected three numbers but found \"{s[:40]}\".")
    raise LutError(f"{name} could not be read.")


def parse_cube(text: str, name: str = "The LUT") -> Lut:
    title, n1, n3 = "", 0, 0
    ranges: dict[str, tuple[float, ...]] = {}
    comments: list[str] = []
    data: list[tuple[int, str]] = []
    for at, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        if s[0] == "#":
            comments.append(s[1:].strip())
            continue
        if s[0] in "+-.0123456789":
            data.append((at, s.split("#")[0]))
            continue
        key, _, rest = s.partition(" ") if " " in s else s.partition("\t")
        key, rest = key.upper(), rest.split("#")[0].strip() if key.upper() != "TITLE" else rest.strip()
        try:
            if key == "TITLE":
                title = rest.strip('"')
            elif key == "LUT_1D_SIZE":
                n1 = int(rest)
            elif key == "LUT_3D_SIZE":
                n3 = int(rest)
            elif key in ("DOMAIN_MIN", "DOMAIN_MAX", "LUT_1D_INPUT_RANGE", "LUT_3D_INPUT_RANGE"):
                v = tuple(float(q) for q in rest.split())
                if len(v) != (3 if key.startswith("DOMAIN") else 2):
                    raise ValueError
                ranges[key] = v
            elif key[:3] in ("NAN", "INF"):
                raise LutError(f"{name}, line {at}: holds a value that is not a number.")
            # Other keywords are skipped: programs add their own.
        except LutError:
            raise
        except ValueError:
            raise LutError(f"{name}, line {at}: \"{s[:40]}\" could not be understood.") from None
    if not n1 and not n3:
        raise LutError(f"{name} does not say how large it is. A .cube file needs a LUT_1D_SIZE or LUT_3D_SIZE line.")
    if n1 and not 2 <= n1 <= MAX_1D:
        raise LutError(f"{name} has a 1D size of {n1}. It must be 2 to {MAX_1D}.")
    if n3 and not 2 <= n3 <= MAX_3D:
        raise LutError(f"{name} has a 3D size of {n3}. This app reads 2 to {MAX_3D}.")
    want = n1 + n3**3
    if len(data) != want:
        raise LutError(f"{name} should have {want} lines of colour values but has {len(data)}. It may be cut short.")
    rows = _rows(data, name)

    def span(key: str) -> tuple[tuple, tuple]:
        lo, hi = ranges.get("DOMAIN_MIN", (0.0,) * 3), ranges.get("DOMAIN_MAX", (1.0,) * 3)
        if key in ranges:
            lo, hi = (ranges[key][0],) * 3, (ranges[key][1],) * 3
        if any(h - l <= 1e-9 for l, h in zip(lo, hi, strict=True)):
            raise LutError(f"{name}: the end of its input range is not above the start.")
        return lo, hi

    s0, s1 = span("LUT_1D_INPUT_RANGE")
    # In a file with both tables, the domain is that of the first. The second reads the first's output.
    c0, c1 = ((0.0,) * 3, (1.0,) * 3) if n1 and "LUT_3D_INPUT_RANGE" not in ranges else span("LUT_3D_INPUT_RANGE")
    return Lut(title, rows[:n1] if n1 else None, rows[n1:].reshape(n3, n3, n3, 3) if n3 else None, s0, s1, c0, c1, tuple(comments))


def parse_3dl(text: str, name: str = "The LUT") -> Lut:
    """Integer cubes with a first line of input steps. Blue runs fastest in these files."""
    mesh = None
    data: list[tuple[int, str]] = []
    for at, raw in enumerate(text.splitlines(), 1):
        s = raw.split("#")[0].strip()
        if not s or s[0] not in "-.0123456789" or s.upper().startswith("3DMESH"):
            continue
        if mesh is None and len(s.split()) != 3:
            try:
                mesh = np.array(s.split(), float)
            except ValueError:
                raise LutError(f"{name}, line {at}: the list of input steps could not be read.") from None
            continue
        data.append((at, s))
    n = round(len(data) ** (1 / 3))
    if n < 2 or n**3 != len(data) or n > MAX_3D:
        raise LutError(f"{name} has {len(data)} lines of colour values, which do not make a cube. It may be cut short.")
    if mesh is not None and len(mesh) == n:
        step = np.diff(mesh)
        if (step <= 0).any():
            raise LutError(f"{name}: its input steps do not go up.")
    rows = _rows(data, name)
    top = float(rows.max())
    full = 1.0 if top <= 1.5 else next((q for q in (1023, 4095, 16383) if top <= q), 65535)  # 10, 12, 14 or 16 bit
    cube = (rows / full).reshape(n, n, n, 3).transpose(2, 1, 0, 3).copy()
    shaper = None
    if mesh is not None and len(mesh) == n:
        even = np.linspace(mesh[0], mesh[-1], n)
        if np.abs(mesh - even).max() > (mesh[-1] - mesh[0]) / n * 0.1:  # uneven steps: undo them with a 1D table first
            x = np.linspace(0, 1, 1024)
            y = np.interp(x, (mesh - mesh[0]) / (mesh[-1] - mesh[0]), np.linspace(0, 1, n))
            shaper = np.repeat(y[:, None], 3, 1).astype(np.float32)
    return Lut("", shaper, cube.astype(np.float32))


def _read_hald(p: Path) -> Lut:
    img = load_image(str(p))
    if img is None:
        raise LutError(f"{p.name} could not be opened as a picture.")
    h, w = img.shape[:2]
    level = round(w ** (1 / 3))
    n = level * level
    if w != h or level**3 != w or n < 4 or n > MAX_3D:
        raise LutError(f"{p.name} is {w} x {h}. A Hald picture is square with sides of 64, 125, 216, 343, 512 or 1000 pixels.")
    return Lut("", cube=img[..., :3].reshape(n, n, n, 3).copy())


def format_cube(lut: Lut) -> str:
    out = []
    if lut.title:
        out.append('TITLE "' + lut.title.replace('"', "'").replace("\n", " ") + '"')
    out += [f"# {c}" for c in lut.comments]

    def rng(v) -> str:
        return " ".join(f"{q:.6f}" for q in v)

    both = lut.shaper is not None and lut.cube is not None
    if lut.shaper is not None:
        out.append(f"LUT_1D_SIZE {len(lut.shaper)}")
    if lut.cube is not None:
        out.append(f"LUT_3D_SIZE {len(lut.cube)}")
    lo, hi = (lut.shaper_min, lut.shaper_max) if lut.shaper is not None else (lut.cube_min, lut.cube_max)
    out += [f"DOMAIN_MIN {rng(lo)}", f"DOMAIN_MAX {rng(hi)}"]
    if both and (lut.cube_min != (0.0,) * 3 or lut.cube_max != (1.0,) * 3):
        out.append(f"LUT_3D_INPUT_RANGE {lut.cube_min[0]:.6f} {lut.cube_max[0]:.6f}")
    rows = np.concatenate([t.reshape(-1, 3) for t in (lut.shaper, lut.cube) if t is not None])
    body = ("%.6f %.6f %.6f\n" * len(rows)) % tuple(rows.reshape(-1).tolist())
    return "\n".join(out) + "\n" + body


def write_cube(lut: Lut, path: str | os.PathLike) -> None:
    """Written beside the target first, so a full disk never leaves half a LUT under the real name."""
    p = Path(path)
    tmp = p.with_name(p.name + ".part")
    try:
        tmp.write_text(format_cube(lut), "ascii", errors="replace", newline="\n")
        os.replace(tmp, p)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise LutError(f"{p.name} could not be written: {e.strerror or e}.") from e


# ---------------------------------------------------------------- shared cache for the renderers

_cache: OrderedDict[tuple, Lut | LutError] = OrderedDict()
_lock = Lock()


def load(path: str) -> Lut | None:
    """The LUT at ``path``, kept until the file changes. None when it can't be used, see ``problem``."""
    r = _fetch(path)
    return r if isinstance(r, Lut) else None


def problem(path: str) -> str:
    """Why ``path`` can't be used, or "" when it is fine or not set."""
    r = _fetch(path) if path else None
    return str(r) if isinstance(r, LutError) else ""


def _fetch(path: str) -> Lut | LutError | None:
    if not path:
        return None
    key = file_key(path)
    if key is None:
        return LutError(f"{Path(path).name} is missing. Pick the file again.")
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit
    try:
        r: Lut | LutError = read(path)
    except LutError as e:
        r = e
    with _lock:
        _cache[key] = r
        while len(_cache) > 32:
            _cache.popitem(last=False)
    return r
