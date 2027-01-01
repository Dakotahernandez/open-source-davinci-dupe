"""ASC colour decision lists: ten numbers that carry a basic grade between programs.

The rule is ``out = max(in * slope + offset, 0) ** power``, then saturation around Rec.709 luma.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import ops

NS = "urn:ASC:CDL:v1.2"


class CdlError(ValueError):
    """The file can't be used. The message is written for the person who picked it."""


@dataclass(frozen=True)
class Cdl:
    slope: tuple[float, float, float] = (1.0, 1.0, 1.0)
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    power: tuple[float, float, float] = (1.0, 1.0, 1.0)
    saturation: float = 1.0
    id: str = ""
    description: str = ""

    def params(self) -> dict:
        """Params for the effect ``color.cdl``."""
        return {"slope": (*self.slope, 1.0), "offset": (*self.offset, 0.0), "power": (*self.power, 1.0), "saturation": self.saturation}

    @staticmethod
    def from_params(p: dict, id: str = "", description: str = "") -> Cdl:
        s, o, w = p.get("slope", (1,) * 4), p.get("offset", (0,) * 4), p.get("power", (1,) * 4)
        return Cdl(tuple(float(q * s[3]) for q in s[:3]), tuple(float(q + o[3]) for q in o[:3]), tuple(float(q * w[3]) for q in w[:3]),
                   float(p.get("saturation", 1.0)), id, description)


def apply(rgb: np.ndarray, c: Cdl, clamp: bool = False) -> np.ndarray:
    """With ``clamp`` it follows the published rule and limits to 0..1. Without, values above 1 are kept
    and values below 0 skip the power, so nothing is lost."""
    x = rgb * np.float32(c.slope) + np.float32(c.offset)
    if clamp:
        x = np.clip(x, 0, 1)
    if any(p != 1 for p in c.power):
        x = np.where(x > 0, np.maximum(x, 1e-9) ** np.float32(c.power), x)
    if c.saturation != 1:
        y = ops.luma(x)[..., None]
        x = y + (x - y) * c.saturation
    return np.clip(x, 0, 1) if clamp else x


def from_primaries(p: dict) -> tuple[Cdl, list[str]]:
    """The CDL equal to a primaries effect, and the names of the controls a CDL can't hold."""
    lift, gamma, gain, off = (p.get(k, d) for k, d in (("lift", (0,) * 4), ("gamma", (1,) * 4), ("gain", (1,) * 4), ("offset", (0,) * 4)))
    slope, offset, power = [], [], []
    for i in range(3):
        l, g, o = lift[i] + lift[3], gain[i] * gain[3], off[i] + off[3]
        slope.append(g * (1 - l))
        offset.append(g * l + o)
        power.append(1 / max(gamma[i] * gamma[3], 0.01))
    lost = []
    k = p.get("contrast", 1.0)
    if k != 1:
        if all(q == 1 for q in power):
            slope, offset = [s * k for s in slope], [o * k + p.get("pivot", 0.41) * (1 - k) for o in offset]
        else:
            lost.append("contrast")
    lost += [n for n in ("temperature", "tint", "shadows", "highlights", "midtone_detail", "color_boost", "hue") if p.get(n, 0)]
    return Cdl(tuple(slope), tuple(offset), tuple(power), float(p.get("saturation", 1.0))), lost


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse(text: str | bytes, name: str = "The file") -> list[Cdl]:
    """Every correction in a .cdl, .ccc or .cc file."""
    raw = text if isinstance(text, bytes) else text.encode()
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise CdlError(f"{name} holds definitions that a colour decision list does not need, so it was not opened.")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as e:
        raise CdlError(f"{name} is not a colour decision list: {e}.") from e
    out = []
    for cc in root.iter():
        if _local(cc.tag) != "ColorCorrection":
            continue
        v: dict = {}
        for el in cc.iter():
            t = _local(el.tag)
            try:
                if t in ("Slope", "Offset", "Power"):
                    q = tuple(float(s) for s in (el.text or "").split())
                    if len(q) != 3 or not np.isfinite(q).all():
                        raise ValueError
                    v[t.lower()] = q
                elif t == "Saturation":
                    v["saturation"] = float(el.text or "")
                elif t.endswith("Description") and el.text:
                    v.setdefault("description", el.text.strip())
            except ValueError:
                raise CdlError(f"{name}: the {t.lower()} \"{(el.text or '').strip()[:40]}\" could not be understood.") from None
        out.append(Cdl(**v, id=cc.get("id", "")))
    if not out:
        raise CdlError(f"{name} holds no colour correction.")
    return out


def read(path: str | os.PathLike) -> list[Cdl]:
    p = Path(path)
    try:
        return parse(p.read_bytes(), p.name)
    except OSError as e:
        raise CdlError(f"{p.name} could not be opened: {e.strerror or e}.") from e


def write(path: str | os.PathLike, items: list[Cdl]) -> None:
    """``.cc`` holds one correction. ``.ccc`` and ``.cdl`` hold any number."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".cc" and len(items) != 1:
        raise CdlError("A .cc file holds one correction. Use .ccc or .cdl for more.")
    ET.register_namespace("", NS)

    def q(t: str) -> str:
        return f"{{{NS}}}{t}"

    def fill(cc: ET.Element, c: Cdl) -> None:
        if c.id:
            cc.set("id", c.id)
        sop = ET.SubElement(cc, q("SOPNode"))
        if c.description:
            ET.SubElement(sop, q("Description")).text = c.description
        for t, v in (("Slope", c.slope), ("Offset", c.offset), ("Power", c.power)):
            ET.SubElement(sop, q(t)).text = " ".join(f"{x:.6f}" for x in v)
        ET.SubElement(ET.SubElement(cc, q("SatNode")), q("Saturation")).text = f"{c.saturation:.6f}"

    if ext == ".cc":
        root = ET.Element(q("ColorCorrection"))
        fill(root, items[0])
    else:
        root = ET.Element(q("ColorDecisionList" if ext == ".cdl" else "ColorCorrectionCollection"))
        for c in items:
            parent = ET.SubElement(root, q("ColorDecision")) if ext == ".cdl" else root
            fill(ET.SubElement(parent, q("ColorCorrection")), c)
    ET.indent(root)
    try:
        ET.ElementTree(root).write(p, "utf-8", xml_declaration=True)
    except OSError as e:
        raise CdlError(f"{p.name} could not be written: {e.strerror or e}.") from e
