"""Turns a grade into a LUT file, for monitors and other programs."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..effects import registry
from ..effects.registry import RenderContext
from ..model.types import Grade
from .lut import Lut, LutError, identity_cube

_VIEW = frozenset(("color.false_color", "color.gamut_warning"))
_REFINE = ("grow", "blur")


def is_pointwise(type_id: str, params: dict[str, Any]) -> bool:
    """True when the effect looks at each pixel alone, so that a LUT can hold it."""
    if type_id == "color.primaries":
        return not params.get("midtone_detail")
    if type_id in ("matte.qualifier", "matte.luma"):
        return not any(params.get(k) for k in _REFINE)
    return type_id.startswith("color.") and registry.get(type_id) is not None


def bake_grade(grade: Grade, frame: float = 0.0, size: int = 33, title: str = "") -> tuple[Lut, list[str]]:
    """(the LUT, what it could not hold). Input and output are the timeline's own colours, 0..1.

    Effects that need neighbouring pixels are left out. So is a whole node with a shape or a
    picture matte, because a LUT does not know where in the picture a colour is.
    """
    from ..engine.cpu import run_grade
    from ..engine.plan import grade_plan

    if not 2 <= size <= 129:
        raise LutError("A LUT can have 2 to 129 points a side.")
    from dataclasses import replace

    left_out: list[str] = []
    nodes = []
    for i, n in enumerate(grade_plan(grade, frame)):
        name = next((g.label for g in grade.nodes if g.id == n.id and g.label), f"Node {i + 1}")
        bad = [fx for fx in n.matte if not is_pointwise(fx.type, fx.params)]
        if bad and (n.effects or n.matte):
            left_out.append(f"{name}: {registry.get(bad[0].type).name}")
            nodes.append(replace(n, effects=(), matte=()))
            continue
        keep = []
        for fx in n.effects:
            if fx.type in _VIEW:
                continue
            p = fx.params
            if fx.type == "color.primaries" and p.get("midtone_detail"):
                left_out.append(f"{name}: Midtone detail")
                fx = replace(fx, params=p | {"midtone_detail": 0.0})
            elif not is_pointwise(fx.type, p):
                left_out.append(f"{name}: {registry.get(fx.type).name}")
                continue
            keep.append(fx)
        nodes.append(replace(n, effects=tuple(keep)))
    grid = np.ones((size, size * size, 4), np.float32)
    grid[..., :3] = identity_cube(size).reshape(size, size * size, 3)
    out = run_grade(grid, tuple(nodes), RenderContext(size * size, size, frame=frame)) if nodes else grid
    return Lut(title, cube=np.ascontiguousarray(out[..., :3], np.float32).reshape(size, size, size, 3), comments=("Made with Splicewell",)), left_out
