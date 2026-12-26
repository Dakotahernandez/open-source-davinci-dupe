"""Shows a node's matte in the viewer, by changing the plan of what is drawn and nothing in the project."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from ...engine.plan import FramePlan, FxPlan, LayerPlan, NodePlan, TransitionPlan, fx_plans
from ...model.types import EffectInstance

MODES = (("off", "Picture"), ("matte", "Matte"), ("isolate", "Selection on grey"))


def _flat(level: float) -> tuple[FxPlan, ...]:
    c = (level, level, level, 1.0)
    return (FxPlan("color.tint", {"black": c, "white": c, "amount": 1.0}),)


def _grey() -> tuple[FxPlan, ...]:
    return fx_plans((EffectInstance("color.black_white"),), 0)


def matte_nodes(nodes: tuple[NodePlan, ...], node_id: str, mode: str) -> tuple[NodePlan, ...]:
    """The graph cut off at ``node_id`` and drawing that node's matte, or its result over grey."""
    at = next((i for i, n in enumerate(nodes) if n.id == node_id), -1)
    if at < 0:
        return nodes
    n = nodes[at]
    # The node as it is, then its input once more as the bottom layer, then its selection on top.
    src = replace(n, id="view.src", effects=(), matte=(), invert_matte=False, opacity=1.0)
    below = NodePlan("view.below", _flat(0.0) if mode == "matte" else _grey(), (), False, ("view.src",), "serial", 1.0)
    top = NodePlan("view.top", _flat(1.0) if mode == "matte" else n.effects, n.matte, n.invert_matte, ("view.src",), "serial", 1.0)
    join = NodePlan("view.join", (), (), False, ("view.below", "view.top"), "layer", 1.0)
    return (*nodes[:at], src, below, top, join)


@dataclass(frozen=True)
class MatteView:
    """``player.plan_view``. ``clip_id`` is "" for the timeline's own grade."""

    clip_id: str
    node_id: str
    mode: str

    def __call__(self, plan: FramePlan) -> FramePlan:
        if not self.clip_id:
            return replace(plan, grade=matte_nodes(plan.grade, self.node_id, self.mode)) if plan.grade else plan

        def layer(l: LayerPlan | None) -> LayerPlan | None:
            if l is None or l.clip_id != self.clip_id or not l.grade:
                return l
            return replace(l, grade=matte_nodes(l.grade, self.node_id, self.mode))

        items = tuple(replace(i, a=layer(i.a), b=layer(i.b)) if isinstance(i, TransitionPlan) else layer(i) for i in plan.items)
        return replace(plan, items=items, grade=())


def view_for(target, mode: str) -> Callable[[FramePlan], FramePlan] | None:
    n = target.node
    if mode == "off" or not target.active or not n.matte:
        return None
    clip = target.clip
    return MatteView(clip.id if clip else "", n.id, mode)
