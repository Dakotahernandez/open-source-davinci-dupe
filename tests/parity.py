"""Checks that an effect's WGSL gives the same picture as its numpy version.

    from parity import check_parity
    def test_blur_gpu():
        check_parity("blur.gaussian", {"radius": 12})

Skips where there is no graphics adapter. A software adapter is fine.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import Any

import numpy as np
import pytest

from splicewell.effects import registry
from splicewell.effects.registry import RenderContext

GPU_TOLERANCE_MEAN = 2.0 / 255  # as in helpers.py, which also needs the media package
GPU_TOLERANCE_MAX = 10.0 / 255


@lru_cache(1)
def _runner():
    from splicewell.engine.gpu.device import Device, GpuUnavailable, Recorder
    from splicewell.engine.gpu.kernels import EffectRunner

    try:
        return EffectRunner(Recorder(Device()))
    except GpuUnavailable as e:
        return str(e)


def gpu_runner():
    r = _runner()
    if isinstance(r, str):
        pytest.skip(f"no graphics adapter: {r}")
    return r


@lru_cache(8)
def test_image(w: int = 160, h: int = 90, seed: int = 0) -> np.ndarray:
    """Ramps, saturated bars, hard edges, noise, some values outside 0..1, and soft and empty alpha."""
    x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    img = np.stack([x, y, 1 - x, np.ones_like(x)], -1).astype(np.float32)
    bars = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1], [0, 0, 0]], np.float32)
    img[: h // 5, :, :3] = bars[(np.arange(w) * 8 // w + seed) % 8]
    cy, cx = h * 0.55, w * (0.3 + 0.1 * (seed % 4))
    yy, xx = np.mgrid[:h, :w]
    img[(yy - cy) ** 2 + (xx - cx) ** 2 < (h * 0.15) ** 2, :3] = (0.8, 0.55, 0.45)
    rng = np.random.default_rng(seed + 5)
    img[h // 2 : h // 2 + h // 6, w // 2 : w // 2 + w // 4, :3] = rng.random((h // 6, w // 4, 3), np.float32)
    img[-h // 8 :, : w // 4, :3] = np.linspace(-0.2, 1.6, w // 4, dtype=np.float32)[:, None]
    img[..., 3] = np.clip((1.05 - x) * 6 + 0.2 * (seed % 2), 0, 1)
    img[h // 3 : h // 3 + h // 10, w // 2 : w // 2 + w // 10, 3] = 0
    img.setflags(write=False)
    return img


test_image.__test__ = False


def check_parity(effect_id: str, params: dict[str, Any] | None = None, img: np.ndarray | None = None, img_b: np.ndarray | None = None,
                 *, tol_mean: float = GPU_TOLERANCE_MEAN, tol_max: float = GPU_TOLERANCE_MAX, **ctx_fields) -> tuple[float, float]:
    """Fail when numpy and WGSL differ too much. Returns the (mean, max) difference.

    ``params`` may leave out the defaults. ``ctx_fields`` set RenderContext fields: progress, frame,
    scale, duration, seed. Colours are compared multiplied by alpha, since the colour of an empty pixel
    means nothing, and values above 1 are compared relative to their size.
    """
    d = registry.get(effect_id)
    assert d is not None, f"unknown effect {effect_id}"
    assert d.cpu is not None and d.gpu is not None, f"{effect_id} needs both a cpu and a gpu version"
    p = d.defaults() | (params or {})
    unknown = set(p) - {q.id for q in d.params}
    assert not unknown, f"{effect_id} has no param {sorted(unknown)}"
    if img is None:
        img = test_image()
    h, w = img.shape[:2]
    ctx = RenderContext(w, h, **({"scale": w / 1920, "frame": 7.0, "fps": Fraction(24), "duration": 48, "progress": 0.4, "seed": 99} | ctx_fields))
    run = gpu_runner()
    rec = run.rec
    if d.category == "transition":
        img_b = test_image(w, h, 1) if img_b is None else img_b
        want = d.cpu(img, img_b, p, ctx)
        out = run.run(d, p, ctx, rec.upload(img.astype(np.float32)), rec.upload(img_b.astype(np.float32)))
    elif d.category in ("generator", "title"):
        want = d.cpu(None, p, ctx)
        out = run.run(d, p, ctx)
    else:
        want = d.cpu(img, p, ctx)
        out = run.run(d, p, ctx, rec.upload(img.astype(np.float32)))
    got = rec.read(out).astype(np.float32)
    want = np.asarray(want, np.float32)
    assert np.isfinite(want).all(), f"{effect_id}: numpy gives values that are not finite"
    assert np.isfinite(got).all(), f"{effect_id}: WGSL gives values that are not finite"
    if d.category == "matte":
        got = got[..., 0]
        assert want.shape == (h, w)
    else:
        assert want.shape == got.shape, f"{effect_id}: sizes differ, numpy {want.shape}, WGSL {got.shape}"
        got = np.concatenate([got[..., :3] * got[..., 3:], got[..., 3:]], -1)
        want = np.concatenate([want[..., :3] * want[..., 3:], want[..., 3:]], -1)
    diff = np.abs(got - want) / np.maximum(1, np.abs(want))
    mean, worst = float(diff.mean()), float(diff.max())
    at = np.unravel_index(int(diff.argmax()), diff.shape)
    assert mean <= tol_mean and worst <= tol_max, (
        f"{effect_id} {params or {}}: mean difference {mean * 255:.2f}/255 (allowed {tol_mean * 255:.1f}), worst {worst * 255:.2f}/255 "
        f"(allowed {tol_max * 255:.1f}) at {tuple(int(i) for i in at)}: numpy {want[at]:.4f}, WGSL {got[at]:.4f}")
    return mean, worst
