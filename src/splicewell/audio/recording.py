"""Writing recorded sound to a file."""

from __future__ import annotations

import os
import wave
from pathlib import Path

import numpy as np


def write_wav(path: str | Path, x: np.ndarray, rate: int) -> None:
    """24-bit WAV from float32 ``(n, channels)``. Written beside its final name first, so no half file is left."""
    x = x if x.ndim == 2 else x[:, None]
    ints = np.clip(np.rint(x.astype(np.float64) * 8388607), -8388608, 8388607).astype("<i4")
    raw = ints.reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    tmp = Path(path).with_suffix(".partial")
    try:
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(x.shape[1])
            w.setsampwidth(3)
            w.setframerate(rate)
            w.writeframes(raw)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
