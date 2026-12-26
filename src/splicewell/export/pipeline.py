"""Keeps frames and sound coming in order while several are being made at once."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np


class Ordered:
    """Runs ``jobs`` in threads, at most ``depth`` ahead, and yields the results in order.

    ``steps`` are functions run one after the other on each item, each in a pool of its own size, so
    one GPU thread can feed several converting threads. An item equal to the one before it is not made
    again. Use it in a ``with`` block: leaving early drops what is not started and waits for the rest.
    """

    def __init__(self, items: Iterable[Any], steps: list[tuple[Callable[[Any], Any], int]], depth: int):
        self._items = iter(items)
        self._steps = steps
        self._pools = [ThreadPoolExecutor(n, thread_name_prefix=f"export-{i}") for i, (_, n) in enumerate(steps)]
        self._depth = max(1, depth)
        self._queue: deque[Future] = deque()
        self._last: tuple[Any, Future] | None = None
        self._stopped = False

    def __enter__(self) -> Ordered:
        return self

    def __exit__(self, *_exc) -> None:
        self._stopped = True
        for p in self._pools:
            p.shutdown(wait=True, cancel_futures=True)
        self._queue.clear()

    def _submit(self, item: Any) -> Future:
        if self._last is not None and self._last[0] == item:
            return self._last[1]
        fut: Future | None = None
        for (fn, _), pool in zip(self._steps, self._pools, strict=True):
            fut = pool.submit(self._run, fn, item if fut is None else fut)
        self._last = (item, fut)
        return fut

    def _run(self, fn: Callable, arg: Any) -> Any:
        if self._stopped:
            return None
        return fn(arg.result() if isinstance(arg, Future) else arg)

    def __iter__(self) -> Iterator[Any]:
        items = self._items
        while True:
            while len(self._queue) < self._depth:
                try:
                    self._queue.append(self._submit(next(items)))
                except StopIteration:
                    break
            if not self._queue:
                return
            yield self._queue.popleft().result()


def threads_for(parallel: bool, width: int, height: int) -> tuple[int, int, int]:
    """(render threads, converting threads, frames in flight). One frame at 4K is 130 MB in float."""
    cores = os.cpu_count() or 4
    render = max(1, min(6, cores // 2)) if parallel else 1
    convert = max(2, min(6, cores // 3))
    budget = max(3, int(1.2e9 / max(1, width * height * 16)))
    return min(render, budget), min(convert, budget), min(budget, render + convert + 2)


class SoundFeed:
    """The mix from sample ``start`` to ``end`` in steady blocks, made one step ahead in a thread."""

    BLOCK = 12000

    def __init__(self, render: Callable[[int, int], np.ndarray], start: int, end: int):
        spans = [(p, min(self.BLOCK, end - p)) for p in range(start, end, self.BLOCK)]
        self._pipe = Ordered(spans, [(lambda s: (s[0], render(*s)), 1)], depth=6)
        self._it = iter(self._pipe)
        self._start = start
        self.position = 0  # samples handed out so far

    def __enter__(self) -> SoundFeed:
        return self

    def __exit__(self, *exc) -> None:
        self._pipe.__exit__(*exc)

    def until(self, sample: int | None) -> Iterator[tuple[int, np.ndarray]]:
        """Blocks as (offset from the start, samples) until ``sample`` is covered; None is all of it."""
        while sample is None or self.position < sample:
            got = next(self._it, None)
            if got is None:
                return
            pos, block = got
            self.position = pos - self._start + len(block)
            yield pos - self._start, block
