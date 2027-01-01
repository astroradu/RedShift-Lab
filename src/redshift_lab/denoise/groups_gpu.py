from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from redshift_lab.gpu.device import Card, GpuError, Shaders
from redshift_lab.imaging.image import Pixels
from redshift_lab.jobs import Job

_APART = 16
_BUDGET = 128 * 1024**2
_AT_ONCE = 32

_WORK = np.dtype([
    ("width", "i4"), ("height", "i4"), ("first", "i4"), ("rows", "i4"),
    ("channels", "i4"), ("step", "i4"), ("most", "u4"), ("guided", "u4"),
    ("far", "f4"), ("limit", "f4"), ("boost", "f4"), ("none", "f4"),
    ("column", "u4"), ("row", "u4"), ("columns", "u4"), ("end", "u4"),
])


@lru_cache(1)
def _shaders_of(card: Card) -> Shaders:
    return card.shaders(Path(__file__).with_name("groups.wgsl"))


def filter_on(
    card: Card, noisy: Pixels, guide: Pixels | None, tables: Pixels, shared: Pixels, step: int, reach: int, patch: int, most: int,
    far: float, limit: float, boost: float, job: Job, start: float, end: float,
) -> tuple[Pixels, Pixels]:
    channels, height, width = noisy.shape
    down, across = (-(-(size - patch) // step) + 1 for size in (height, width))
    halo = 2 * reach + patch
    room = min(_BUDGET, card.largest) // (4 * channels * width) - halo
    band = min(room // step // _APART * _APART, down)
    if band < 1:
        raise GpuError("the image is too wide for it")
    shaders, work = _shaders_of(card), card.buffer(_WORK.itemsize)
    known = card.filled(tables)
    four = np.zeros((4, shared[0].size), np.float32)
    four[:channels] = shared.reshape(channels, -1)
    apart = card.filled(four.T)
    total, weight = np.zeros_like(noisy), np.zeros_like(noisy)
    numbers = np.zeros(1, _WORK)
    for name, value in {
        "width": width, "height": height, "channels": channels, "step": step, "most": most, "guided": guide is not None,
        "far": far, "limit": limit * limit, "boost": boost, "columns": across,
    }.items():
        numbers[name] = value
    bands = range(0, down, band)
    for n, top in enumerate(bands):
        last = min(top + band, down)
        y0 = max(top * step - reach, 0)
        y1 = min(min((last - 1) * step, height - patch) + reach + patch, height)
        numbers["first"], numbers["rows"], numbers["end"] = y0, y1 - y0, last
        part = np.s_[:, y0:y1]
        seen = card.filled(noisy[part])
        clean = seen if guide is None else card.filled(guide[part])
        sums, weights = card.buffer(seen.size), card.buffer(seen.size)
        buffers: dict[int, Any] = {0: work, 1: seen, 2: clean, 3: known, 4: sums, 5: weights, 6: apart}
        for turn in range(_APART**2):
            row, column = divmod(turn, _APART)
            if row < last - top and column < across:
                numbers["row"], numbers["column"] = top + row, column
                card.write(work, numbers)
                groups = -(-(across - column) // _APART), -(-(last - top - row) // _APART), 1
                shaders.run("filter_group", buffers, groups)
            if turn % _AT_ONCE == _AT_ONCE - 1:
                card.finish()
                job.check()
                job.progress(start + (end - start) * (n + (turn + 1) / _APART**2) / len(bands))
        total[part] += card.read(sums, np.float32, seen.size // 4).reshape(channels, y1 - y0, width)
        weight[part] += card.read(weights, np.float32, seen.size // 4).reshape(channels, y1 - y0, width)
        for buffer in {id(b): b for b in (seen, clean, sums, weights)}.values():
            buffer.destroy()
    return total, weight
