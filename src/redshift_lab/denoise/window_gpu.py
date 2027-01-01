from functools import lru_cache
from pathlib import Path

import numpy as np

from redshift_lab.denoise.window_kernels import REACH
from redshift_lab.gpu.device import Card, GpuError, Shaders
from redshift_lab.imaging.image import Pixels
from redshift_lab.jobs import Job

_BUDGET = 128 * 1024**2
_ROWS = 32
_AT_ONCE = 4

_WORK = np.dtype([
    ("width", "i4"), ("height", "i4"), ("first", "i4"), ("rows", "i4"),
    ("channels", "i4"), ("top", "i4"), ("limit", "f4"), ("none", "f4"),
])


@lru_cache(1)
def _shaders_of(card: Card) -> Shaders:
    return card.shaders(Path(__file__).with_name("window.wgsl"))


def smooth_on(
    card: Card, noisy: Pixels, draft: Pixels, power: Pixels, near: Pixels, tables: Pixels, limit: float,
    job: Job,
) -> Pixels:
    channels, height, width = noisy.shape[0], noisy.shape[1] - 2 * REACH, noisy.shape[2] - 2 * REACH
    band = min(_BUDGET, card.largest) // (4 * channels * noisy.shape[2]) - 2 * REACH
    if band < 1:
        raise GpuError("the image is too wide for it")
    shaders, work = _shaders_of(card), card.buffer(_WORK.itemsize)
    same = {3: card.filled(power), 4: card.filled(near), 5: card.filled(tables)}
    out: Pixels = np.empty((channels, height, width), np.float32)
    numbers = np.zeros(1, _WORK)
    numbers["width"], numbers["height"], numbers["channels"], numbers["limit"] = width, height, channels, limit
    for first in range(0, height, band):
        rows = min(band, height - first)
        numbers["first"], numbers["rows"] = first, rows
        part = np.s_[:, first : first + rows + 2 * REACH]
        seen, guide = card.filled(noisy[part]), card.filled(draft[part])
        made = card.buffer(4 * channels * rows * width)
        for n, top in enumerate(range(0, rows, _ROWS)):
            numbers["top"] = top
            card.write(work, numbers)
            groups = -(-width // 8), -(-min(_ROWS, rows - top) // 8), 1
            shaders.run("smooth_pixel", {0: work, 1: seen, 2: guide, **same, 6: made}, groups)
            if n % _AT_ONCE == _AT_ONCE - 1:
                card.finish()
                job.check()
                job.progress((first + top) / height)
        out[:, first : first + rows] = card.read(made, np.float32, channels * rows * width).reshape(channels, rows, width)
        for buffer in (seen, guide, made):
            buffer.destroy()
    job.progress(1)
    return out
