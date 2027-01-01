from typing import Any

import numpy as np

from redshift_lab.adjust.maths import as_light, grey_of, lightness
from redshift_lab.equalize.kernels import MISSING, equalize
from redshift_lab.equalize.settings import Equalize
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.rcastro.run import Measured

_PLACES = 8


def removed(image: Image, measured: Measured, s: Equalize, job: Job, area: Area | None = None) -> Pixels:
    job.log(f"Histograms over {s.radius} px, contrast up to {s.limit:g}×")
    pixels = image.levels[0]
    height, width = pixels.shape[1:]
    x, y, w, h = area or (0, 0, width, height)
    step = s.radius // _PLACES
    margin = s.radius + step
    top, left = (max(at - margin, 0) // step * step for at in (y, x))
    part = np.s_[top : y + h + margin, left : x + w + margin]
    planes = pixels[(slice(None), *part)]
    light: Pixels = np.empty(planes.shape[1:], np.float32)
    codes = np.empty(light.shape, np.uint16)

    def read(a: int, b: int) -> None:
        v = planes[:, a:b]
        light[a:b] = np.clip(v[0], 0, 1) if len(v) == 1 else lightness(np.maximum(v, 0))
        codes[a:b] = np.minimum(light[a:b] * s.bins, s.bins - 1)

    for_rows(len(light), read)
    if measured.missing is not None:
        codes[measured.missing[part]] = MISSING
    job.check()
    job.progress(0.1)
    after: Pixels = np.empty_like(light)
    reaches = shape_of(s)

    def rows(a: int, b: int) -> None:
        job.check()
        equalize(light, codes, reaches, s.bins, s.limit, step, after, a, b)

    for_rows((len(light) - 1) // step + 1, rows, least=1)
    job.progress(0.8)
    out: Pixels = np.empty((len(pixels), h, w), np.float32)

    def change(a: int, b: int) -> None:
        inside = np.s_[y - top + a : y - top + b, x - left : x - left + w]
        if len(planes) == 1:
            out[:, a:b] = light[inside] - after[inside]
        else:
            before = np.maximum(planes[(slice(None), *inside)], 0)
            out[:, a:b] = before - as_light(before, grey_of(after[inside]))
        if measured.missing is not None:
            out[:, a:b][:, measured.missing[part][inside]] = 0

    for_rows(h, change)
    out *= np.float32(s.amount)
    job.progress(1)
    return out


def shape_of(s: Equalize) -> Any:
    down = np.arange(-s.radius, s.radius + 1)
    return np.sqrt(s.radius**2 - down**2).astype(np.int64) if s.circular else np.full(len(down), s.radius)
