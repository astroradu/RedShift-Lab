from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine.line import missing_in
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.rcastro import tool
from redshift_lab.rcastro.settings import Bxt, Nxt, Product, Sxt

_AROUND = 64
_LEAST_NOISE = 1e-5


class Measured(NamedTuple):
    low: float
    high: float
    missing: NDArray[np.bool_] | None
    deviation: float


def measure(image: Image, job: Job) -> Measured:
    pixels = image.levels[0]
    missing = missing_in(list(pixels))
    low, high = min(float(pixels.min()), 0.0), max(float(pixels.max()), 1.0)
    job.progress(1)
    return Measured(low, high, missing, max(min(_noise(plane) for plane in pixels), _LEAST_NOISE))


def _noise(plane: Pixels) -> float:
    step = max(plane.shape[0] // 1000, 1)
    apart = np.abs(np.diff(plane[::step], axis=1))
    apart = apart[apart > 0]
    return 1.4826 * float(np.median(apart)) / 2**0.5 if apart.size else 0.0


def remover[Settings: (Nxt, Bxt, Sxt)](product: Product) -> Callable[..., Pixels]:
    def removed(
        image: Image, measured: Measured, settings: Settings, job: Job, area: Area | None = None
    ) -> Pixels:
        _, height, width = image.shape
        x, y, w, h = area or Area(0, 0, width, height)
        left, top = max(x - _AROUND, 0), max(y - _AROUND, 0)
        rows, columns = (
            slice(top, min(y + h + _AROUND, height)),
            slice(left, min(x + w + _AROUND, width)),
        )
        pixels = image.levels[0][:, rows, columns]
        span = np.float32(measured.high - measured.low)
        out = tool.process(
            product,
            (pixels - np.float32(measured.low)) / span,
            settings.flags(len(pixels) == 3),
            job,
        )
        out *= -span
        out += pixels - np.float32(measured.low)
        if measured.missing is not None:
            out[:, measured.missing[rows, columns]] = 0
        inside: Pixels = out[:, y - top : y - top + h, x - left : x - left + w]
        return inside

    return removed


def stars_of(before: Pixels, after: Pixels, unscreen: bool) -> Pixels:
    out: Pixels = before - after
    if unscreen:
        out /= np.maximum(1 - after, 1e-3)
    np.maximum(out, 0, out=out)
    out /= np.maximum(out.max(0), 1)
    return out
