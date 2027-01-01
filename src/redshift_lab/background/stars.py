from threading import Lock
from weakref import ReferenceType, ref

import numpy as np
from numpy.typing import NDArray

from redshift_lab.background import kernels
from redshift_lab.background.samples import Samples
from redshift_lab.imaging.image import Image
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job

type Values = NDArray[np.float64]

_VISIBLE = 20.0
_MOST = 0.5
_AT_ONCE = 64
_REACH, _REACH_SATURATED = 1.25, 2.5
_FAINTEST = 1.0
_WIDEST = 10.0
_MARGIN = 2.0

_lock = Lock()
_last: tuple[ReferenceType[Image], Values] | None = None


def stars_in(image: Image, job: Job) -> Values:
    global _last
    with _lock:
        if _last and _last[0]() is image:
            return _last[1]
        from redshift_lab.measure.psf import measure_psf

        try:
            stars = measure_psf(image, job)
        except ValueError:
            stars = []
        rows = [(s.x, s.y, s.amplitude, s.major / 2 / (2 ** (1 / s.exponent) - 1) ** 0.5, s.exponent, s.major * (_REACH_SATURATED if s.saturated else _REACH)) for s in stars]
        found = np.array(rows, np.float64).reshape(-1, 6)
        _last = ref(image), found
        return found


def covered(stars: Values, shape: tuple[int, int], deviation: float) -> NDArray[np.bool_]:
    x, y, brightness, core, exponent, drawn = stars.T
    glow = core * np.sqrt(np.maximum(np.maximum(brightness / (_FAINTEST * deviation), 1) ** (1 / exponent) - 1, 0))
    typical = float(np.median(drawn)) if len(drawn) else 0.0
    radius = np.where(drawn > _WIDEST * typical, typical, np.maximum(drawn, glow))
    circles = np.stack([x, y, radius + _MARGIN], 1)
    out = np.zeros(shape, bool)
    for_rows(shape[0], lambda y0, y1: kernels.paint(circles, out, y0, y1))
    return out


def starry(samples: Samples, stars: Values, sky: NDArray[np.bool_], deviation: float) -> tuple[NDArray[np.bool_], bool]:
    light = np.zeros(len(sky))
    chosen = np.flatnonzero(sky)
    x, y, brightness, core, exponent, _ = stars.T
    for part in np.array_split(chosen, len(chosen) // _AT_ONCE + 1):
        left, top = samples.corners[part].T[:, :, None]
        dx = np.maximum(np.maximum(left - x, x - left - samples.size), 0)
        dy = np.maximum(np.maximum(top - y, y - top - samples.size), 0)
        seen = brightness * (1 + (dx**2 + dy**2) / core**2) ** -exponent
        light[part] = seen.max(1, initial=0)
    if not len(chosen):
        return sky, True
    visible = _VISIBLE * deviation
    limit = max(visible, float(np.quantile(light[chosen], 1 - _MOST)))
    out: NDArray[np.bool_] = sky & (light > limit)
    return out, limit == visible
