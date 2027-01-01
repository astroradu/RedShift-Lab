from threading import Lock

import numpy as np

from redshift_lab.denoise.noise import Level, local_median
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.previews import Area
from redshift_lab.measure.scan import MIN_STARS, noise_of, off_zero
from redshift_lab.sharpen import shape
from redshift_lab.sharpen.shape import Plane
from redshift_lab.sharpen.split import model_in


class Clear:
    def __init__(self) -> None:
        self._lock = Lock()
        self._known: tuple[list[Plane | None], float] | None = None

    def of(self, image: Image) -> tuple[list[Plane | None], float]:
        with self._lock:
            if self._known is None:
                self._known = _find(image)
            return self._known


def _find(image: Image) -> tuple[list[Plane | None], float]:
    none: list[Plane | None] = [None] * image.shape[0]
    grey, _ = off_zero(image.grey())
    try:
        noise, detect, layers = noise_of(image, grey)
    except ValueError:
        return none, 0.0
    alike, _ = shape.find(grey, layers, detect)
    if len(alike) < MIN_STARS:
        return none, noise
    return [shape.model_of(off_zero(plane)[0], alike, noise) for plane in image.levels[0]], noise


def light(planes: Pixels, stars: list[Plane | None], noise: float, levels: tuple[Level, ...], area: Area) -> Pixels:
    out = np.zeros_like(planes)
    for plane, star, level, to in zip(planes, stars, levels, out, strict=True):
        if star:
            model = model_in(star, area, noise)
            behind = local_median(plane - model)
            to[:] = level.even(behind + model) - level.even(behind)
    return out
