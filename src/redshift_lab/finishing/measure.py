from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.adjust.maths import as_light, grey_of, lightness
from redshift_lab.combine.fit import noise_of, sky_levels
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.masking import stars as star_masks
from redshift_lab.masking.settings import Stars
from redshift_lab.rcastro.run import measure as measure_noise
from redshift_lab.sharpen.split import filled, smooth_step

_STARS = Stars(sensitivity=0.5, size=1.3, softness=0.4)
_CLEAR = 3.0
_STAR = 0.2
_FULL = 0.15


class Measured(NamedTuple):
    missing: NDArray[np.bool_] | None
    deviation: float
    sky: float
    clear: float
    starless: Pixels


def measure(image: Image, job: Job, unstretched: Image | None = None) -> Measured:
    found = measure_noise(image, job)
    light = light_of(image.levels[0])
    missing = np.zeros(light.shape, bool) if found.missing is None else found.missing
    sky = sky_levels([light], missing, None)[0]
    job.check()
    job.log("Finding the stars")
    stars: Pixels = np.zeros(light.shape, np.float32)
    try:
        stars, count = star_masks.draw(star_masks.find(unstretched or image), _STARS, light.shape)
        job.log(f"{count} stars")
    except ValueError:
        job.log("No stars can be told apart")
    job.check()
    weight: Pixels = (1 - stars) ** 4
    weight[missing] = 0
    starless: Pixels = np.clip(image.levels[0], 0, 1)
    if stars.any() and weight.any():
        for plane in starless:
            job.check()
            plane[:] = (1 - stars) * plane + stars * filled(plane, weight)
    job.progress(1)
    return Measured(found.missing, found.deviation, sky, sky + _CLEAR * noise_of(light), starless)


def light_of(pixels: Pixels) -> Pixels:
    out: Pixels = np.empty(pixels.shape[1:], np.float32)

    def work(a: int, b: int) -> None:
        v = pixels[:, a:b]
        out[a:b] = np.clip(v[0], 0, 1) if len(v) == 1 else lightness(np.clip(v, 0, 1))

    for_rows(len(out), work)
    return out


def objects(light: Pixels, measured: Measured, protection: float) -> Pixels:
    out: Pixels = 1 - np.float32(protection) * (1 - smooth_step((light - measured.clear) / _FULL))
    return out


def change(pixels: Pixels, light: Pixels, after: Pixels) -> Pixels:
    out: Pixels = np.empty_like(pixels)

    def work(a: int, b: int) -> None:
        if len(pixels) == 1:
            out[:, a:b] = light[a:b] - after[a:b]
        else:
            out[:, a:b] = pixels[:, a:b] - as_light(pixels[:, a:b], grey_of(np.clip(after[a:b], 0, 1)))
            out[:, a:b][:, np.abs(light[a:b] - after[a:b]) < 1e-6] = 0

    for_rows(len(light), work)
    return out


def under_stars(gone: Pixels, pixels: Pixels, starless: Pixels, missing: Any) -> Pixels:
    def work(a: int, b: int) -> None:
        behind = starless[:, a:b]
        light = np.maximum(np.clip(pixels[:, a:b], 0, 1) - behind, 0)
        gone[:, a:b] *= 1 - smooth_step(light / _STAR) * np.minimum(light / np.maximum(1 - behind, 1e-4), 1)
        if missing is not None:
            gone[:, a:b][:, missing[a:b]] = 0

    for_rows(pixels.shape[1], work)
    return gone
