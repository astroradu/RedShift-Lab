from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine import fit
from redshift_lab.combine.line import missing_in
from redshift_lab.denoise.settings import DENOISE
from redshift_lab.enhance.settings import Enhance
from redshift_lab.graxpert.settings import GXDENOISE
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.previews import Area
from redshift_lab.imaging.store import OpenImage, rewound, store
from redshift_lab.jobs import Job
from redshift_lab.starcolour import calibrate
from redshift_lab.starcolour.settings import STAR_COLOUR

_VISIBLE = 0.0499
_WEAKEST, _STRONGEST = 10.0, 1e5
_FLOOR = np.float32(0.06)
_CLEANERS = (DENOISE, GXDENOISE, "nxt")


class Measured:
    deviation = 1e-3

    def __init__(self, entry: OpenImage, noise: float) -> None:
        self.noise = noise
        self._id = entry.id
        self.calibrated = any(step["type"] == STAR_COLOUR for step in entry.project.instructions)
        self._stars: calibrate.Measured | None = None

    def stars(self, job: Job) -> calibrate.Measured:
        if self._stars is None:
            self._stars = calibrate.measure(store.entry(self._id), job)
        return self._stars


class Sky(NamedTuple):
    levels: NDArray[np.float32]
    noise: float


def measure(entry: OpenImage, _: Job) -> Measured:
    steps = entry.project.instructions
    first = next((i for i, step in enumerate(steps) if step["type"] in _CLEANERS), None)
    if first is None:
        return Measured(entry, 0)
    pixels = rewound(entry, first).image.levels[0]
    return Measured(entry, sky_of(pixels, missing_in(list(pixels))).noise)


def removed(image: Image, measured: Measured, settings: Enhance, job: Job, area: Area | None = None) -> Pixels:
    if not image.linear:
        raise ValueError("This image is stretched already. Use it on a linear image.")
    pixels = source = image.levels[0]
    if settings.calibrate and not measured.calibrated:
        with job.within(0, 0.6):
            stars = measured.stars(Job() if area else job)
        job.check()
        with job.within(0.6, 0.9):
            source = pixels - calibrate.removed(image, stars, settings.colours, job)
    job.check()
    missing = missing_in(list(pixels))
    sky = sky_of(source, missing)
    sky = sky._replace(noise=max(sky.noise, measured.noise))
    strength = strength_for(sky, settings.stretch)
    levels = ", ".join(f"{level:.5f}" for level in sky.levels)
    job.log(f"Sky at {levels} with a noise of {sky.noise:.2g}: stretching {strength:.0f} times")
    out = stretched(source, sky, strength)
    if missing is not None:
        out[:, missing] = 0
    gone: Pixels = pixels - out
    job.progress(1)
    x, y, w, h = area or (0, 0, *pixels.shape[:0:-1])
    return gone[:, y : y + h, x : x + w]


def sky_of(pixels: Pixels, missing: NDArray[np.bool_] | None) -> Sky:
    absent = missing if missing is not None else np.zeros(pixels.shape[1:], bool)
    seen = ~absent[::2, ::2]
    planes = pixels[:, ::2, ::2][:, seen]
    levels = np.array(fit.sky_levels(list(pixels), absent, None), np.float32)
    for k, (plane, level) in enumerate(zip(planes, levels, strict=True)):
        near = np.abs(plane - level) < 3 * _noise_below(plane, level)
        if near.any():
            levels[k] = np.median(plane[near])
    return Sky(levels, _noise_below((planes - levels[:, None]).mean(0), 0))


def _noise_below(values: Pixels, level: float) -> float:
    below = level - values[values < level]
    return 1.4826 * float(np.median(below)) if below.size else 0.0


def strength_for(sky: Sky, more: float) -> float:
    return float(np.clip(_VISIBLE / max(sky.noise, 1e-9) * 10**more, _WEAKEST, _STRONGEST))


def stretched(pixels: Pixels, sky: Sky, strength: float) -> Pixels:
    out: Pixels = np.empty_like(pixels)
    most = np.float32(np.arcsinh(strength))

    def work(y0: int, y1: int) -> None:
        above = pixels[:, y0:y1] - sky.levels[:, None, None]
        light = np.abs(above.mean(0))
        factor = np.arcsinh(light * np.float32(strength)) / most / np.maximum(light, np.float32(1e-9))
        out[:, y0:y1] = np.clip(above * factor + _FLOOR, 0, 1)

    for_rows(pixels.shape[1], work)
    return out
