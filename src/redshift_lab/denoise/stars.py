from typing import NamedTuple

import numpy as np

from redshift_lab.denoise import kernels
from redshift_lab.denoise.noise import Spectrum, grown, local_median
from redshift_lab.denoise.pyramid import at_frequencies
from redshift_lab.denoise.transforms import irfft2, rfft2
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.measure.psf import fit_profiles
from redshift_lab.measure.scan import (
    MIN_STARS,
    find_peaks,
    find_stars,
    noise_of,
    off_zero,
)

_REACH = 9
_EDGE = _REACH + 1
_CLEAR, _SAMPLE = 40.0, 400
_LEAST = 4.0
_LOST = 2.5
_BRIGHT = 15.0
_MARGIN = 5
_WIDE = 0.045
_ROUNDS = 3


class Shape(NamedTuple):
    a: float
    b: float
    angle: float
    exponent: float


def shape_of(image: Image) -> Shape | None:
    grey, _ = off_zero(image.grey())
    try:
        _, detect, layers = noise_of(image, grey)
    except ValueError:
        return None
    stars = find_stars(grey, find_peaks(layers, detect))
    stars = stars[stars[:, 5] > _CLEAR]
    stars = stars[np.argsort(stars[:, 5])][-3 * _SAMPLE :][:_SAMPLE]
    if len(stars) < MIN_STARS:
        return None
    rows, _ = fit_profiles(grey, stars)
    rows = rows[(rows[:, 7] > 0) & (rows[:, 11] == 0)]
    if len(rows) < MIN_STARS:
        return None
    major, minor, exponent = (float(np.median(rows[:, i])) for i in (4, 5, 7))
    longer = rows[:, 4] / rows[:, 5] - 1
    angle = float(np.angle(np.sum(longer * np.exp(2j * rows[:, 6]))) / 2)
    half = 2 * (2 ** (1 / exponent) - 1) ** 0.5
    return Shape(major / half, minor / half, angle, exponent)


class _Finder:
    def __init__(self, shape: Shape, power: Spectrum, size: tuple[int, int]) -> None:
        self._size = size
        one, star = np.zeros((3 * _EDGE, 3 * _EDGE), np.float32), np.zeros(size, np.float32)
        one[_EDGE, _EDGE] = 1
        kernels.add_stars(one, np.array([[_EDGE, _EDGE, 0.0, 0.0]]), np.array(shape), _REACH, star)
        star = np.roll(star, (-_EDGE, -_EDGE), (0, 1))
        waves = rfft2(star)
        fy, fx = np.fft.fftfreq(size[0]), np.fft.rfftfreq(size[1])
        twice = np.full(len(fx), 2.0)
        twice[0] = 1
        if size[1] % 2 == 0:
            twice[-1] = 1
        filter_ = np.empty_like(waves)

        def work(y0: int, y1: int) -> tuple[float, float]:
            part, noise = waves[y0:y1], at_frequencies(power, fy[y0:y1], fx)
            narrow = 1 - np.exp(-(fy[y0:y1, None] ** 2 + fx**2) / 2 / _WIDE**2)
            f = part.conj() * narrow / noise
            filter_[y0:y1] = f
            return float(((f * part).real * twice).sum()), float((np.abs(f) ** 2 * noise * twice).sum())

        signal, noise = np.sum(for_rows(size[0], work), axis=0) / star.size
        self._filter = filter_ / np.float32(signal)
        self.deviation = float(noise**0.5 / signal)

    def height(self, plane: Pixels) -> Pixels:
        waves = rfft2(plane)

        def work(y0: int, y1: int) -> None:
            waves[y0:y1] *= self._filter[y0:y1]

        for_rows(len(waves), work)
        return irfft2(waves, self._size)


def lost(planes: Pixels, first: Pixels, shape: Shape, spectra: Spectrum) -> tuple[Pixels, int]:
    _, height, width = planes.shape
    out = np.zeros_like(planes)
    finders = [_Finder(shape, power, (height, width)) for power in spectra]
    limit = finders[0].deviation
    gone = finders[0].height(planes[0] - first[0])
    above, middle = planes[0] - local_median(planes[0]), np.empty((height, width), np.float32)
    for_rows(height, lambda y0, y1: kernels.median_grid(above, 1, 1, middle, y0, y1))
    blocked = grown(middle > _BRIGHT, _MARGIN)
    total = 0
    for _ in range(_ROUNDS):
        heights = [f.height(p - o) for f, p, o in zip(finders, planes, out, strict=True)]
        found = np.concatenate(
            for_rows(
                height,
                lambda y0, y1: kernels.find_lost(
                    heights[0], gone, blocked, _LEAST * limit, _BRIGHT, _LOST * limit, _EDGE, y0, y1
                ),
            )
        )
        if not len(found):
            break
        total += len(found)
        for plane, to in zip(heights, out, strict=True):
            kernels.add_stars(plane, found, np.array(shape), _REACH, to)
    return out, total
