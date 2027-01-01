from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.measure import kernels
from redshift_lab.measure.scan import (
    MIN_STARS,
    Stars,
    find_peaks,
    find_stars,
    noise_of,
    off_zero,
)

_CLEAR = 40.0
_FIRST_EXPONENT = 4.0
_UPPER = 84
_LARGEST = 1.75
_LARGEST_BRIGHT = 3.5
_BRIGHT = 0.4
_LEAST_ROUND = 0.5


class Star(NamedTuple):
    x: float
    y: float
    background: float
    amplitude: float
    major: float
    minor: float
    angle: float
    exponent: float
    shared_exponent: bool
    magnitude: float
    snr: float
    residual: float
    saturated: bool


def measure_psf(image: Image, job: Job) -> list[Star]:
    grey, added = off_zero(image.grey())
    job.log("Finding the stars")
    _, detect, layers = noise_of(image, grey)
    job.progress(0.3)
    found = find_stars(grey, find_peaks(layers, detect))
    if not len(found):
        raise ValueError("No stars were found in this image.")
    job.log(f"{len(found)} stars")
    job.progress(0.5)

    fitted, exponent = fit_profiles(grey, found)
    rows = fitted[like_stars(fitted)]
    if not len(rows):
        raise ValueError("No stars were found in this image.")
    if len(rows) < len(fitted):
        job.log(f"{len(fitted) - len(rows)} left out: too large or too long for a star of this image")
    job.log(f"Typical exponent {exponent:.2f}")
    rows = rows[np.argsort(-rows[:, 8])]
    rows[:, 2] -= added
    stars = [_star(row, exponent) for row in rows.tolist()]
    job.log(f"{len(stars)} profiles, {sum(s.saturated for s in stars)} of saturated stars")
    job.progress(1)
    return stars


def like_stars(rows: NDArray[np.float64]) -> NDArray[np.bool_]:
    major, minor, saturated = rows[:, 4], rows[:, 5], rows[:, 11] > 0
    size, ratio = np.sqrt(major * minor), minor / major
    usual = ~saturated if np.count_nonzero(~saturated) >= MIN_STARS else np.ones(len(rows), bool)
    if np.count_nonzero(usual) < MIN_STARS:
        return usual
    upper = np.percentile(size[usual], _UPPER)
    bright = saturated | (rows[:, 3] > _BRIGHT * rows[usual, 3].max())
    largest = np.where(bright, _LARGEST_BRIGHT, _LARGEST) * upper
    out: NDArray[np.bool_] = (size <= largest) & (ratio >= _LEAST_ROUND * np.median(ratio[usual]))
    return out


def fit_profiles(
    grey: Pixels, stars: Stars, most: int | None = None
) -> tuple[NDArray[np.float64], float]:
    first = _fit(grey, stars, _FIRST_EXPONENT, most)
    fitted = first[:, 7][first[:, 7] > 0]
    exponent = float(np.median(fitted)) if len(fitted) >= MIN_STARS else _FIRST_EXPONENT
    rows = _fit(grey, stars, exponent, most)
    return rows[rows[:, 3] > 0], exponent


def _fit(
    grey: Pixels, stars: Stars, exponent: float, most: int | None
) -> NDArray[np.float64]:
    out = np.zeros((len(stars[:most]), kernels.PSF_FIELDS))
    white = float(grey.max())
    for_rows(
        len(out),
        lambda n0, n1: kernels.fit_psf(grey, stars, white, exponent, _CLEAR, out, n0, n1),
    )
    return out


def _star(row: list[float], typical: float) -> Star:
    x, y, background, amplitude, major, minor, angle, exponent, flux, snr, residual, saturated = row

    def short(value: float) -> float:
        return float(f"{value:.5g}")

    return Star(
        round(x, 3),
        round(y, 3),
        short(background),
        short(amplitude),
        short(major),
        short(minor),
        round(-float(np.degrees(angle)), 1) + 0.0,
        short(exponent or typical),
        not exponent,
        round(-2.5 * float(np.log10(flux)), 3),
        short(snr),
        short(residual),
        bool(saturated),
    )
