from functools import cache

import numpy as np

from redshift_lab.denoise import window_kernels
from redshift_lab.denoise.noise import Spectrum
from redshift_lab.denoise.pyramid import at_frequencies
from redshift_lab.denoise.window_gpu import smooth_on
from redshift_lab.denoise.window_kernels import ACROSS, HALF, REACH
from redshift_lab.gpu.device import Card
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job

_SOFT = 5.0
_ALIKE = 8.0
_STRENGTH = 0.4
_STRIP = 8


@cache
def _tables() -> Pixels:
    turns = 2 * np.pi * np.outer(np.arange(HALF), np.arange(HALF)) / ACROSS
    return np.stack([np.cos(turns), np.sin(turns)]).astype(np.float32)


@cache
def _near() -> Pixels:
    away = np.arange(-REACH, REACH + 1) ** 2
    return np.exp(-(away[:, None] + away) / (2 * _SOFT**2)).astype(np.float32)


def smoothed(
    noisy: Pixels, draft: Pixels, spectra: Spectrum, boost: float, job: Job, card: Card | None
) -> Pixels:
    down, across = np.arange(-REACH, REACH + 1) / ACROSS, np.arange(HALF) / ACROSS
    power = np.stack([at_frequencies(spectrum, down, across) for spectrum in spectra]) * (_STRENGTH / boost)
    limit = 1 / (_ALIKE * float(spectra[0].mean()))
    wide = ((0, 0), (REACH, REACH), (REACH, REACH))
    seen, guide = (np.pad(planes, wide, mode="reflect") for planes in (noisy, draft))
    strengths = power.astype(np.float32)
    if card:
        return smooth_on(card, seen, guide, strengths, _near(), _tables(), limit, job)
    out: Pixels = np.empty(noisy.shape, np.float32)
    height = noisy.shape[1]
    done = 0

    def work(y0: int, y1: int) -> None:
        nonlocal done
        for y in range(y0, y1, _STRIP):
            job.check()
            last = min(y + _STRIP, y1)
            window_kernels.smooth(seen, guide, strengths, _near(), _tables(), limit, out, y, last)
            done += last - y
            job.progress(min(done / height, 1))

    for_rows(height, work, _STRIP)
    return out
