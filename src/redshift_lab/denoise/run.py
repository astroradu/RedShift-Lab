from typing import NamedTuple

import numpy as np
import structlog
from numpy.typing import NDArray

from redshift_lab.combine.line import missing_in
from redshift_lab.denoise import ai, clear, groups, stars, window
from redshift_lab.denoise.noise import SIZE, Level, Missing, Spectrum, spectrum_of
from redshift_lab.denoise.pyramid import SCALES, on_scales
from redshift_lab.denoise.settings import Denoise
from redshift_lab.gpu.device import Card, find_card, forget_card
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job

log = structlog.get_logger(__name__)

_LEAST = 2 * SIZE
_FAINTEST = 1e-16
_MARGIN = 96
_BOOST = 4.0

_COLOURS = np.array([[1, 1, 1], [1, 0, -1], [1, -2, 1]]) / np.sqrt([[3], [2], [6]])


class Measured(NamedTuple):
    levels: tuple[Level, ...]
    spectra: Spectrum
    missing: Missing
    shape: stars.Shape | None
    clear: clear.Clear

    @property
    def deviation(self) -> float:
        return float((min(level.variance for level in self.levels) * self.spectra.mean((1, 2)).min()) ** 0.5)


def measure(image: Image, job: Job) -> Measured:
    pixels = image.levels[0]
    if min(pixels.shape[1:]) < _LEAST:
        raise ValueError(f"The image must be at least {_LEAST} px wide and high")
    job.log("Measuring the noise")
    missing = missing_in(list(pixels))
    planes = pixels if missing is None else np.stack([_filled(plane, missing) for plane in pixels])
    levels = tuple(Level.of(plane, missing) for plane in planes)
    job.progress(0.3)
    spectra = spectrum_of(_mixed(planes, levels), missing)
    if not spectra[0].any():
        raise ValueError("There is no noise to remove in this image")
    spectra = np.maximum(spectra, _FAINTEST)
    job.progress(0.6)
    measured = Measured(levels, spectra, missing, stars.shape_of(image), clear.Clear())
    job.log(f"Noise of the sky {measured.deviation:.3g}")
    job.progress(1)
    return measured


def removed(image: Image, measured: Measured, settings: Denoise, job: Job, area: Area | None = None) -> Pixels:
    if settings.method == "ai":
        return ai.removed(image, job, area)
    card = find_card() if settings.gpu else None
    if card and card.shares_enough:
        job.log(f"Filtering on {card.name}")
        try:
            return _removed(image, measured, settings, job, area, card)
        except Exception as err:
            job.check()
            log.warning("gpu.failed", exc_info=True)
            forget_card()
            job.log(f"The graphics card couldn't do it ({err}). Starting again on the processor")
    return _removed(image, measured, settings, job, area, None)


def _removed(
    image: Image, measured: Measured, settings: Denoise, job: Job, area: Area | None, card: Card | None
) -> Pixels:
    pixels, missing = image.levels[0], measured.missing
    _, height, width = pixels.shape
    x, y, w, h = area or (0, 0, width, height)
    left, top = max(x - _MARGIN, 0), max(y - _MARGIN, 0)
    part = np.s_[top : y + h + _MARGIN, left : x + w + _MARGIN]
    before = pixels[(slice(None), *part)]
    gone = None if missing is None else missing[part]
    if gone is not None:
        sky = np.array([level.sky for level in measured.levels], np.float32)
        before = np.where(gone, sky[:, None, None], before)
    planes = _mixed(before, measured.levels)
    clean = settings.method == "clean"
    light = np.zeros_like(planes)
    if clean:
        job.log("Measuring the clear stars")
        height_, width_ = before.shape[1:]
        found, noise = measured.clear.of(image)
        if any(found):
            light = clear.light(before, found, noise, measured.levels, Area(left, top, width_, height_))
            planes = _mixed(before, measured.levels, light)
        else:
            job.log("Too few clear stars to know their shape: none is taken out before filtering")
        job.check()
    kept, scales = np.zeros_like(planes), 0.02
    if settings.protect_stars and measured.shape is None:
        job.log("Too few clear stars to know their shape: faint ones aren't protected")
    elif settings.protect_stars and measured.shape:
        job.log("Finding faint stars")
        scales = 0.2
        with job.within(0, 0.17):
            first = groups.first_pass(planes, measured.spectra, job, card=card)
        kept, count = stars.lost(planes, first, measured.shape, measured.spectra)
        job.log(f"{count} faint stars protected")
    boost = _BOOST ** (2 * settings.detail - 1)

    def work(noisy: Pixels, spectra: Spectrum, scale: int) -> Pixels:
        job.log(f"Filtering at 1/{2**scale} of the size" if scale else "Filtering at full size")
        end = scales + (1 - scales) * 0.25**scale
        begin = scales + (1 - scales) * 0.25 ** (scale + 1) if scale < SCALES - 1 else scales
        with job.within(begin, end):
            if not clean:
                return groups.filtered(noisy, spectra, boost, job, card)
            with job.within(0, 0.5):
                draft = groups.filtered(noisy, spectra, boost, job, card)
            with job.within(0.5, 1):
                return window.smoothed(noisy, draft, spectra, boost, job, card)

    out = on_scales(planes - kept, measured.spectra, work) + kept
    if len(out) == 3:
        out = np.einsum("dc,dyx->cyx", _COLOURS.astype(np.float32), out)
    out += light
    out = before - np.stack([level.back(plane) for level, plane in zip(measured.levels, out, strict=True)])
    if gone is not None:
        out[:, gone] = 0
    result: Pixels = np.ascontiguousarray(out[:, y - top : y - top + h, x - left : x - left + w])
    return result


def _filled(plane: Pixels, missing: NDArray[np.bool_]) -> Pixels:
    out: Pixels = np.where(missing, np.float32(np.median(plane[~missing][::7])), plane)
    return out


def _mixed(planes: Pixels, levels: tuple[Level, ...], without: Pixels | None = None) -> Pixels:
    even = np.stack([level.even(plane) for level, plane in zip(levels, planes, strict=True)])
    if without is not None:
        even -= without
    if len(even) == 1:
        return even
    out: Pixels = np.einsum("dc,cyx->dyx", _COLOURS.astype(np.float32), even)
    return out
