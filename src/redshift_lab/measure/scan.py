from functools import cache
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.mosaic import COLOURS, spread_of
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.measure import kernels

type Stars = NDArray[np.float64]

_TOGETHER = 192
_CALM = 0.5912
_PEAK_SIGMAS = 5.0
_SMALLEST = 17
LIFT = 20.0
_NEAR_ZERO = 5.0
_GAP = 5
_EXTREMES = 1.0
_ENOUGH = 1_000_000
_BRIGHTEST = 100

_FIRST_FWHM = 3.0
_FIRST_RADIUS = 8
_SAMPLE = 400
_RADIUS = 2.3
_STAR = 10.0
CLEAR = 20.0
_NARROWEST, _WIDEST = 0.5, 2.0
_WIDEST_BRIGHT = 5.0
_BRIGHT = 0.5
_ROUNDNESS = 0.4
MIN_STARS = 5


class Measurement(NamedTuple):
    stars: int
    fwhm: float | None
    eccentricity: float | None
    snr: float
    noise: float
    star_snr: float | None


class _Layers(NamedTuple):
    fine: Pixels
    coarse: Pixels


def level_of(grey: Pixels) -> tuple[float, float]:
    sample = grey[::7, ::7]
    median = float(np.median(sample))
    return median, 1.4826 * float(np.median(np.abs(sample - median)))


def off_zero(grey: Pixels) -> tuple[Pixels, float]:
    part = grey[::7]
    seen = part[part != 0]
    if not seen.size:
        return grey, 0.0
    median, deviation = level_of(seen[None])
    if not deviation or median > _NEAR_ZERO * deviation:
        return grey, 0.0
    added = LIFT * deviation - median
    return np.where(gaps(grey == 0), np.float32(0), grey + np.float32(added)), added


def gaps(zero: NDArray[np.bool_]) -> NDArray[np.bool_]:
    out = np.zeros_like(zero)
    starts = len(zero) - _GAP + 1
    if min(zero.shape) < _GAP:
        return out
    corners = np.zeros_like(zero)
    for_rows(starts, lambda y0, y1: kernels.block_corners(zero, _GAP, corners, y0, y1))
    for_rows(len(zero), lambda y0, y1: kernels.blocks_at(corners, _GAP, out, y0, y1))
    return out


def scan(image: Image, job: Job) -> Measurement:
    grey, _ = off_zero(image.grey())
    height, width = grey.shape
    job.log(f"{width} × {height} px, {'mono' if image.shape[0] == 1 else 'colour, channels averaged'}")
    if not image.linear:
        job.log("This image looks stretched. Noise and SNR are only comparable on linear images.")
    noise, detect, layers = noise_of(image, grey)
    job.log(f"Noise {noise:.4e}")
    job.progress(0.4)
    snr = _signal_to_noise(grey, noise)
    job.log(f"SNR {snr:.4g}")
    job.progress(0.5)
    peaks = find_peaks(layers, detect)
    job.log(f"{len(peaks)} candidate stars")
    job.progress(0.6)
    stars = find_stars(grey, peaks)
    clear = stars[stars[:, 5] > CLEAR]
    job.log(f"{len(stars)} are stars, {len(clear)} of them clear enough to measure")
    job.progress(1)
    if len(clear) < MIN_STARS:
        return Measurement(len(stars), None, None, snr, noise, None)

    major, minor = clear[:, 2], clear[:, 3]
    fwhm = robust_mean(np.sqrt(major * minor))
    eccentricity = robust_mean(np.sqrt(1 - (minor / major) ** 2))
    star_snr = _star_signal_to_noise(clear, noise)
    job.log(f"FWHM {fwhm:.3f} px, eccentricity {eccentricity:.3f}, star SNR {star_snr:.4g}")
    return Measurement(len(stars), fwhm, eccentricity, snr, noise, star_snr)


@cache
def _left_to_detect() -> float:
    return _left_of(((1.0,),))


def _left_of(spread: tuple[tuple[float, ...], ...]) -> float:
    size = 129
    steps: list[Pixels] = [np.zeros((size, size), np.float32)]
    rows, columns = len(spread), len(spread[0])
    steps[0][size // 2 : size // 2 + rows, size // 2 : size // 2 + columns] = spread
    for j in range(3):
        steps.append(np.empty_like(steps[0]))
        kernels.smooth(steps[j], steps[j + 1], 1 << j, 0, size)
    return float(np.sqrt(np.sum((steps[1] - steps[3]) ** 2)))


def measure_noise(grey: Pixels) -> tuple[float, _Layers]:
    height, width = grey.shape
    if min(grey.shape) < _SMALLEST:
        raise ValueError("The image is too small to measure")
    seen = grey[::8, ::8]
    seen = seen[~(seen <= 0)]
    usual = float(np.median(seen)) if seen.size else 0.0
    fine, coarse, detail = (np.empty_like(grey) for _ in range(3))
    for_rows(
        height,
        lambda y0, y1: kernels.split_layers(grey, usual, fine, coarse, detail, y0, y1),
        least=_TOGETHER,
    )
    step = _step(grey)
    found: Pixels = np.empty((-(-height // step), -(-width // step), 2), np.float32)
    for_rows(len(found), lambda n0, n1: kernels.with_surroundings(detail, step, found, n0, n1))
    own, around = found[..., 0].ravel(), found[..., 1].ravel()
    rounding = 1e-6 * usual
    use = (own > rounding) & (around > rounding**2)
    if not use.any():
        raise ValueError("The image has no noise to measure. It may be blank or synthetic.")
    own, around = own[use], around[use]
    calm = own[around <= np.median(around)]
    return float(np.median(calm)) / _CALM, _Layers(fine, coarse)


def _step(grey: Pixels) -> int:
    return int((grey.size / _ENOUGH) ** 0.5) | 1


def noise_of(image: Image, grey: Pixels) -> tuple[float, float, _Layers]:
    noise, layers = measure_noise(grey)
    if not image.filled:
        return noise, noise, layers
    noise, _ = measure_noise(np.ascontiguousarray(grey[::3, ::3]))
    each = [spread_of(colour) for colour in range(COLOURS)]
    alone = sum(share * float(np.sum(np.square(spread))) for spread, share in each)
    together = sum(_louder(spread, share) ** 2 for spread, share in each)
    return noise, noise * float((together / alone) ** 0.5), layers


def noise_to_detect(noise: float, spread: tuple[tuple[float, ...], ...], share: float) -> float:
    return noise * _louder(spread, share)


@cache
def _louder(spread: tuple[tuple[float, ...], ...], share: float) -> float:
    return float(_left_of(spread) * share**0.5 / _left_to_detect())


def _signal_to_noise(grey: Pixels, noise: float) -> float:
    step = _step(grey)
    sample = grey[::step, ::step]
    sample = sample[sample > 0]
    if not sample.size:
        return 0.0
    low, high = np.percentile(sample, (_EXTREMES, 100 - _EXTREMES))
    power = float(np.var(np.clip(sample, low, high), dtype=np.float64))
    return max(power / noise**2 - 1, 0.0)


def _star_signal_to_noise(stars: Stars, noise: float) -> float:
    each = stars[:, 4] * np.sqrt(stars[:, 2] * stars[:, 3]) * kernels.PROFILE_NORM / noise
    return float(np.median(np.sort(each)[-_BRIGHTEST:]))


def find_peaks(layers: _Layers, noise: float) -> NDArray[np.int32]:
    limit = _PEAK_SIGMAS * noise * _left_to_detect()
    found: NDArray[np.int32] = np.concatenate(
        for_rows(
            layers.fine.shape[0], lambda y0, y1: kernels.find_peaks(*layers, limit, y0, y1)
        )
    )
    return found


def _fit(grey: Pixels, peaks: NDArray[np.int32], fwhm: float, radius: int) -> Stars:
    out: Stars = np.zeros((len(peaks), kernels.STAR_FIELDS))
    if len(peaks):
        for_rows(
            len(peaks), lambda n0, n1: kernels.fit_stars(grey, peaks, radius, fwhm, out, n0, n1)
        )
    return out


def find_stars(grey: Pixels, peaks: NDArray[np.int32]) -> Stars:
    level = grey[peaks[:, 1], peaks[:, 0]]
    white = float(grey.max())
    order = np.argsort(-np.where(level < _BRIGHT * white, level, 0))[:_SAMPLE]
    sample = _fit(grey, peaks[order], _FIRST_FWHM, _FIRST_RADIUS)
    sample = sample[sample[:, 5] > CLEAR]
    if len(sample) < MIN_STARS:
        return np.empty((0, kernels.STAR_FIELDS))
    fwhm = float(np.median(np.sqrt(sample[:, 2] * sample[:, 3])))
    round_ = float(np.median(sample[:, 3] / sample[:, 2]))

    stars = _fit(grey, peaks, fwhm, _box(fwhm))
    size = np.sqrt(stars[:, 2] * stars[:, 3])
    bright = stars[:, 7] > _BRIGHT * white
    for scale in (2.0, 4.0):
        wide = np.flatnonzero(bright & (size > 0.65 * scale * fwhm) & (size <= 1.3 * scale * fwhm))
        stars[wide] = _fit(grey, peaks[wide], scale * fwhm, _box(scale * fwhm))

    size = np.sqrt(stars[:, 2] * stars[:, 3])
    widest = np.where(bright, _WIDEST_BRIGHT, _WIDEST) * fwhm
    ratio = np.divide(stars[:, 3], stars[:, 2], out=np.zeros(len(stars)), where=stars[:, 2] > 0)
    stars = stars[
        (size > _NARROWEST * fwhm)
        & (size < widest)
        & (ratio > _ROUNDNESS * round_)
        & (stars[:, 5] > _STAR)
    ]
    return _without_repeats(stars, fwhm)


def _box(fwhm: float) -> int:
    return max(4, round(_RADIUS * fwhm))


def _without_repeats(stars: Stars, fwhm: float) -> Stars:
    stars = stars[np.argsort(-stars[:, 5])]
    keep = np.empty(len(stars), bool)
    kernels.first_of_each(stars[:, :2], 0.5 * fwhm, keep)
    kept: Stars = stars[keep]
    return kept


def robust_mean(values: NDArray[np.float64]) -> float:
    while True:
        median = np.median(values)
        limit = 3 * 1.4826 * np.median(np.abs(values - median))
        kept = values[np.abs(values - median) <= limit]
        if len(kept) == len(values):
            return float(values.mean())
        values = kept
