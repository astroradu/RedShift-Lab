from enum import IntEnum
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.background import ai, kernels
from redshift_lab.background.samples import (
    SIZES,
    Missing,
    Samples,
    across_for,
    best_size,
    looked_at,
    sampled,
    too_near,
)
from redshift_lab.background.settings import Background
from redshift_lab.background.spline import Bends, Fit, Spline
from redshift_lab.background.starless import screened, starless
from redshift_lab.background.stars import covered, starry, stars_in
from redshift_lab.combine.line import missing_in
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job

_FREEDOM = (3, 4, 6, 9, 13, 18, 24, 32, 45, 60)
_AGAIN = 4
_ABOVE, _BELOW = 2.2, 4.0
_LEAST = 12
_STARTS = (3, 6, 10, 16, 24)
_ROUGH = 2.0
_UNSEEN = 0.2
_CUT = 5.0
_PRICE = 10.0
_PROBE = 24
_SMALLEST = 96
_DARKEST = 0.05
_MESH = 96


class Measured(NamedTuple):
    missing: Missing
    size: int
    deviation: float


class NoRoomError(ValueError):
    pass


class State(IntEnum):
    LEFT_OUT = 0
    USED = 1
    ADDED = 2
    REMOVED = 3


class Found(NamedTuple):
    samples: Samples
    states: NDArray[np.int64]
    fits: tuple[Fit, ...]
    spline: Spline


def measure(image: Image, job: Job) -> Measured:
    pixels = image.levels[0]
    if min(pixels.shape[1:]) < _SMALLEST:
        raise ValueError(f"The image must be at least {_SMALLEST} px wide and high")
    job.log("Finding out how large the samples have to be")
    missing = missing_in(list(pixels))
    spread = sampled_spread(pixels, missing)
    job.progress(0.3)
    size = best_size(pixels, missing, spread)
    job.log(f"Noise of the sky {spread:.3g}, samples of {size} px")
    job.progress(1)
    return Measured(missing, size, spread)


def sampled_spread(pixels: Pixels, missing: Missing) -> float:
    size = _PROBE
    _, height, width = pixels.shape
    x, y = (np.linspace(0, side - size, 24).astype(np.int64) for side in (width, height))
    corners = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    return min(float(np.nanquantile(looked_at(plane, missing, corners, size)[:, 1], 0.3)) for plane in pixels)


def find(image: Image, measured: Measured, settings: Background, job: Job) -> Found:
    size = min(settings.size or measured.size, *(side // 4 for side in image.shape[1:]))
    smaller = [] if settings.size else [s for s in reversed(SIZES) if s < size]
    found = None
    for each in [size, *smaller]:
        job.check()
        try:
            found, clear = _found(image, measured, settings, each, job)
        except NoRoomError:
            continue
        if clear:
            break
    if not found:
        raise NoRoomError("There is no room for enough samples between the stars. Make them smaller, or choose a milder filter.")
    return found


def _found(image: Image, measured: Measured, settings: Background, size: int, job: Job) -> tuple[Found, bool]:
    pixels = image.levels[0]
    _, height, width = pixels.shape
    across = settings.across or across_for(max(width, height), size)
    stars = covered(stars_in(image, job), (height, width), measured.deviation) if settings.filter == "aggressive" else None
    samples, roomy = sampled(pixels, measured.missing, size, across, settings.placement == "free", stars)
    samples, states = _by_hand(pixels, measured.missing, samples, settings)
    if (states != State.REMOVED).sum() < _LEAST:
        if stars is not None:
            raise NoRoomError
        raise ValueError("The image is too small, or too much of it is missing")
    spline = Spline(width, height)
    some = states != State.REMOVED
    tried = samples.only(some)
    terms, by_hand = spline.terms(tried.middles), states[some] == State.ADDED
    used, fits, calm = _settled(terms, tried, by_hand, settings, measured.deviation)
    states[some] = np.where(by_hand, State.ADDED, used)
    gone, clear = np.zeros(len(used), bool), True
    if settings.filter == "improved":
        gone, clear = starry(tried, stars_in(image, job), used & ~by_hand, measured.deviation)
    if settings.coverage < 1:
        gone |= too_near(tried, used & ~by_hand & ~gone, ~used, settings.coverage)
    used &= ~gone
    if gone.any() and used.sum() >= _LEAST:
        fits = _fitted(terms, tried.levels, calm * used, _FREEDOM[-1], settings)[0]
        kept = np.ones(len(states), bool)
        kept[np.flatnonzero(some)[gone]] = False
        samples, states = samples.only(kept), states[kept]
    return Found(samples, states, fits, spline), clear and roomy


def _by_hand(pixels: Pixels, missing: Missing, samples: Samples, settings: Background) -> tuple[Samples, NDArray[np.int64]]:
    states = np.full(len(samples.levels), State.USED, np.int64)
    if settings.removed:
        apart = np.abs(samples.middles[:, None] - np.array(settings.removed)[None]).max(2)
        states[(apart <= samples.spacing / 2).any(1)] = State.REMOVED
    if not settings.added:
        return samples, states
    size = samples.size
    ends = np.array(pixels.shape[:0:-1])
    places = np.array(settings.added)
    corners = np.clip(places[(places < ends).all(1)] - size // 2, 0, ends - size)
    levels = np.stack([looked_at(plane, missing, corners, size)[:, 0] for plane in pixels], 1)
    seen = np.isfinite(levels).all(1)
    corners, levels = corners[seen], levels[seen]
    free = (np.abs(samples.corners[:, None] - corners[None]).max(2) >= size).all(1)
    kept = samples.only(free)
    together = kept._replace(
        corners=np.concatenate([kept.corners, corners]),
        levels=np.concatenate([kept.levels, levels]),
        rough=np.concatenate([kept.rough, np.ones(len(corners))]),
    )
    return together, np.concatenate([states[free], np.full(len(corners), State.ADDED, np.int64)])


def _settled(terms: NDArray[np.float64], samples: Samples, forced: NDArray[np.bool_], settings: Background, deviation: float) -> tuple[NDArray[np.bool_], tuple[Fit, ...], NDArray[np.float64]]:
    near = np.hypot(*(samples.middles[:, None] - samples.middles[None]).transpose(2, 0, 1))
    touching = (near < 2 * samples.spacing).astype(np.float32)
    unit = np.hypot(samples.noise, _UNSEEN * deviation)
    calm = np.where(forced, 1, 1 / (1 + (samples.rough / _ROUGH) ** 4))
    tries = [_try(terms, samples, forced, settings, unit, calm, touching, first) for first in _STARTS]
    _, used, fits = min(tries, key=lambda t: t[0])
    return used, fits, calm


def _fitted(
    terms: NDArray[np.float64], levels: NDArray[np.float64], weights: NDArray[np.float64], most: float, settings: Background,
) -> tuple[tuple[Fit, ...], NDArray[np.float64]]:
    bends = Bends.of(terms, weights)
    fits = tuple(bends.fit(level, most, 10 ** (-2 * settings.smoothness)) for level in levels.T)
    return fits, np.stack([level - terms @ fit.factors for level, fit in zip(levels.T, fits, strict=True)], 1)


def _try(
    terms: NDArray[np.float64], samples: Samples, forced: NDArray[np.bool_], settings: Background, unit: NDArray[np.float64], calm: NDArray[np.float64], touching: NDArray[np.float32], first: float,
) -> tuple[float, NDArray[np.bool_], tuple[Fit, ...]]:
    levels = samples.levels
    above = _ABOVE * 2 ** (-1.5 * settings.protection)

    def fitted(weights: NDArray[np.float64], most: float) -> tuple[tuple[Fit, ...], NDArray[np.float64]]:
        return _fitted(terms, levels, weights, most, settings)

    _, rest = fitted(calm, first)
    for _ in range(8):
        fits, rest = fitted(calm * np.where((rest > 0).any(1) & ~forced, 0.05, 1), first)
    used = np.ones(len(levels), bool)
    weights = calm
    for freedom in [first, *(f for f in _FREEDOM if f > first)]:
        for _ in range(_AGAIN):
            spread = np.array([_below(r, weights) for r in rest.T])
            z = rest / np.maximum(spread, unit)
            objects = (z > above).any(1)
            edges = (touching @ objects.astype(np.float32) >= 1) & (z > above / 3).any(1)
            fresh = ~(objects | edges | (z < -_BELOW).any(1)) | forced
            if fresh.sum() < _LEAST:
                fresh = (np.argsort(np.argsort(z.max(1))) < _LEAST) | forced
            same = bool((fresh == used).all())
            used = fresh
            weights = calm * used
            fits, rest = fitted(weights, freedom)
            if same:
                break
    misfit = np.minimum((rest / unit) ** 2, _CUT**2).mean(1)
    cost = float((calm * misfit).sum() + _PRICE * np.mean([fit.freedom for fit in fits]) * np.log(len(levels)))
    return cost, used, fits


def _below(rest: NDArray[np.float64], weights: NDArray[np.float64]) -> float:
    use = (rest < 0) & (weights > 0)
    return float(np.sqrt((weights[use] * rest[use] ** 2).sum() / max(weights[use].sum(), 1e-9)))


def surface(found: Found, shape: tuple[int, int, int]) -> Pixels:
    channels, height, width = shape
    step = max(width, height) / _MESH
    x, y = (np.arange(-1, int(np.ceil(side / step)) + 3) * step for side in (width, height))
    places = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    factors = np.stack([fit.factors for fit in found.fits], 1)
    maps = (found.spline.terms(places) @ factors).T.reshape(channels, len(y), len(x))
    out: Pixels = np.empty(shape, np.float32)
    for_rows(height, lambda y0, y1: kernels.enlarge(maps, step, out, y0, y1))
    return out


def removed(image: Image, measured: Measured, settings: Background, job: Job) -> Pixels:
    out, found = extracted(image, measured, settings, job, True)
    if found:
        count = int(np.isin(found.states, (State.USED, State.ADDED)).sum())
        job.log(f"{count} of {len(found.states)} samples show the sky")
    job.progress(1)
    return out


def extracted(image: Image, measured: Measured, settings: Background, job: Job, ends: bool, back: bool = True) -> tuple[Pixels, Found | None]:
    if settings.model == "ai":
        sky = ai.surface(image.levels[0], measured.missing, settings.smoothness, job)
        job.check()
        return taken(image, measured, settings, sky), None
    base = image
    if settings.starless:
        with job.within(0, 0.9):
            base = starless(image, job, ends)
        measured = measure(base, Job())
        settings = settings.model_copy(update={"filter": "default"})
    job.check()
    job.log("Finding the sky between the objects")
    with job.within(0.9 if settings.starless else 0, 0.95):
        found = find(base, measured, settings, job if ends else Job())
    job.check()
    out = taken(base, measured, settings, surface(found, base.shape))
    if settings.starless:
        if back:
            screened(out, image, base)
        else:
            out += image.levels[0] - base.levels[0]
    return out, found


def taken(image: Image, measured: Measured, settings: Background, out: Pixels) -> Pixels:
    levels = np.median(out[:, ::16, ::16], axis=(1, 2)).astype(np.float32)
    divide = settings.method == "divide"
    if divide and levels.min() <= 0:
        raise ValueError("The sky of this image is at 0 or below, so nothing can be divided by it. Subtract instead.")
    pixels = image.levels[0]

    def work(y0: int, y1: int) -> None:
        for plane, sky, level in zip(pixels, out, levels, strict=True):
            rows = sky[y0:y1]
            if divide:
                rows[:] = plane[y0:y1] * (1 - level / np.maximum(rows, _DARKEST * level))
            else:
                rows -= level
        if measured.missing is not None:
            out[:, y0:y1][:, measured.missing[y0:y1]] = 0

    for_rows(image.shape[1], work)
    return out
