from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

import numpy as np
import structlog
from numpy.typing import NDArray
from pydantic import BaseModel

from redshift_lab.gpu.device import Card, find_card, forget_card
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.registration.files import Area
from redshift_lab.registration.transform import Points, Transform
from redshift_lab.stacking import kernels
from redshift_lab.stacking.drizzle import Drizzled, Kept, Scale, drizzle
from redshift_lab.stacking.on_gpu import Stacker
from redshift_lab.stacking.scale import Light, Numbers, Weighting, weights_of
from redshift_lab.stacking.trails import CAP, SCALE, Mask, drop_spikes, find_trails

log = structlog.get_logger(__name__)

VERSION = "1.0"
STEP = 16
CLIPPED = 0.85

_BUDGET = 3 * 1024**3 // 2
_BOX = 64
_SCATTER = 1.1
_CALM = 0.3
_GROW = 1.8
_FEW = 6
_PARTS = 64


class Limits(NamedTuple):
    high: float
    low: float
    trail: float
    trail_of_few: float


STRENGTHS = {
    "weaker": Limits(4.5, 5, 15, 18),
    "normal": Limits(3.5, 4, 12, 15),
    "stronger": Limits(3, 3.5, 10, 12),
}


class Settings(BaseModel):
    weights: Weighting = "optimal"
    strength: Literal["weaker", "normal", "stronger"] = "normal"


class Combined(NamedTuple):
    pixels: Pixels
    high: NDArray[np.uint16]
    low: NDArray[np.uint16]
    covered: NDArray[np.uint16]
    sky: float
    signal: float
    noise: float
    weights: list[float]
    rejected: list[float]
    drizzled: Sequence[Drizzled] = ()
    card: str | None = None


class _Matched(NamedTuple):
    grids: list[Points]
    corrections: list[NDArray[np.float64] | None]
    signal: Numbers
    variance: Numbers
    gain: Numbers
    above: Numbers
    below: Numbers
    reach: int
    calm: float
    weights: Numbers


class _Levels(NamedTuple):
    maps: NDArray[np.float32]
    noise: NDArray[np.float32]
    y: Numbers
    x: Numbers


def grid_of(transform: Transform, area: Area) -> Points:
    corners = corners_of(area)
    return transform(corners.reshape(-1, 2)).reshape(corners.shape)


def corners_of(area: Area) -> Points:
    x = area.x + STEP * np.arange(area.width // STEP + 2.0)
    y = area.y + STEP * np.arange(area.height // STEP + 2.0)
    return np.stack(np.meshgrid(x, y), axis=-1)


def combine(
    lights: list[Light], area: Area, settings: Settings, job: Job, budget: int = _BUDGET,
    scales: Sequence[Scale] = (), gpu: bool = False,
) -> Combined:
    card = find_card() if gpu and len(lights) >= 3 else None
    if card:
        job.log(f"Stacking on {card.name}")
        try:
            return _combine(lights, area, settings, job, budget, scales, card)._replace(card=card.name)
        except Exception as err:
            job.check()
            log.warning("gpu.failed", exc_info=True)
            forget_card()
            job.log(f"The graphics card couldn't do it ({err}). Starting again on the processor")
    elif gpu and len(lights) >= 3:
        job.log("No graphics card that can be used was found. Stacking on the processor")
    return _combine(lights, area, settings, job, budget, scales, None)


def _combine(
    lights: list[Light], area: Area, settings: Settings, job: Job, budget: int,
    scales: Sequence[Scale], card: Card | None,
) -> Combined:
    count, height, width = len(lights), area.height, area.width
    limits = STRENGTHS[settings.strength]
    job.part(0, 0.1)
    with job.timed("levels"):
        matched = _match(lights, area)
        levels = _measure_levels(lights, matched, height, width, job)
    job.part(0.1, 0.55)
    rejected = np.zeros((count, height, (width + 7) // 8), np.uint8)
    left = np.zeros((count, height // 2, width // 2), np.int8)
    low = np.zeros((height, width), np.uint16)
    faintest = np.empty((height, width), np.float32)
    halo = matched.reach + 2
    rows = max(budget // (count * width * 9) - 2 * halo, 16) // 2 * 2
    on_card = Stacker(card, lights, matched, STEP) if card else None
    if on_card:
        with job.timed("reject"):
            rows = on_card.rows_at_once(width, halo)
            most = min(rows + 2 * halo, height)
            on_card.start_rejecting(levels, limits, most, width, _GROW, CLIPPED)
            for top in range(0, height, rows):
                end = min(top + rows, height)
                on_card.reject(top, end, halo, rejected, left, low, faintest, job)
                job.progress(end / height)
            on_card.stop_rejecting()
    else:
        with job.timed("reject"):
            most = min(rows + 2 * halo, height) * width * count
            space = np.empty(most, np.float32), np.empty(most, np.float32), np.empty(most, np.uint8)
            for top in range(0, height, rows):
                job.check()
                end = min(top + rows, height)
                _reject(
                    lights, matched, levels, limits, top, end, halo, space, rejected, left, low, faintest
                )
                job.progress(end / height)
            del space

    job.part(0.55, 0.8)
    trails: dict[int, Mask] = {}
    with job.timed("trails"):
        if count >= 3:
            start = limits.trail_of_few if count < _FEW else limits.trail
            trails = _trails_of(left, start, job, on_card)
            drop_spikes(trails, count)
    del left

    job.part(0.8, 0.85 if scales else 1)
    weights = weights_of(lights, settings.weights)
    with job.timed("average"):
        result, all_ = _average(lights, matched, weights, rejected, trails, low, faintest, job, on_card)
    kept = Kept(
        matched.grids, matched.corrections, STEP, CLIPPED, weights / weights.sum(), rejected, trails,
        all_, faintest, result.pixels, result.covered, result.sky, result.signal,
    )
    drizzled = []
    for n, scale in enumerate(scales):
        job.part(0.85 + 0.15 * n / len(scales), 0.85 + 0.15 * (n + 1) / len(scales))
        with job.timed("drizzle"):
            drizzled.append(drizzle(lights, kept, scale, job))
    return result._replace(drizzled=drizzled)


def _trails_of(
    left: NDArray[np.int8], start: float, job: Job, on_card: Stacker | None
) -> dict[int, Mask]:
    trails = {}
    strongest = on_card.strongest if on_card else None
    for i, found in job.each(lambda i: find_trails(left[i], start, strongest), range(len(left))):
        if found is not None:
            trails[i] = found
        job.progress((i + 1) / len(left))
    return trails


def _match(lights: list[Light], area: Area) -> _Matched:
    signal = np.array([i.signal for i in lights])
    variance = np.array([i.noise for i in lights]) ** 2 / signal**2
    fwhm = np.array([i.fwhm for i in lights])
    weights = weights_of(lights, "optimal")
    usual = float(np.median(fwhm))
    of_centre = min(float((weights * fwhm).sum() / weights.sum()), usual)
    grids, corners = [grid_of(i.transform, area) for i in lights], corners_of(area)
    return _Matched(
        grids,
        [
            i.correction and np.stack(i.correction.at(grid, corners), axis=-1)
            for i, grid in zip(lights, grids, strict=True)
        ],
        signal,
        variance,
        np.array([i.gain for i in lights]) / signal,
        _CALM + np.maximum((usual / fwhm) ** 2 - 1, 0),
        np.minimum(_CALM + np.maximum(1 - (of_centre / fwhm) ** 2, 0), 1)
        * (usual / of_centre) ** 2,
        max(1, round(0.6 * usual)),
        6 * float(np.sqrt(1.57 * (weights**2 * variance).sum())) / float(weights.sum()),
        weights,
    )


def _load(
    light: Light, matched: _Matched, i: int, top: int, apart: int, limit: float, out: Pixels,
    factor: Pixels, share: Pixels | None, y0: int, y1: int,
) -> None:
    kernels.resample(light.pixels, matched.grids[i], STEP, top, apart, limit, out, factor, y0, y1)
    grid = matched.corrections[i]
    if grid is None:
        out[y0:y1] -= np.float32(light.sky)
        out[y0:y1] /= np.float32(light.signal)
        if share is not None:
            share[y0:y1] = 1
        return
    out[y0:y1] /= np.float32(light.signal)
    if share is None:
        share = np.empty_like(out)
    kernels.correct(out, factor, share, grid, STEP, top, apart, y0, y1)


def _for_parts(count: int, rows: int, work: Callable[[int, int, int], object]) -> None:
    parts = [(i, y, min(y + _PARTS, rows)) for i in range(count) for y in range(0, rows, _PARTS)]

    def run(a: int, b: int) -> None:
        for part in parts[a:b]:
            work(*part)

    for_rows(len(parts), run, least=1)


def _measure_levels(
    lights: list[Light], matched: _Matched, height: int, width: int, job: Job
) -> _Levels:
    count = len(lights)
    edges_y, edges_x = (
        np.linspace(0, size, max(round(size / _BOX), 1) + 1).astype(int) for size in (height, width)
    )
    boxes = len(edges_y) - 1, len(edges_x) - 1
    maps, noise = np.zeros((count, *boxes), np.float32), np.zeros((count, *boxes), np.float32)

    columns = (edges_x + 1) // 2
    for j in range(boxes[0]):
        job.check()
        top = int(edges_y[j])
        rows = (int(edges_y[j + 1]) - top + 1) // 2
        thin = np.empty((count, rows, (width + 1) // 2), np.float32)

        def load(
            a: int, b: int, top: int = top, rows: int = rows, thin: NDArray[np.float32] = thin
        ) -> None:
            line, factor = np.empty((rows, width), np.float32), np.empty((rows, width), np.float32)
            for i in range(a, b):
                _load(lights[i], matched, i, top, 2, np.inf, line, factor, None, 0, rows)
                thin[i] = line[:, ::2]

        for_rows(count, load, least=1)
        centre = np.empty(thin.shape[1:], np.float32)

        def middle(
            a: int, b: int, thin: NDArray[np.float32] = thin, centre: Pixels = centre
        ) -> None:
            kernels.medians(thin, centre, a, b)

        def boxed(
            a: int, b: int, j: int = j, thin: NDArray[np.float32] = thin, centre: Pixels = centre
        ) -> None:
            for i in range(a, b):
                kernels.measure_boxes(
                    thin[i], centre, float(matched.variance[i]), float(matched.gain[i]), columns,
                    maps[i, j], noise[i, j],
                )

        for_rows(rows, middle, least=2)
        for_rows(count, boxed, least=1)
        job.progress((j + 1) / boxes[0])
    for mine in noise:
        usual = np.median(mine[mine > 0]) if mine.any() else 1
        np.maximum(mine / max(usual * _SCATTER, 1e-6), 1, out=mine)
    return _Levels(maps, noise, (edges_y[1:] + edges_y[:-1]) / 2, (edges_x[1:] + edges_x[:-1]) / 2)


def _reject(
    lights: list[Light], matched: _Matched, levels: _Levels, limits: Limits, top: int, end: int,
    halo: int, space: tuple[Pixels, Pixels, NDArray[np.uint8]], rejected: NDArray[np.uint8],
    left: NDArray[np.int8], low: NDArray[np.uint16], faintest: Pixels,
) -> None:
    height, width = faintest.shape
    count = len(lights)
    first, last = max(top - halo, 0), min(end + halo, height)
    rows, inner = last - first, np.s_[top - first : end - first]
    shape = count, rows, width
    cube, factor, mask = (a[: count * rows * width].reshape(shape) for a in space)

    def load(i: int, y0: int, y1: int) -> None:
        _load(lights[i], matched, i, first, 1, CLIPPED, cube[i], factor[i], None, y0, y1)

    _for_parts(count, rows, load)
    shortest = np.empty((rows, width), np.float32)
    for_rows(
        rows,
        lambda y0, y1: kernels.faintest_good(cube, factor, matched.signal, shortest, y0, y1),
        least=8,
    )
    faintest[top:end] = shortest[inner]

    def prepare(i: int, y0: int, y1: int) -> None:
        kernels.drop_clipped(cube[i], factor[i], float(matched.signal[i]), shortest, y0, y1)
        whole = np.empty((y1 - y0, width), np.float32)
        kernels.enlarge(levels.maps[i], levels.y, levels.x, first + y0, whole, 0, y1 - y0)
        cube[i, y0:y1] -= whole
        kernels.enlarge(levels.noise[i], levels.y, levels.x, first + y0, whole, 0, y1 - y0)
        factor[i, y0:y1] *= np.maximum(whole, 1) ** 2

    _for_parts(count, rows, prepare)
    if count < 3:
        return
    centre, contrast = np.empty((rows, width), np.float32), np.empty((rows, width), np.float32)
    for_rows(rows, lambda y0, y1: kernels.medians(cube, centre, y0, y1), least=8)
    for_rows(rows, lambda y0, y1: kernels.spread(centre, matched.reach, contrast, y0, y1), least=16)
    np.maximum(contrast - np.float32(matched.calm), 0, out=contrast)

    def clip(y0: int, y1: int) -> None:
        kernels.clip(
            cube, factor, matched.variance, matched.gain, matched.above, matched.below, contrast,
            limits.high, limits.low, matched.weights, centre, mask, y0, y1,
        )

    for_rows(rows, clip, least=8)
    enough = np.isfinite(cube).sum(axis=0, dtype=np.uint16) >= 3
    share = 1 - matched.weights / matched.weights.sum()

    def finish(i: int) -> NDArray[np.bool_]:
        off, wider, mine = np.empty_like(centre), np.empty_like(mask[i]), mask[i]
        kernels.residuals(
            cube[i], factor[i], centre, float(matched.variance[i] * share[i]),
            float(matched.gain[i] * share[i]), float(matched.above[i]), float(matched.below[i]),
            contrast, off,
        )
        off[~enough] = 0
        kernels.halve(off[inner], mine[inner], CAP, SCALE, left[i, top // 2 : end // 2])
        kernels.grow(mine, off, _GROW, wider)
        kernels.grow(wider, off, _GROW, mine)
        rejected[i, top:end] = np.packbits(mine[inner], axis=1)
        below: NDArray[np.bool_] = (mine[inner] > 0) & (cube[i][inner] < centre[inner])
        return below

    def run(a: int, b: int) -> NDArray[np.uint16]:
        total = np.zeros((end - top, width), np.uint16)
        for i in range(a, b):
            total += finish(i)
        return total

    for part in for_rows(count, run, least=1):
        low[top:end] += part


def _average(
    lights: list[Light], matched: _Matched, weights: Numbers, rejected: NDArray[np.uint8],
    trails: dict[int, Mask], low: NDArray[np.uint16], faintest: Pixels, job: Job,
    on_card: Stacker | None,
) -> tuple[Combined, NDArray[np.bool_]]:
    height, width = low.shape
    weights = weights / weights.sum()
    kept, every = np.zeros((height, width, 2)), np.zeros((height, width, 2))
    covered, dropped = np.zeros_like(low), np.zeros_like(low)
    if on_card:
        shares = on_card.average(
            weights, rejected, trails, faintest, kept, every, covered, dropped, job
        )
    else:
        shares = _add_all(
            lights, matched, weights, rejected, trails, faintest, kept, every, covered, dropped, job
        )

    all_ = (kept[..., 1] == 0) | (covered < 3)
    kept[all_] = every[all_]
    dropped[all_] = 0
    low[all_] = 0
    np.minimum(low, dropped, out=low)
    best = lights[int(np.argmax(matched.weights))]
    average = kept[..., 0] / np.where(covered, kept[..., 1], 1)
    out = np.where(covered, average * best.signal + best.sky, 0).astype(np.float32)
    noise = best.signal * float(np.sqrt((weights**2 * matched.variance).sum()))
    result = Combined(
        out, dropped - low, low, covered, best.sky, best.signal, noise, weights.tolist(), shares
    )
    return result, all_


def _add_all(
    lights: list[Light], matched: _Matched, weights: Numbers, rejected: NDArray[np.uint8],
    trails: dict[int, Mask], faintest: Pixels, kept: NDArray[np.float64],
    every: NDArray[np.float64], covered: NDArray[np.uint16], dropped: NDArray[np.uint16], job: Job,
) -> list[float]:
    height, width = covered.shape
    pixels, factor = np.empty((height, width), np.float32), np.empty((height, width), np.float32)
    share = np.empty((height, width), np.float32)
    none = np.zeros((height // 2, width // 2), np.uint8)
    shares = []
    for i, light in enumerate(lights):
        job.check()
        trail = trails.get(i, none)

        def add(
            y0: int, y1: int, i: int = i, light: Light = light, trail: Mask = trail
        ) -> tuple[int, int]:
            _load(light, matched, i, 0, 1, CLIPPED, pixels, factor, share, y0, y1)
            kernels.drop_clipped(pixels, factor, light.signal, faintest, y0, y1)
            lost = kernels.add(
                pixels, float(weights[i]), share, rejected[i], trail, kept, every, covered, dropped, y0, y1
            )
            return lost, int(np.isfinite(pixels[y0:y1]).sum())

        lost, seen = np.sum(for_rows(height, add), axis=0).tolist()
        shares.append(lost / max(seen, 1))
        job.progress((i + 1) / len(lights))
    return shares
