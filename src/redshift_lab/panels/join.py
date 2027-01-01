from itertools import combinations
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine import kernels as light
from redshift_lab.combine.fit import Numbers, growth, median_of, noise_of
from redshift_lab.combine.line import missing_in
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.panels import kernels
from redshift_lab.panels.match import (
    BLOCK,
    Blocks,
    Surface,
    Values,
    gains_of,
    ratio_of_light,
    surfaces_of,
)
from redshift_lab.panels.place import Located, Placed
from redshift_lab.registration.align import Stars
from redshift_lab.registration.pair import moved
from redshift_lab.registration.transform import Points

_POWER = 2.0
_CLEAR = 10.0
_CLIPPED = 0.7
_LEAST_STARS = 3
_STAR_ERROR = 0.007
_MOST_STARS = 1500


class Matched(NamedTuple):
    placed: Placed
    gains: list[Values]
    surfaces: list[list[Surface]]
    quality: Values
    lift: float
    trim: int
    error: float


def prepared(image: Image) -> Image:
    missing = missing_in(list(image.levels[0]))
    return image if missing is None else image.with_pixels(np.where(missing, np.float32(np.nan), image.levels[0]))


def covered(at: Located) -> NDArray[np.bool_]:
    y, x = np.mgrid[0 : at.height, 0 : at.width]
    places = at.transform(np.stack([x.ravel(), y.ravel()], 1) + 0.5)
    size = at.size
    out: NDArray[np.bool_] = ((places > 0) & (places < size)).all(1).reshape(at.height, at.width)
    return out


def match(images: list[Image], stars: list[Stars], placed: Placed, reference: int, trim: int, level: bool, job: Job) -> Matched:
    channels = images[0].shape[0]
    blocks: list[list[Blocks]] = [[] for _ in range(channels)]
    fluxes: list[Numbers] = []
    places = _shared_places(stars, placed)
    radius = max(1.5 * max(_size_moved(s, p) for s, p in zip(stars, placed.panels, strict=True)), 2.0)
    noises = np.zeros((channels, len(images)))
    for i, (image, at) in enumerate(zip(images, placed.panels, strict=True)):
        job.check()
        x0, y0 = at.x // BLOCK * BLOCK, at.y // BLOCK * BLOCK
        planes = _moved(image, at, x0, y0)
        gone = ~np.isfinite(planes).all(axis=0)
        gone |= _edges(gone) <= trim
        rows = []
        for c, plane in enumerate(planes):
            np.nan_to_num(plane, copy=False, nan=0.0)
            noises[c, i] = noise_of(plane)
            error = max(1.25 * noises[c, i] / BLOCK, 1e-9)
            blocks[c].append(Blocks(_medians(plane, gone), x0 // BLOCK, y0 // BLOCK, error))
            rows.append(_fluxes(plane, gone, places - [x0, y0], radius))
        fluxes.append(np.stack(rows))
        job.progress((i + 1) / len(images) * 0.8)
    gains: list[Values] = []
    surfaces: list[list[Surface]] = []
    worst = 0.0
    for c in range(channels):
        ratios: dict[tuple[int, int], tuple[float, float]] = {}
        for i, j in combinations(range(len(images)), 2):
            ratio, sure, _ = _ratio(fluxes[i][c], fluxes[j][c])
            if found := ratio_of_light(blocks[c][i], blocks[c][j]):
                both = sure + found[1]
                ratio, sure = ratio ** (sure / both) * found[0] ** (found[1] / both), both
            if sure:
                ratios[i, j] = ratio, sure
        gain, error = gains_of(len(images), ratios, reference)
        gains.append(gain)
        worst = max(worst, error)
        surfaces.append(surfaces_of(blocks[c], gain, reference, level))
        job.progress(0.8 + 0.2 * (c + 1) / channels)
    lift = _lift(blocks, gains, surfaces, noises)
    variance = np.mean((np.array(gains) * noises) ** 2, axis=0)
    return Matched(placed, gains, surfaces, 1 / np.maximum(variance / variance[reference], 1e-3), lift, trim, worst)


def _medians(plane: Pixels, gone: NDArray[np.bool_]) -> Values:
    out = np.empty((plane.shape[0] // BLOCK, plane.shape[1] // BLOCK), np.float32)
    for_rows(len(out), lambda a, b: light.block_medians(plane, gone, BLOCK, out, a, b), least=1)
    return out.astype(np.float64)


def _fluxes(plane: Pixels, gone: NDArray[np.bool_], places: Points, radius: float) -> Numbers:
    out: Numbers = np.empty((len(places), light.STAR))
    for_rows(len(places), lambda a, b: light.photometry(plane, gone, places, radius, out, a, b))
    out[out[:, 3] > _CLIPPED * min(float(plane.max()), 1.0)] = np.nan
    return out


def _lift(blocks: list[list[Blocks]], gains: list[Values], surfaces: list[list[Surface]], noises: Values) -> float:
    least = np.inf
    for c, panels in enumerate(blocks):
        for b, gain, surface, noise in zip(panels, gains[c], surfaces[c], noises[c], strict=True):
            rows, columns = b.levels.shape
            left = gain * b.levels - surface.at(np.arange(columns) + b.x + 0.5, np.arange(rows) + b.y + 0.5)
            if np.isfinite(left).any():
                least = min(least, float(np.nanpercentile(left, 0.5)) - 5 * gain * noise)
    return max(0.0, -least) if np.isfinite(least) else 0.0


def _ratio(one: Numbers, two: Numbers) -> tuple[float, float, int]:
    good = np.isfinite(one).all(1) & np.isfinite(two).all(1)
    flux, wide, noise, _ = np.moveaxis(np.stack([one[good], two[good]]), 2, 0)
    noise = np.maximum(noise, 1e-12)
    clear = (flux / noise > _CLEAR).all(axis=0)
    flux, wide, noise = flux[:, clear], wide[:, clear], noise[:, clear]
    if flux.shape[1] < _LEAST_STARS:
        return 1.0, 0.0, 0
    grown = growth(flux, wide, noise)
    apart = np.log(flux[0] * grown[0] / (flux[1] * grown[1]))
    sure = 1 / (_STAR_ERROR**2 + ((noise / flux) ** 2).sum(axis=0))
    middle = median_of(apart, sure)
    spread = max(1.4826 * median_of(np.abs(apart - middle) * np.sqrt(sure), sure), 1.0)
    return float(np.exp(middle)), float(sure.sum() / (1.25 * spread) ** 2), flux.shape[1]


def _shared_places(stars: list[Stars], placed: Placed) -> Points:
    out = []
    for i, (s, at) in enumerate(zip(stars, placed.panels, strict=True)):
        own = s.places[:_MOST_STARS]
        back = on_mosaic(at, own)
        on = np.zeros(len(own), int)
        for k, other in enumerate(placed.panels):
            if k < i:
                there = other.transform(back - [other.x, other.y])
                on -= 100 * ((there > 5) & (there < [stars[k].width - 5, stars[k].height - 5])).all(1)
            elif k > i:
                there = other.transform(back - [other.x, other.y])
                on += ((there > 0) & (there < [stars[k].width, stars[k].height])).all(1)
        out.append(back[on > 0])
    return np.concatenate(out)


def on_mosaic(at: Located, places: Points) -> Points:
    size = np.array([at.width, at.height], float)
    found = np.tile(size / 2, (len(places), 1))
    step = 1.0
    for _ in range(8):
        here = at.transform(found)
        dx = (at.transform(np.add(found, [step, 0])) - here) / step
        dy = (at.transform(np.add(found, [0, step])) - here) / step
        det = dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]
        off = places - here
        found = found + np.stack([(off[:, 0] * dy[:, 1] - off[:, 1] * dy[:, 0]) / det, (dx[:, 0] * off[:, 1] - dx[:, 1] * off[:, 0]) / det], 1)
    out: Points = np.add(found, [at.x, at.y])
    return out


def _size_moved(s: Stars, at: Located) -> float:
    middle = np.array([[at.width, at.height]]) / 2
    across, down = at.transform(middle + np.eye(2)) - at.transform(middle)
    return s.fwhm / float(abs(across[0] * down[1] - across[1] * down[0]) ** 0.5)


def _moved(image: Image, at: Located, x0: int, y0: int, shrink: int = 1) -> Pixels:
    width, height = (at.x - x0 + at.width) // shrink, (at.y - y0 + at.height) // shrink
    t = at.transform
    shifted = t.model_copy(update={"middle": ((t.middle[0] + at.x - x0) / shrink, (t.middle[1] + at.y - y0) / shrink), "unit": t.unit / shrink})
    return moved(image, shifted, width, height)


def _edges(gone: NDArray[np.bool_]) -> Pixels:
    out: Pixels = np.empty(gone.shape, np.float32)
    kernels.edge_distance(gone, out)
    return out


def _add(
    plane: Pixels, edge: Pixels, about: tuple[float, float, float], gain: float, surface: Pixels, step: float,
    total: Pixels, weight: Pixels, top: int, left: int,
) -> None:
    for_rows(
        len(plane),
        lambda a, b: kernels.add(plane, edge, *about, gain, surface, step, total, weight, top, left, a, b),
    )


def join(images: list[Image], m: Matched, job: Job, shrink: int = 1, power: float = _POWER) -> Pixels:
    channels = images[0].shape[0]
    width, height = m.placed.width // shrink, m.placed.height // shrink
    total: Pixels = np.zeros((channels, height, width), np.float32)
    weight: Pixels = np.zeros((height, width), np.float32)
    for i, (image, at) in enumerate(zip(images, m.placed.panels, strict=True)):
        job.check()
        x0, y0 = at.x // BLOCK * BLOCK, at.y // BLOCK * BLOCK
        planes = _moved(image, at, x0, y0, shrink)
        left, top = x0 // shrink, y0 // shrink
        planes = planes[:, : height - top, : width - left]
        edge = _edges(~np.isfinite(planes).all(axis=0))
        scale = 1000.0 / shrink
        step = BLOCK / shrink
        x, y = (np.arange(n / step + 2) + start // BLOCK for n, start in ((planes.shape[2], x0), (planes.shape[1], y0)))
        spare = np.zeros_like(weight) if channels > 1 else weight
        about = m.trim / shrink, power, float(m.quality[i]) / scale**power
        for c, plane in enumerate(planes):
            surface = m.surfaces[c][i].at(x, y).astype(np.float32) - np.float32(m.lift)
            _add(plane, edge, about, float(m.gains[c][i]), surface, step, total[c], weight if c == 0 else spare, top, left)
        job.progress((i + 1) / len(images))
    there = weight > 0

    def finish(a: int, b: int) -> None:
        part = total[:, a:b]
        np.divide(part, weight[a:b], out=part, where=there[a:b])

    for_rows(height, finish)
    return total
