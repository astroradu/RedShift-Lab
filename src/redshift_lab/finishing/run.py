import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from redshift_lab.adjust.maths import grey_of
from redshift_lab.adjust.surroundings import rows_of
from redshift_lab.finishing.measure import (
    Measured,
    change,
    light_of,
    objects,
    under_stars,
)
from redshift_lab.finishing.settings import Compress, Dark, Glow
from redshift_lab.imaging.image import Image, Pixels, halve
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.masking.make import blur
from redshift_lab.morphology.kernels import brightest
from redshift_lab.sharpen.split import smooth_step

_GRID = 64
_SPREADS = ((0.5, 0.4), (1.0, 0.35), (2.0, 0.25))
_RADIUS = 16
_DEEPER = 2.0
_EDGE = 4e-3
_ABOVE = 0.1
_STEEP = 2.5
_RAISED = 2.0


class _Part(NamedTuple):
    rows: slice
    columns: slice
    inner: tuple[slice, slice]


def _around(image: Image, area: Area | None, margin: int) -> _Part:
    height, width = image.shape[1:]
    x, y, w, h = area or (0, 0, width, height)
    top, left = (max(at - margin, 0) // _GRID * _GRID for at in (y, x))
    bottom, right = (-(-(at + margin) // _GRID) * _GRID for at in (y + h, x + w))
    return _Part(
        slice(top, min(bottom, height)), slice(left, min(right, width)),
        (slice(y - top, y - top + h), slice(x - left, x - left + w)),
    )


def glow(image: Image, measured: Measured, s: Glow, job: Job, area: Area | None = None) -> Pixels:
    job.log(f"Glow of {s.size} px")
    part = _around(image, area, math.ceil(4 * _SPREADS[-1][0] * s.size) + _GRID)
    source, inner = _source(image, measured, s.stars, part), part.inner
    shines = objects(light_of(source), measured, s.sky)
    seen: Pixels = np.ones_like(shines)
    if measured.missing is not None:
        seen[measured.missing[part.rows, part.columns]] = 0
    sigmas = [width * s.size for width, _ in _SPREADS]
    known = [np.maximum(blur(seen, sigma)[inner], 1e-6) for sigma in sigmas]
    sky = measured.sky if len(source) == 1 else float(grey_of(np.full((1, 1), measured.sky, np.float32)).flat[0])
    out: Pixels = np.empty((len(source), *known[0].shape), np.float32)
    for c, plane in enumerate(source):
        light = np.maximum(plane - np.float32(sky), 0) / np.float32(max(1 - sky, 1e-3)) * shines * seen
        veil: Pixels = np.zeros_like(out[c])
        for sigma, around, (_, share) in zip(sigmas, known, _SPREADS, strict=True):
            job.check()
            veil += np.float32(share) * blur(light, sigma)[inner] / around
        smooth = blur(plane * seen, sigmas[0])[inner] / known[0]
        out[c] = -np.clip((1 - smooth) * np.float32(s.amount) * veil, 0, 1 - plane[inner])
        job.progress((c + 1) / len(out))
    return _finished(out, image, measured, source, part)


def _source(image: Image, measured: Measured, starless: bool, part: _Part) -> Pixels:
    at = (slice(None), part.rows, part.columns)
    return measured.starless[at] if starless else np.clip(image.levels[0][at], 0, 1)


def _finished(gone: Pixels, image: Image, measured: Measured, source: Pixels, part: _Part) -> Pixels:
    missing = None if measured.missing is None else measured.missing[part.rows, part.columns][part.inner]
    pixels = image.levels[0][:, part.rows, part.columns]
    inner = (slice(None), *part.inner)
    return under_stars(gone, pixels[inner], source[inner], missing)


def dark(image: Image, measured: Measured, s: Dark, job: Job, area: Area | None = None) -> Pixels:
    job.log(f"Looking for dark structures up to {s.size} px")
    radius = s.size / 2
    level = max(0, math.ceil(math.log2(radius / _RADIUS)))
    part = _around(image, area, math.ceil(3 * radius) + _GRID)
    source, inner = _source(image, measured, True, part), part.inner
    whole = light_of(source)
    small: Pixels = blur(whole, 1.0)
    for _ in range(level):
        small = halve(small[None])[0]
    r = radius / 2**level
    job.progress(0.1)
    closed = _spread(_spread(small, r, 1.0, job), r, -1.0, job)
    job.progress(0.8)
    depth = blur((closed - small).clip(min=0).astype(np.float32), max(r / 8, 0.7))
    maps = np.stack([depth, closed])
    full: Pixels = np.empty((2, *whole.shape), np.float32)

    def grow(a: int, b: int) -> None:
        full[:, a:b] = rows_of(maps, level, a, b, full.shape[2])

    for_rows(full.shape[1], grow)
    depth, closed = full[0][inner], full[1][inner]
    light = whole[inner]
    depth = np.float32(_DEEPER) * depth * objects(closed, measured, s.sky)
    after = light - np.float32(s.amount) * light * depth / np.maximum(light + depth, 1e-6)
    job.progress(1)
    return _finished(change(source[(slice(None), *inner)], light, after), image, measured, source, part)


def _spread(v: Pixels, radius: float, sign: float, job: Job) -> Pixels:
    job.check()
    r = int(radius)
    reaches = np.sqrt((r + 0.25) ** 2 - np.arange(-r, r + 1) ** 2).astype(np.int64)
    out: Pixels = np.empty_like(v)
    for_rows(len(v), lambda a, b: brightest(v, reaches, sign, out, a, b), least=8)
    return out


def compress(image: Image, measured: Measured, s: Compress, job: Job, area: Area | None = None) -> Pixels:
    job.log(f"Compressing what is larger than {s.size} px")
    sigma = s.size / 2
    level = max(0, math.floor(math.log2(sigma / 4)))
    part = _around(image, area, math.ceil(10 * sigma) + _GRID)
    source, inner = _source(image, measured, s.stars, part), part.inner
    guide = light_of(source)
    small = guide
    for _ in range(level):
        small = halve(small[None])[0]
    maps = _edges(small, sigma / 2**level, job.check)
    job.progress(0.6)
    surroundings: Pixels = np.empty_like(guide)

    def grow(a: int, b: int) -> None:
        slope, offset = rows_of(maps, level, a, b, guide.shape[1])
        surroundings[a:b] = slope * guide[a:b] + offset

    for_rows(len(guide), grow)
    base, light = surroundings[inner], guide[inner]
    start = measured.sky + _ABOVE
    over = np.maximum(base - np.float32(start), 0)
    lower = over - over / (1 + np.float32(_STEEP * s.compression) * over)
    raised = np.float32(_RAISED * s.detail) * smooth_step(over / 0.2)
    after = np.clip(light + raised * (light - base) - lower, 0, 1)
    job.progress(1)
    return _finished(change(source[(slice(None), *inner)], light, after), image, measured, source, part)


def _edges(v: Pixels, sigma: float, check: Callable[[], None]) -> Pixels:
    mean = blur(v, sigma)
    variance: Pixels = np.maximum(blur(v * v, sigma) - mean * mean, 0)
    check()
    a: Pixels = variance / (variance + np.float32(_EDGE))
    return np.stack([blur(a, sigma), blur(mean * (1 - a), sigma)])
