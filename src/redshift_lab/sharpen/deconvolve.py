from collections.abc import Callable
from typing import NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine.line import missing_in
from redshift_lab.denoise.noise import Level, Missing, Spectrum, spectrum_of
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.measure.scan import noise_of, off_zero
from redshift_lab.sharpen import gate, shape
from redshift_lab.sharpen.gate import Numbers
from redshift_lab.sharpen.settings import Deconvolve
from redshift_lab.sharpen.shape import (
    Plane,
    Shape,
    painted,
    rings_painted,
    tables_painted,
    unit,
)
from redshift_lab.sharpen.split import (
    FAINTEST,
    Split,
    deviation_of,
    model_in,
    smooth_step,
    split,
)

LEAST = 96
_FINEST = 1.7
CELL, EDGE = 320, 96
_REACH = 48
_SMALLER = 0.5
_LAYERS = 4
_CLEAR = 2.0


type Inverse = Callable[[float, float, int, Pixels, Pixels], tuple[Pixels, NDArray[np.complex64]]]


class Measured(NamedTuple):
    levels: tuple[Level, ...]
    spectra: Spectrum
    planes: tuple[Plane, ...]
    missing: Missing

    @property
    def exponent(self) -> float:
        return float(np.mean([plane.shape.exponent for plane in self.planes]))

    @property
    def deviation(self) -> float:
        return min(self.noise(c) for c in range(len(self.levels)))

    def noise(self, channel: int) -> float:
        return float((self.levels[channel].variance * self.spectra[channel].mean()) ** 0.5)


def measure(image: Image, job: Job) -> Measured:
    pixels = image.levels[0]
    if min(pixels.shape[1:]) < LEAST:
        raise ValueError(f"The image must be at least {LEAST} px wide and high")
    job.log("Measuring the noise")
    missing = missing_in(list(pixels))
    levels, spectra = noise_in(pixels, missing)
    job.progress(0.4)
    job.log("Measuring the stars")
    planes = stars_in(image, job)
    if planes is None:
        raise ValueError("There are too few clear stars to know how the image is blurred")
    middle = image.shape[2] / 2, image.shape[1] / 2
    widths = ", ".join(f"{plane.shape.width(*middle):.2f}" for plane in planes)
    job.log(f"{max(len(plane.stars) for plane in planes)} stars, {widths} px wide in the middle")
    job.progress(1)
    return Measured(levels, spectra, planes, missing)


def noise_in(pixels: Pixels, missing: Missing) -> tuple[tuple[Level, ...], Spectrum]:
    planes = [filled_in(plane, missing) for plane in pixels]
    levels = tuple(Level.of(plane, missing) for plane in planes)
    even = np.stack([level.even(plane) for level, plane in zip(levels, planes, strict=True)])
    return levels, spectrum_of(even, missing)


def filled_in(plane: Pixels, missing: Missing) -> Pixels:
    if missing is None:
        return plane
    out: Pixels = np.where(missing, np.float32(np.median(plane[~missing][::7])), plane)
    return out


def stars_in(image: Image, job: Job) -> tuple[Plane, ...] | None:
    grey, _ = off_zero(image.grey())
    noise, detect, layers = noise_of(image, grey)
    found, _ = shape.find(grey, layers, detect)
    if not len(found):
        return None
    planes = []
    for plane in image.levels[0]:
        job.check()
        model = shape.model_of(off_zero(plane)[0], found, noise)
        if model is None:
            return None
        planes.append(model)
    return tuple(planes)


def removed(image: Image, measured: Measured, settings: Deconvolve, job: Job, area: Area | None = None) -> Pixels:
    pixels = image.levels[0]
    _, height, width = pixels.shape
    x, y, w, h = area or (0, 0, width, height)
    left, top = x // CELL * CELL, y // CELL * CELL
    right, bottom = min(-(-(x + w) // CELL) * CELL, width), min(-(-(y + h) // CELL) * CELL, height)
    x0, y0 = max(left - EDGE, 0), max(top - EDGE, 0)
    x1, y1 = min(right + EDGE, width), min(bottom + EDGE, height)
    part = np.s_[y0:y1, x0:x1]
    before, missing = pixels[(slice(None), *part)], None if measured.missing is None else measured.missing[part]
    after = np.empty_like(before)
    for c, plane in enumerate(before):
        job.check()
        with job.within(c / len(before), (c + 1) / len(before)):
            after[c] = _sharpened(filled_in(plane, missing), measured, c, settings, missing, (x0, y0), job)
    out = before - below_white(before, after, float(pixels.max()))
    if missing is not None:
        out[:, missing] = 0
    result: Pixels = np.ascontiguousarray(out[:, y - y0 : y - y0 + h, x - x0 : x - x0 + w], np.float32)
    return result


def below_white(before: Pixels, after: Pixels, brightest: float) -> Pixels:
    white, top = max(1.0, brightest), after.max(0)
    if not (top > brightest).any():
        return after
    kept = after * (white / np.maximum(top, white))
    clipped = smooth_step((before.max(0) / brightest - 0.7) / 0.15)
    out: Pixels = (clipped * np.minimum(after, brightest) + (1 - clipped) * kept).astype(np.float32)
    return out


class Aim(NamedTuple):
    amount: float
    exponent: float
    finest: float = _FINEST

    @classmethod
    def at(cls, amount: float, exponent: float) -> Self:
        return cls(min(amount, 1), exponent, _FINEST / (1 + _SMALLER * max(amount - 1, 0)))


def _aim(own: Shape, x: Numbers, y: Numbers, aim: Aim) -> tuple[Numbers, float]:
    now, amount = own.matrices(x, y), aim.amount
    widest = _area(now) * (unit(own.exponent) / unit(aim.exponent)) ** 2
    finest = np.minimum((aim.finest / unit(aim.exponent)) ** 2, widest)
    round_ = np.stack([finest, 0 * finest, finest], 1)
    squares = shape._exp((1 - amount) * _log(now) + amount * _log(round_))
    return squares, (1 - amount) * own.exponent + amount * aim.exponent


def _area(matrices: Numbers) -> Numbers:
    return np.asarray((matrices[:, 0] * matrices[:, 2] - matrices[:, 1] ** 2) ** 0.5)


def _log(matrices: Numbers) -> Numbers:
    middle, half = (matrices[:, 0] + matrices[:, 2]) / 2, (matrices[:, 0] - matrices[:, 2]) / 2
    spread = np.maximum(np.hypot(half, matrices[:, 1]), 1e-12)
    high, low = np.log(middle + spread), np.log(np.maximum(middle - spread, 1e-12))
    even, odd = (high + low) / 2, (high - low) / 2 / spread
    return np.stack([even + odd * half, odd * matrices[:, 1], even - odd * half], 1)


def _sharpened(
    plane: Pixels, measured: Measured, channel: int, settings: Deconvolve,
    missing: Missing, corner: tuple[int, int], job: Job,
) -> Pixels:
    level, spectrum, stars = measured.levels[channel], measured.spectra[channel], measured.planes[channel]
    noise = measured.noise(channel)
    height, width = plane.shape
    model = model_in(stars, (*corner, width, height), noise)
    deviation = deviation_of(plane, level, float(spectrum.mean()))
    parts = split(plane, model, model / deviation, deviation, missing, level.sky, float(plane.max()))
    job.progress(0.3)
    sky = parts.sky
    if settings.nebula:
        even = level.even(sky)
        aim = Aim(min(settings.nebula, 1), measured.exponent)
        shape_ = stars.shape
        detail = detail_of(even, lambda x, y, *a: _inverse(shape_, aim, x, y, *a), spectrum, settings.caution, corner, job)
        sky = level.back(even + max(settings.nebula, 1) * detail * (1 - parts.covered))
    if not settings.stars:
        result: Pixels = plane + (sky - parts.sky)
        return result
    return _with_stars(sky, parts, stars, Aim.at(settings.stars, measured.exponent), corner, noise)


def _with_stars(
    sky: Pixels, parts: Split, stars: Plane, aim: Aim, corner: tuple[int, int], noise: float
) -> Pixels:
    rows, own = stars.stars, stars.shape
    now = own.matrices(rows[:, 0], rows[:, 1])
    then, exponent = _aim(own, rows[:, 0], rows[:, 1], aim)
    table, rings = (1 - aim.amount) * own.table, (1 - aim.amount) * own.halo + aim.amount * own.glow
    high = _heights(rows[:, 2], own, _area(now), _area(then), exponent, float(table.sum()), rings, noise)
    sharper = np.column_stack([rows[:, 0] - corner[0], rows[:, 1] - corner[1], high, shape._inverse(then)])
    goal = painted(sharper, exponent, np.zeros((3, 3)), FAINTEST * noise, sky.shape)
    beside = np.column_stack([sharper[:, :2], rows[:, 2]])
    goal += rings_painted(beside, rings, FAINTEST * noise, sky.shape)
    if aim.amount < 1:
        goal += tables_painted(beside, table, FAINTEST * noise, sky.shape)
    out: Pixels = sky + parts.light * (np.maximum(goal, 0) + np.float32(noise)) / (parts.model + np.float32(noise))
    return out


def _heights(
    before: Numbers, own: Shape, wide: Numbers, narrow: Numbers, exponent: float, table: float, rings: Numbers, noise: float
) -> Numbers:
    radii = np.arange(0.125, 100, 0.25)
    halo, kept = (np.interp(radii, np.arange(len(r)), r, right=0) for r in (own.halo, rings))
    out = np.empty(len(before))
    beside = float(own.table.sum()) - table
    for n in range(0, len(before), 2048):
        part = np.s_[n : n + 2048, None]
        old = np.maximum((1 + radii**2 / wide[part]) ** -own.exponent + halo, 0)
        new = (1 + radii**2 / narrow[part]) ** -exponent
        moved = radii * old / (old + noise / np.maximum(before[part], 1e-30))
        light = (moved * (old - kept)).sum(1) * 2 * np.pi * 0.25 + beside
        out[n : n + 2048] = np.maximum(light / ((moved * new).sum(1) * 2 * np.pi * 0.25), 0)
    return out * before


def detail_of(
    even: Pixels, inverse: Inverse, spectrum: Spectrum, caution: float,
    corner: tuple[int, int], job: Job, soft: bool = False,
) -> Pixels:
    height, width = even.shape
    wide = np.pad(even, EDGE, "symmetric")
    size = CELL + 2 * EDGE
    seen = gate.filters((size, size), _LAYERS)
    noise, structure = gate.powers((size, size), spectrum)
    structure = structure * np.float32(_CLEAR)
    floor = gate.floor_of(caution)
    edge = np.clip((np.minimum(np.arange(size), np.arange(size)[::-1]) + 0.5) / (EDGE / 2), 0, 1)
    fade = np.outer(edge, edge).astype(np.float32)
    fade = fade * fade * (3 - 2 * fade)
    out = np.zeros_like(even)
    cells = [
        (x, y)
        for y in range(-(corner[1] % CELL), height, CELL)
        for x in range(-(corner[0] % CELL), width, CELL)
    ]
    done = 0

    def work(n0: int, n1: int) -> None:
        nonlocal done
        for x, y in cells[n0:n1]:
            job.check()
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + CELL, width), min(y + CELL, height)
            middle = x + CELL / 2 + corner[0], y + CELL / 2 + corner[1]
            left, change = inverse(*middle, size, noise, structure)
            box = _box(wide, x, y, size)
            if soft:
                level = np.float32(np.median(box))
                box = (box - level) * fade
            found = np.fft.irfft2(np.fft.rfft2(box) * change, box.shape).astype(np.float32)
            power = np.abs(change) ** 2
            by_noise = gate.in_layers(noise * power, seen, size)
            by_structure = gate.in_layers(structure * left * power, seen, size)
            if not by_noise.all():
                continue
            layers, _ = gate.layers_of(found, _LAYERS)
            real = gate.evidence(layers, by_noise, by_structure)
            total = np.zeros_like(found)
            for layer, r, n in zip(layers, real, by_noise, strict=True):
                total += layer * gate.share(r, n, floor)
            out[y0:y1, x0:x1] = total[y0 - y + EDGE : y1 - y + EDGE, x0 - x + EDGE : x1 - x + EDGE]
            done += 1
            job.progress(0.3 + 0.6 * done / len(cells))

    for_rows(len(cells), work, least=1)
    return out


def _box(wide: Pixels, x: int, y: int, size: int) -> Pixels:
    ys = np.clip(np.arange(y, y + size), 0, wide.shape[0] - 1)
    xs = np.clip(np.arange(x, x + size), 0, wide.shape[1] - 1)
    if ys[-1] - ys[0] == size - 1 and xs[-1] - xs[0] == size - 1:
        return np.ascontiguousarray(wide[ys[0] : ys[0] + size, xs[0] : xs[0] + size])
    out: Pixels = wide[np.ix_(ys, xs)]
    return out


def _inverse(
    own: Shape, aim: Aim, x: float, y: float, size: int, noise: Pixels, structure: Pixels
) -> tuple[Pixels, NDArray[np.complex64]]:
    at = np.array([x]), np.array([y])
    blurred = _waves(shape._inverse(own.matrices(*at))[0], own.exponent, own.table, size)
    squares, exponent = _aim(own, *at, aim)
    goal = _waves(shape._inverse(squares)[0], exponent, (1 - aim.amount) * own.table, size)
    left = np.abs(blurred) ** 2
    change = goal * blurred.conj() * structure / (structure * left + noise) - 1
    return left.astype(np.float32), change.astype(np.complex64)


def _waves(ellipse: Numbers, exponent: float, table: Numbers, size: int) -> NDArray[np.complex128]:
    a, b, c = ellipse
    side = 2 * _REACH + 1
    upper = np.zeros((_REACH + 1, side))
    at = np.arange(side) - _REACH
    for v in (-0.375, -0.125, 0.125, 0.375):
        for u in (-0.375, -0.125, 0.125, 0.375):
            dx, dy = at + u, (at[: _REACH + 1] + v)[:, None]
            upper += (1 + a * dx * dx + 2 * b * dx * dy + c * dy * dy) ** -exponent / 16
    star = np.concatenate([upper, upper[-2::-1, ::-1]])
    reach = min(len(table) // 2, _REACH)
    middle = len(table) // 2
    star[_REACH - reach : _REACH + reach + 1, _REACH - reach : _REACH + reach + 1] += table[
        middle - reach : middle + reach + 1, middle - reach : middle + reach + 1
    ]
    square = np.zeros((size, size))
    square[:side, :side] = star / star.sum()
    return np.fft.rfft2(np.roll(square, (-_REACH, -_REACH), (0, 1)))
