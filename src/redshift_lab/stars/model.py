from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine import fit
from redshift_lab.combine.line import missing_in
from redshift_lab.denoise.noise import grown
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.masking.stars import find
from redshift_lab.measure.scan import MIN_STARS, noise_of, off_zero
from redshift_lab.registration.match import nearest_pairs
from redshift_lab.sharpen import shape
from redshift_lab.sharpen.shape import Plane, Shape
from redshift_lab.sharpen.split import filled, smooth_step, widened
from redshift_lab.stars import kernels

type Numbers = NDArray[np.float64]

_CLIPPED = 0.6
_FIT = 1.5
_WIDEST = 100
_FLUX = 3.0
_LEFT = 1.5
_CLEAR = 30.0
_LEAST = 10
_PASSES = 3
_FROM, _TO = 1.5, 6.0


class Colours(NamedTuple):
    places: Numbers
    width: float
    fluxes: Numbers
    errors: Numbers
    clipped: NDArray[np.bool_]
    light: Pixels
    covered: Pixels
    behind: Pixels
    painted: tuple[Numbers, Numbers, Shape, Numbers]
    gains: Numbers
    missing: NDArray[np.bool_] | None
    deviation: float

    @property
    def error(self) -> Numbers:
        out: Numbers = self.errors.max(1)
        return out


def measure(image: Image, job: Job) -> Colours:
    pixels = image.levels[0]
    if len(pixels) != 3:
        raise ValueError("This needs a colour image. Combine the channels first.")
    job.log("Finding the stars")
    grey, _ = off_zero(image.grey())
    noise, detect, layers = noise_of(image, grey)
    alike, _ = shape.find(grey, layers, detect)
    found = find(image)
    if len(alike) < MIN_STARS or not len(found.stars):
        raise ValueError("There are too few clear stars in this image")
    job.progress(0.4)
    job.check()
    job.log("Measuring their shape in each channel")
    planes = [off_zero(plane)[0] for plane in pixels]
    models = []
    for plane in planes:
        model = shape.model_of(plane, alike, noise)
        if model is None:
            raise ValueError("There are too few clear stars in one of the channels")
        models.append(model)
        job.check()
    job.progress(0.7)
    places, size = found.stars[:, :2], grey.shape
    middle = size[1] / 2, size[0] / 2
    width = max(m.shape.width(*middle) for m in models)
    bright = np.zeros(size, bool)
    for plane in planes:
        bright |= plane > _CLIPPED * plane.max()
    missing = missing_in(list(pixels))
    usable = ~grown(bright, 1)
    if missing is not None:
        usable &= ~missing
    missing_ = missing if missing is not None else np.zeros(size, bool)
    clipped = _touches(bright, places)
    reach = np.where(clipped, np.maximum(found.stars[:, 2], 3 * width), _FIT * width + 1)
    reach = np.minimum(reach, _WIDEST)
    noises = np.array([fit.noise_of(plane) for plane in planes])

    job.log(f"Measuring the colour of {len(places)} stars")
    heights, errors, stars, rests = [], [], [], []
    light = np.zeros_like(pixels)
    for k, (plane, model) in enumerate(zip(planes, models, strict=True)):
        there = places + _shift(alike, model, places)
        rows = np.column_stack([there, np.zeros(len(there)), _ellipses(model.shape, there)])
        rings, exponent = _rings(model.shape), model.shape.exponent
        far = np.minimum(np.maximum(found.stars[:, 2], 3 * width) * 1.2, _WIDEST)
        out = np.zeros((len(rows), 2))
        ones = np.ones((len(rows), 1))
        for _ in range(_PASSES):
            painted = _painted(rows, far, exponent, rings, ones, size)[0]
            for_rows(
                len(rows),
                lambda a, b, p=plane, m=painted, r=rows, o=out, e=exponent, g=rings: kernels.heights(
                    p, m, usable, r, reach, e, g, o, a, b
                ),
                32,
            )
            rows[:, 2] = out[:, 0]
        light[k] = _painted(rows, far, exponent, rings, ones, size)[0]
        axes = (rows[:, 3] * rows[:, 5] - rows[:, 4] ** 2) ** -0.5
        radius = _FLUX * width
        flux, _, spread, _ = fit._photometry(plane, ~usable, there, radius).T
        sure = np.isfinite(flux) & (flux > _CLEAR * spread) & (rows[:, 2] > 0) & ~clipped
        if sure.sum() < _LEAST:
            raise ValueError("There are too few clear stars in one of the channels")
        unit = float(np.median(flux[sure] / (rows[sure, 2] * axes[sure])))
        flux = rows[:, 2] * axes * unit
        error = noises[k] * out[:, 1] * axes * unit
        left, _, spread, _ = fit._photometry(plane - light[k], missing_, there, _LEFT * width).T
        whole = np.isfinite(left) & ~clipped
        flux[whole] += left[whole]
        error[whole] = spread[whole]
        heights.append(flux)
        errors.append(error / np.maximum(flux, 1e-9))
        stars.append(rows)
        rests.append(pixels[k] - light[k])
        job.check()
        job.progress(0.7 + 0.1 * (k + 1))

    fluxes, error = np.stack(heights, 1), np.stack(errors, 1)
    known = (error < 0.05).all(1) & (fluxes > 0).all(1) & ~clipped
    if known.sum() < _LEAST:
        raise ValueError("There are too few clear stars in this image")
    gains = np.exp(np.median(np.log(fluxes[known]), axis=0))
    gains /= gains.mean()

    total: Pixels = np.mean(light / gains.astype(np.float32)[:, None, None], axis=0, dtype=np.float32)
    deviation = float((noises / gains).mean() / 3**0.5)
    covered = widened(smooth_step((total / deviation - _FROM) / (_TO - _FROM)))
    seen = (1 - covered) ** 4
    if missing is not None:
        covered[missing] = 0
        seen = np.where(missing, np.float32(0), seen)
    behind: Pixels = np.stack([(1 - covered) * rest + covered * filled(rest, seen) for rest in rests])

    widest = int(np.argmax([m.shape.width(*middle) for m in models]))
    base = stars[widest].copy()
    base[:, :2] = places
    base[:, 2] = np.mean([s[:, 2] / g for s, g in zip(stars, gains, strict=True)], axis=0)
    laid = models[widest].shape
    job.progress(1)
    return Colours(
        places, width, fluxes, error, clipped, total, covered, behind,
        (base, far, laid, _rings(laid)), gains, missing, max(float(noises.min()), 1e-6),
    )


def painted_hues(stars: Colours, hues: Numbers, weights: Numbers) -> tuple[Pixels, Pixels]:
    base, reach, laid, rings = stars.painted
    columns = np.column_stack([hues * weights[:, None], weights, np.ones(len(weights))])
    out = _painted(base, reach, laid.exponent, rings, columns, stars.light.shape)
    counted = out[3]
    hue = out[:3] / np.maximum(counted, 1e-12)
    share = counted / np.maximum(out[4], 1e-12)
    hue[:, counted <= 0] = 1
    return hue, np.minimum(share, 1)


def recoloured(pixels: Pixels, behind: Pixels, hue: Pixels, weight: Pixels, gains: Numbers) -> Pixels:
    scale = gains.astype(np.float32)[:, None, None]
    out: Pixels = np.empty_like(pixels)

    def work(y0: int, y1: int) -> None:
        rows = np.s_[:, y0:y1]
        above = (pixels[rows] - behind[rows]) / scale
        w = weight[y0:y1]
        out[rows] = behind[rows] + scale * ((1 - w) * above + w * hue[rows] * above.mean(0))

    for_rows(pixels.shape[1], work)
    return out


def _painted(
    stars: Numbers, reach: Numbers, exponent: float, rings: Numbers, weights: Numbers, size: tuple[int, ...]
) -> Pixels:
    out: Pixels = np.zeros((weights.shape[1], *size), np.float32)
    for_rows(size[0], lambda a, b: kernels.paint(out, stars, reach, exponent, rings, weights, a, b), 16)
    return out


def _touches(bright: NDArray[np.bool_], places: Numbers) -> NDArray[np.bool_]:
    wide = grown(bright, 1)
    height, width = bright.shape
    x, y = np.clip(places[:, 0].astype(int), 0, width - 1), np.clip(places[:, 1].astype(int), 0, height - 1)
    out: NDArray[np.bool_] = wide[y, x]
    return out


def _ellipses(form: Shape, places: Numbers) -> Numbers:
    return shape._inverse(form.matrices(places[:, 0], places[:, 1]))


def _rings(form: Shape) -> Numbers:
    size = len(form.table)
    away = np.hypot(*(np.mgrid[:size, :size] - size // 2)).round().astype(int).ravel()
    beside = np.bincount(away, form.table.ravel()) / np.bincount(away)
    out = np.zeros(max(len(form.halo), size // 2 + 1) + 1)
    out[: len(form.halo)] += form.halo
    out[: size // 2 + 1] += beside[: size // 2 + 1]
    return out


def _shift(alike: Numbers, model: Plane, places: Numbers) -> Numbers:
    size = model.shape.size
    a, b = nearest_pairs(alike[:, :2], model.stars[:, :2], 2.0)
    clear = np.argsort(-model.stars[b, 2])[: max(200, len(b) // 4)]
    a, b = a[clear], b[clear]
    apart = model.stars[b, :2] - alike[a, :2]
    terms = shape._terms(alike[a, 0], alike[a, 1], size)
    field = np.zeros((terms.shape[1], 2))
    field[0] = np.median(apart, axis=0)
    for _ in range(8):
        off = np.hypot(*(apart - terms @ field).T)
        typical = max(float(np.median(off)), 1e-4)
        weights = 1 / (1 + (off / (2 * typical)) ** 2)
        calm = np.diag([0.0] + [(typical / 0.5) ** 2 * len(a) / 50] * (terms.shape[1] - 1))
        heavy = terms * weights[:, None]
        field = np.linalg.solve(heavy.T @ terms + calm, heavy.T @ apart)
    return np.asarray(shape._terms(places[:, 0], places[:, 1], size) @ field)
