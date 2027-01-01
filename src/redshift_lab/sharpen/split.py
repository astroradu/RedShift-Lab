from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.denoise.noise import Level, grown, local_median
from redshift_lab.imaging.image import Pixels, halve
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.masking.make import blur
from redshift_lab.sharpen import kernels
from redshift_lab.sharpen.shape import Plane, painted, rings_painted

FAINTEST = 0.05
_FROM, _TO = 1.5, 6.0
_SPOT = 10.0
_STANDS_OUT = 1.0
_WHITE_FROM, _WHITE_TO = 0.7, 0.85


class Split(NamedTuple):
    sky: Pixels
    light: Pixels
    model: Pixels
    covered: Pixels


def split(
    plane: Pixels, model: Pixels | None, strength: Pixels, deviation: Pixels,
    missing: NDArray[np.bool_] | None, sky: float, white: float,
) -> Split:
    covered = smooth_step((strength - _FROM) / (_TO - _FROM))
    if model is None:
        model = np.zeros_like(plane)
    rest = plane - model
    around = local_median(rest)
    above = rest - around
    spots = (above > _SPOT * deviation) & (above > _STANDS_OUT * (around - np.float32(sky))) & (covered < 0.5)
    if missing is not None:
        spots |= missing
    covered = np.maximum(widened(covered), blur(grown(spots, 3).astype(np.float32), 0.8))
    behind = (1 - covered) * rest + covered * filled(rest, (1 - covered) ** 4)
    light = plane - behind
    clipped = smooth_step((plane / white - _WHITE_FROM) / (_WHITE_TO - _WHITE_FROM))
    light += clipped * np.maximum(model - light, 0)
    return Split(behind, light, model, covered)


def model_in(plane: Plane, area: tuple[int, int, int, int], noise: float) -> Pixels:
    x, y, width, height = area
    stars = plane.stars - np.array([x, y, 0, 0, 0, 0])
    shape = plane.shape
    core = painted(stars, shape.exponent, shape.table, FAINTEST * noise, (height, width))
    out: Pixels = np.maximum(core + rings_painted(stars, shape.halo, FAINTEST * noise, (height, width)), 0)
    return out


def deviation_of(plane: Pixels, level: Level, spread: float) -> Pixels:
    least = 0.2 * level.variance
    out: Pixels = np.sqrt(np.maximum(level.variance + level.gain * (plane - level.sky), least) * spread).astype(np.float32)
    return out


def smooth_step(t: Any) -> Pixels:
    t = np.clip(t, 0, 1).astype(np.float32)
    out: Pixels = t * t * (3 - 2 * t)
    return out


def widened(covered: Pixels) -> Pixels:
    out = covered
    for _ in range(2):
        wide = np.pad(out, 1, "edge")
        out = np.maximum.reduce([out, wide[:-2, 1:-1], wide[2:, 1:-1], wide[1:-1, :-2], wide[1:-1, 2:]])
    return np.maximum(covered, blur(out, 0.8))


def filled(plane: Pixels, weight: Pixels) -> Pixels:
    steps = [(plane * weight, weight)]
    while min(steps[-1][0].shape) > 4:
        steps.append((halve(steps[-1][0][None])[0], halve(steps[-1][1][None])[0]))
    own, known = steps.pop()
    out: Pixels = own / np.maximum(known, 1e-6)
    for own, known in reversed(steps):
        small = out
        out = np.ascontiguousarray(own).copy()
        for_rows(len(out), lambda y0, y1, small=small, out=out, known=known: kernels.grow(small, out, known, y0, y1))
    return out
