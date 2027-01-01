from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.correction import kernels
from redshift_lab.correction.maps import Maps, mean_of, middles, warp
from redshift_lab.correction.sensor import Dust, find_dust
from redshift_lab.correction.shared import find_shared
from redshift_lab.correction.surface import Surface, terms
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.stacking.kernels import spread
from redshift_lab.stacking.scale import Numbers

type Map = NDArray[np.float32]

BACKGROUND = 4
ROUNDS = 5
_EDGE = 0.15
_CLIP = 3.5


class Solved(NamedTuple):
    sky: Map
    background: list[Surface]
    shared: Surface
    sensor: dict[int, Map]
    unsure: list[int]
    kept: float


def solve(
    maps: Maps, scale: Map, trusted: NDArray[np.bool_], *, shared: bool, sensor: bool, job: Job
) -> Solved:
    pixels = as_seen = maps.pixels / scale
    count = len(pixels)
    weights = 1 / maps.noise**2
    fitted = {size: _terms(size, pixels.shape[1:], BACKGROUND) for size in set(maps.sizes)}
    background = np.ones_like(pixels) * maps.level[:, None, None].astype(np.float32)
    factors = np.zeros((count, fitted[maps.sizes[0]].shape[-1]))
    factors[:, 0] = maps.level
    sky = mean_of(pixels - background, maps, weights)
    dust = Dust({}, [])
    for turn in range(ROUNDS):
        job.check()
        contrast = np.empty_like(sky)
        for_rows(len(sky), lambda a, b, s=sky, c=contrast: spread(s, 1, c, a, b))

        def one(
            a: int, b: int, pixels: Map = pixels, sky: Map = sky, contrast: Map = contrast
        ) -> None:
            for i in range(a, b):
                over = pixels[i] - warp(sky, maps.back[i])
                edges = _EDGE * warp(contrast, maps.back[i])
                sure = 1 / (np.float32(maps.noise[i] ** 2) + edges**2)
                sure = np.where(np.isfinite(over) & np.isfinite(sure), sure, 0)
                own = fitted[maps.sizes[i]]
                factors[i] = kernels.fit_surface(over, sure, own, np.zeros_like(over), _CLIP)
                background[i] = own @ factors[i]

        for_rows(count, one, least=1)
        if sensor and turn < ROUNDS - 1:
            dust = find_dust(as_seen, background, maps, weights, trusted, fitted, dust.maps)
            pixels = as_seen.copy()
            for i, night in enumerate(maps.night.tolist()):
                if night in dust.maps:
                    pixels[i] /= 1 + dust.maps[night]
        sky = mean_of(pixels - background, maps, weights)
        job.progress((turn + 1) / ROUNDS)
    surfaces = [Surface(order=BACKGROUND, factors=f.tolist()) for f in factors]
    common = _common(maps, background, weights)
    proven, kept = find_shared(maps, surfaces, common, trusted) if shared else (None, 1.0)
    moved = -np.array(common.factors)
    if proven:
        moved += _raised(proven, BACKGROUND)
    onto = Surface(order=BACKGROUND, factors=moved.tolist())
    sky = sky - onto.at(middles(*maps.size), *maps.size).astype(np.float32)
    return Solved(sky, surfaces, onto, dust.maps, dust.unsure, kept)


def _common(maps: Maps, background: Map, weights: Numbers) -> Surface:
    over = background - maps.level[:, None, None].astype(np.float32)
    over[np.isnan(maps.back[..., 0])] = np.nan
    total, seen = np.zeros(maps.to.shape[1:3]), np.zeros(maps.to.shape[1:3])
    for i in range(len(over)):
        moved = warp(over[i], maps.to[i])
        there = np.isfinite(moved)
        total[there] += weights[i] * moved[there]
        seen[there] += weights[i]
    values = (total / np.where(seen > 0, seen, 1)).astype(np.float32)
    own = terms(middles(*maps.size), BACKGROUND, *maps.size).astype(np.float32)
    sure = (seen / weights.sum()).astype(np.float32)
    factors = kernels.fit_surface(values, sure, own, np.zeros_like(values), np.inf)
    return Surface(order=BACKGROUND, factors=factors.tolist())


def _raised(surface: Surface, order: int) -> NDArray[np.float64]:
    factors, out = iter(surface.factors), []
    for i in range(order + 1):
        for j in range(order + 1 - i):
            out.append(next(factors) if i + j <= surface.order else 0.0)
    return np.array(out)


def _terms(size: tuple[int, int], shape: tuple[int, ...], order: int) -> NDArray[np.float32]:
    out = np.zeros((*shape, (order + 1) * (order + 2) // 2), np.float32)
    found = terms(middles(*size), order, *size)
    out[: found.shape[0], : found.shape[1]] = found
    return out
