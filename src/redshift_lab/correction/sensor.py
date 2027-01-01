from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.correction import kernels
from redshift_lab.correction.maps import Maps, mean_of, smooth, warp
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.stacking.kernels import spread
from redshift_lab.stacking.scale import Numbers

type Map = NDArray[np.float32]

_POINTINGS = 3
_LIGHTS = 4
_CALM = 2.5
_CLIP = 3.5
_ALIKE = 0.6
_SURE = 4
_DEEPEST = 0.15
_AROUND, _FILLED = (
    7,
    0.35,
)
_MOST = 0.1


class Dust(NamedTuple):
    maps: dict[int, Map]
    unsure: list[int]


def find_dust(
    pixels: Map, background: Map, maps: Maps, weights: Numbers, trusted: NDArray[np.bool_],
    terms: dict[tuple[int, int], Map], before: dict[int, Map],
) -> Dust:
    groups = [g for g in np.unique(maps.pointing) if (maps.pointing == g).sum() >= 3]
    if len(groups) < _POINTINGS:
        return Dust({}, [])
    over = pixels - background
    for i, night in enumerate(maps.night.tolist()):
        if night in before:
            over[i] = pixels[i] / (1 + before[night]) - background[i]
    left = np.full_like(pixels, np.nan)
    found, unsure = {}, []
    for night in np.unique(maps.night).tolist():
        mine = np.flatnonzero((maps.night == night) & trusted)
        others = [g for g in groups if not (maps.pointing[maps.night == night] == g).any()]
        if len(mine) < _LIGHTS or len(others) < 2:
            continue
        skies = [
            _calm_sky(over, maps, weights, np.isin(maps.pointing, others[n::2])) for n in (0, 1)
        ]

        def one(a: int, b: int, mine: NDArray[np.int_] = mine, skies: list[Map] = skies) -> None:
            for n in range(a, b):
                i = mine[n]
                there = warp(skies[n % 2], maps.back[i])
                off = pixels[i] - background[i] - there
                sure = np.isfinite(off).astype(np.float32)
                own = terms[maps.sizes[i]]
                factors = kernels.fit_surface(off, sure, own, np.zeros_like(off), _CLIP)
                left[i] = (off - own @ factors) / (background[i] + there)

        for_rows(len(mine), one, least=1)
        patches = _patches(left[mine])
        if (patches != 0).mean() > _MOST:
            unsure.append(night)
        elif patches.any():
            found[night] = patches
    return Dust(found, unsure)


def _calm_sky(over: Map, maps: Maps, weights: Numbers, some: NDArray[np.bool_]) -> Map:
    sky = mean_of(over[some], maps._replace(to=maps.to[some]), weights[some])
    contrast = np.empty_like(sky)
    spread(sky, 1, contrast, 0, len(sky))
    sky[~(contrast < _CALM * float(np.nanmedian(contrast)))] = np.nan
    return sky


def _patches(left: Map) -> Map:
    first, second = (_half(left[n::2]) for n in (0, 1))
    seen = np.isfinite(first) & np.isfinite(second)
    first, second = np.where(seen, first, 0), np.where(seen, second, 0)
    both = (first + second) / 2
    if not seen.any():
        return np.zeros(both.shape, np.float32)
    usual = 1.4826 * float(np.median(np.abs(first - second)[seen])) / 2
    hit = (
        (first * second > 0)
        & (np.abs(first - second) < _ALIKE * np.abs(first + second))
        & (np.abs(both) > _SURE * usual)
        & (np.abs(both) < _DEEPEST)
    )
    whole = smooth(hit.astype(float), _AROUND) > _FILLED
    return np.where(whole & (np.abs(both) < _DEEPEST), both, 0).astype(np.float32)


def _half(left: Map) -> NDArray[np.float64]:
    out = np.empty(left.shape[1:], np.float32)
    even = np.ones(len(left))
    for_rows(len(out), lambda a, b: kernels.clipped_mean(left, even, out, a, b), least=8)
    count = np.isfinite(left).sum(axis=0)
    few = count < max(2, len(left) // 3)
    averaged = smooth(np.where(few, np.nan, out), 3)
    averaged[few] = np.nan
    return averaged
