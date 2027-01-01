from itertools import product
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.correction.kernels import BOX
from redshift_lab.correction.maps import Maps, middles
from redshift_lab.correction.surface import Surface, terms
from redshift_lab.stacking.scale import Numbers

ORDER = 2
_COUNT = (ORDER + 1) * (ORDER + 2) // 2 - 1
_LEAST = 3
_ENOUGH = 12
_USUAL = 0.2
_SURE = 3
_BENDS = (0.001, 0.003, 0.01, 0.03, 0.1)
_DRIFTS = (0.03, 0.1, 0.2)
_JUMPS = (0.004, 0.01, 0.03, 0.1)
_SMOOTH = 0.25
_LIKELY = 4.0


class _Night(NamedTuple):
    background: NDArray[np.float64]
    sky: NDArray[np.float64]
    dimness: Numbers


def find_shared(
    maps: Maps, surfaces: list[Surface], common: Surface, trusted: NDArray[np.bool_]
) -> tuple[Surface | None, float]:
    nights = _nights(maps, surfaces, common, trusted)
    if sum(len(night.dimness) for night in nights) < _ENOUGH:
        return None, 1.0
    found = [_fit(nights, *drift) for drift in product(_BENDS, _DRIFTS, _JUMPS)]
    best = max(likely for likely, *_ in found)
    each = [_proven(known, right) for likely, known, right in found if likely >= best - _LIKELY]
    factors, shares = (np.array(values) for values in zip(*each, strict=True))
    agreed = np.where((factors > 0).all(axis=0) | (factors < 0).all(axis=0), 1, 0)
    least = np.take_along_axis(factors, np.abs(factors).argmin(axis=0)[None], axis=0)[0] * agreed
    if not least.any():
        return None, 1.0
    share = float((shares.min(axis=0) * agreed).mean())
    return Surface(order=ORDER, factors=[0.0, *least.tolist()]), 1 - share


def _nights(
    maps: Maps, surfaces: list[Surface], common: Surface, trusted: NDArray[np.bool_]
) -> list[_Night]:
    out = []
    for night in np.unique(maps.night):
        mine = np.flatnonzero((maps.night == night) & trusted)
        if len(mine) < _LEAST:
            continue
        background, sky = [], []
        for i in mine:
            size, level = maps.sizes[i], maps.level[i]
            lines, columns = _spots(size)
            here, there = middles(*size)[lines, columns], maps.back[i][lines, columns]
            fit = np.linalg.pinv(terms(here, ORDER, *size))[1:] / level
            background.append(fit @ (surfaces[i].at(here, *size) - common.at(there, *maps.size)))
            sky.append(fit @ terms(there, ORDER, *maps.size)[:, 1:])
        dimness = maps.level[mine].mean() / maps.level[mine]
        out.append(_Night(np.array(background), np.array(sky), dimness))
    return out


def _fit(nights: list[_Night], bend: float, drift: float, jump: float) -> tuple[float, Any, Any]:
    known, right = np.zeros((_COUNT, _COUNT)), np.zeros(_COUNT)
    left = spread = 0.0
    for night in nights:
        count = len(night.dimness)
        time = np.linspace(-0.5, 0.5, count)
        apart = np.subtract.outer(time, time)
        together = (
            _USUAL**2 * (1 + np.outer(night.dimness, night.dimness))
            + bend**2 * np.exp(-(apart**2) / (2 * _SMOOTH**2))
            + drift**2 * np.outer(time, time)
            + jump**2 * np.eye(count)
        )
        root = np.linalg.cholesky(together)
        sky = np.linalg.solve(root, -night.sky.reshape(count, -1)).reshape(-1, _COUNT)
        seen = np.linalg.solve(root, night.background).ravel()
        known += sky.T @ sky
        right += sky.T @ seen
        left += float(seen @ seen)
        spread += 2 * _COUNT * float(np.log(np.diag(root)).sum())
    known += 1e-12 * np.trace(known) * np.eye(_COUNT)
    left -= float(right @ np.linalg.solve(known, right))
    return -0.5 * (left + spread + float(np.linalg.slogdet(known)[1])), known, right


def _proven(known: Any, right: Any) -> tuple[Numbers, Numbers]:
    found, error = np.linalg.solve(known, right), np.diag(np.linalg.inv(known))
    share = np.clip(1 - _SURE**2 * error / np.maximum(found**2, 1e-30), 0, 1)
    return found * share, share


def _spots(size: tuple[int, int]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    across, down = np.meshgrid(np.linspace(0.04, 0.96, 20), np.linspace(0.04, 0.96, 15))
    return (down * (size[1] // BOX)).astype(int).ravel(), (across * (size[0] // BOX)).astype(
        int
    ).ravel()
