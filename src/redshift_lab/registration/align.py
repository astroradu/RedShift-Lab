from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.registration.match import find_similarity, nearest_pairs
from redshift_lab.registration.transform import (
    HIGHEST,
    Points,
    Transform,
    Weights,
    fit,
    terms,
)

_ROUNDS = ((8.0, 1), (8.0, 2), (8.0, 3), (4.0, 3), (2.0, 4), (1.5, 5))
_BRIGHT = 1000
_FAINT_BELOW = 3.0
_REPEATS = 6
_LEAST_PAIRS = 8
_PAIRS_PER_TERM = 5
_CELLS = 8
_FOLDS = 5
_SIMPLER = 0.99
_OUTLIER = 5.0
_WORST = 0.1
_ZONES = 4
_CHECK_RADIUS = 4.0
_NORMAL_MEDIAN = 2 * np.log(2)


class Stars(NamedTuple):
    places: Points
    error: NDArray[np.float64]
    fwhm: float
    eccentricity: float
    total: int
    width: int
    height: int


class Fit(NamedTuple):
    transform: Transform
    error: float
    pairs: int


def align(reference: Stars, light: Stars) -> Fit:
    first = find_similarity(reference.places, light.places)
    if first is None:
        raise ValueError("Its stars don't match the others")
    model: Transform | None = None
    mine = theirs = np.empty(0, np.int64)
    for radius, highest in _ROUNDS:
        most = 0
        for _ in range(_REPEATS):
            stars = _BRIGHT if radius > _FAINT_BELOW else None
            moved = (model or first)(reference.places[:stars])
            mine, theirs = nearest_pairs(moved, light.places[:stars], radius)
            if len(mine) < _LEAST_PAIRS:
                raise ValueError(f"Only {len(mine)} of its stars match")
            source, target = reference.places[mine], light.places[theirs]
            weights = 1 / np.hypot(reference.error[mine], light.error[theirs])
            order = min(highest, _highest_order(reference, light, model or first, source))
            model = _robust_fit(source, target, weights, order, reference)
            if len(mine) <= most:
                break
            most = len(mine)
    assert model

    source, target = reference.places[mine], light.places[theirs]
    weights = 1 / np.hypot(reference.error[mine], light.error[theirs])
    good = _inliers(model(source) - target, weights)
    source, target, weights = source[good], target[good], weights[good]
    if len(source) < _LEAST_PAIRS:
        raise ValueError(f"Only {len(source)} of its stars match")

    chosen, misfit, away = 0, np.inf, np.empty((0, 2))
    for order in range(_highest_order(reference, light, model, source) + 1):
        left_out = _left_out(source, target, weights, order, reference)
        lengths = (left_out**2).sum(axis=1) * weights**2
        found = float(np.minimum(lengths, _OUTLIER**2).mean())
        if found < _SIMPLER * misfit:
            chosen, misfit, away = order, found, left_out
    bright = np.argsort(-weights)[: max(20, len(weights) // 4)]
    error = float(np.sqrt(np.median((away[bright] ** 2).sum(axis=1)) / _NORMAL_MEDIAN))
    model = fit(source, target, weights, chosen, reference.width, reference.height)
    worst = max(error, _worst_part(reference, light, model))
    if worst > _WORST * reference.fwhm:
        raise ValueError(f"{worst:.2f} px off after aligning")
    return Fit(model, error, len(source))


def _robust_fit(
    source: Points, target: Points, weights: Weights, order: int, size: Stars
) -> Transform:
    keep = np.ones(len(source), bool)
    model = None
    for step in (min(order, 1), order, order, order):
        if keep.sum() < max(terms(step), 3):
            break
        model = fit(source[keep], target[keep], weights[keep], step, size.width, size.height)
        keep = _inliers(model(source) - target, weights)
    return model or fit(source, target, weights, 0, size.width, size.height)


def _inliers(away: Points, weights: Weights) -> NDArray[np.bool_]:
    lengths = (away**2).sum(axis=1) * weights**2
    spread = max(float(np.median(lengths)) / _NORMAL_MEDIAN, 1.0)
    good: NDArray[np.bool_] = lengths < _OUTLIER**2 * spread
    return good


def _highest_order(reference: Stars, light: Stars, model: object, source: Points) -> int:
    assert callable(model)
    size = np.array([reference.width, reference.height])
    across = (np.arange(_CELLS) + 0.5) / _CELLS
    cells = np.stack(np.meshgrid(across, across), axis=-1).reshape(-1, 2)
    moved = model(cells * size)
    shared = ((moved > 0) & (moved < [light.width, light.height])).all(axis=1)
    if not shared.any():
        return 0
    x, y = (np.abs(across[:, None] - side) * _CELLS < 1 for side in (source / size).T)
    near = (y.astype(np.float32) @ x.T.astype(np.float32)).ravel() > 0
    covered = float(near[shared].mean())
    allowed = 1 if covered < 0.7 else 2 if covered < 0.9 else HIGHEST
    if len(source) < 2 * _LEAST_PAIRS:
        return 0
    while allowed and len(source) < _PAIRS_PER_TERM * terms(allowed):
        allowed -= 1
    return allowed


def _left_out(source: Points, target: Points, weights: Weights, order: int, size: Stars) -> Points:
    fold = np.random.default_rng(0).permutation(len(source)) % _FOLDS
    away: Points = np.empty_like(source)
    for i in range(_FOLDS):
        out = fold == i
        model = fit(source[~out], target[~out], weights[~out], order, size.width, size.height)
        away[out] = model(source[out]) - target[out]
    return away


def _worst_part(reference: Stars, light: Stars, model: Transform) -> float:
    moved = model(reference.places[:_BRIGHT])
    mine, theirs = nearest_pairs(moved, light.places[:_BRIGHT], _CHECK_RADIUS)
    away = moved[mine] - light.places[theirs]
    places = reference.places[mine] / [reference.width, reference.height]
    zone = np.clip((places * _ZONES).astype(int), 0, _ZONES - 1)
    worst = 0.0
    for x in range(_ZONES):
        for y in range(_ZONES):
            here = away[(zone == [x, y]).all(axis=1)]
            if len(here) >= 2 * _LEAST_PAIRS:
                worst = max(worst, float(np.hypot(*np.median(here, axis=0))))
    return worst
