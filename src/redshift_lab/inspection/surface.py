from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

type Values = NDArray[np.float64]

_OUTLIER = 3.0
_ROUNDS = 20


class Surface(NamedTuple):
    terms: list[float]
    errors: list[float]


def terms(u: Values, v: Values, order: int) -> Values:
    return np.stack([u ** (n - k) * v**k for n in range(order + 1) for k in range(n + 1)], axis=1)


def fit(u: Values, v: Values, values: Values, order: int) -> Surface:
    a = terms(u, v, order)
    keep = np.ones(len(values), bool)
    weights = np.ones(len(values))
    for _ in range(_ROUNDS):
        found = np.linalg.lstsq(a * weights[:, None], values * weights, rcond=None)[0]
        off = np.abs(values - a @ found)
        weights = 1 / np.sqrt(np.maximum(off, 1e-3 * (np.median(off) + 1e-12)))
    for _ in range(_ROUNDS):
        off = np.abs(values - a @ found)
        now = off <= _OUTLIER * 1.4826 * np.median(off[keep]) + 1e-12
        if now.sum() <= a.shape[1] or (now == keep).all():
            break
        keep = now
        found = np.linalg.lstsq(a[keep], values[keep], rcond=None)[0]
    found = np.linalg.lstsq(a[keep], values[keep], rcond=None)[0]
    free = max(int(keep.sum()) - a.shape[1], 1)
    variance = float(np.sum((values[keep] - a[keep] @ found) ** 2)) / free
    errors = np.sqrt(np.diag(np.linalg.pinv(a[keep].T @ a[keep])) * variance)
    return Surface(found.tolist(), errors.tolist())
