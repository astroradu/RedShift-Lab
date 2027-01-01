from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

type Values = NDArray[np.float64]

KNOTS = 14
_OUTSIDE = 0.1
_BOWL = 1.0
_RATIOS = np.logspace(-6, 7, 131)


class Fit(NamedTuple):
    factors: Values
    freedom: float


class Spline:
    def __init__(self, width: int, height: int) -> None:
        self._longer = max(width, height)
        across, down = (max(4, round(KNOTS * side / self._longer)) for side in (width, height))
        x, y = np.meshgrid(*(np.linspace(-_OUTSIDE * side, (1 + _OUTSIDE) * side, n) for side, n in ((width, across), (height, down))))
        self._knots = self._scaled(np.stack([x.ravel(), y.ravel()], 1))
        whole = np.linalg.qr(_plane(self._knots), "complete")[0]
        free = whole[:, 3:]
        values, vectors = np.linalg.eigh(free.T @ _bend(self._knots, self._knots) @ free)
        keep = values > 1e-9 * values[-1]
        self._mix = free @ (vectors[:, keep] / np.sqrt(values[keep]))

    def _scaled(self, places: NDArray[Any]) -> Values:
        out: Values = np.asarray(places, np.float64) / self._longer
        return out

    def terms(self, places: NDArray[Any]) -> Values:
        at = self._scaled(places)
        return np.concatenate([_plane(at), _BOWL * _bowl(at), _bend(at, self._knots) @ self._mix], 1)


class Bends(NamedTuple):
    root: Values
    q: Values
    r: Values
    left: Values
    size: Values
    right: Values
    plane: Values
    total: float

    @classmethod
    def of(cls, terms: Values, weights: Values) -> Self:
        root = np.sqrt(weights)
        flat, bent = root[:, None] * terms[:, :3], root[:, None] * terms[:, 3:]
        q, r = np.linalg.qr(flat)
        plane = q.T @ bent
        rest = bent - q @ plane
        values, right = np.linalg.eigh(rest.T @ rest)
        keep = values > 1e-12 * max(values[-1], 1e-300)
        values, right = values[keep], right[:, keep]
        return cls(root, q, r, rest @ (right / np.sqrt(values)), values, right, plane, float(weights.sum()))

    def fit(self, levels: Values, most: float, looser: float = 1.0) -> Fit:
        y = self.root * levels
        along = self.q.T @ y
        rest = y - self.q @ along
        found = self.left.T @ rest
        gains = self.size[None] / _RATIOS[:, None]
        left_over = max(float(rest @ rest - found @ found), 0.0)
        errors = (found**2 / (1 + gains)).sum(1) + left_over
        freedom = 3 + (gains / (1 + gains)).sum(1)
        scores = (self.total - 3) * np.log(np.maximum(errors, 1e-300)) + np.log1p(gains).sum(1)
        ratio = _RATIOS[int(np.argmin(scores))] / looser
        ratio = max(ratio, _RATIOS[int(np.argmax(freedom <= most))])
        bent = self.right @ (np.sqrt(self.size) / (self.size + ratio) * found)
        flat = np.linalg.solve(self.r, along - self.plane @ bent)
        gain = self.size / ratio
        return Fit(np.concatenate([flat, bent]), 3 + float((gain / (1 + gain)).sum()))


def _plane(at: Values) -> Values:
    return np.concatenate([np.ones((len(at), 1)), at - 0.5], 1)


def _bowl(at: Values) -> Values:
    x, y = (2 * at - 1).T
    return np.stack([x * x, x * y, y * y], 1)


def _bend(a: Values, b: Values) -> Values:
    square = ((a[:, None] - b[None]) ** 2).sum(2)
    out: Values = 0.5 * square * np.log(np.maximum(square, 1e-30))
    return out
