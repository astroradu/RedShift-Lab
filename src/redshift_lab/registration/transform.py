import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

type Points = NDArray[np.float64]
type Weights = NDArray[np.float64]

HIGHEST = 5
_PART = 4096


class Transform(BaseModel):
    order: int
    middle: tuple[float, float]
    unit: float
    x: list[float]
    y: list[float]

    def __call__(self, points: Points) -> Points:
        factors = np.array([self.x, self.y]).T
        out: Points = np.empty((len(points), 2))
        for i in range(0, len(points), _PART):
            part = points[i : i + _PART]
            out[i : i + _PART] = _powers(part, self.order, self.middle, self.unit) @ factors
        return out


def identity(width: int, height: int) -> Transform:
    middle, unit = (width / 2, height / 2), max(width, height) / 2
    return Transform(
        order=1, middle=middle, unit=unit, x=[middle[0], 0, unit], y=[middle[1], unit, 0]
    )


def terms(order: int) -> int:
    return (order + 1) * (order + 2) // 2


def fit(
    source: Points, target: Points, weights: Weights, order: int, width: int, height: int
) -> Transform:
    middle, unit = (width / 2, height / 2), max(width, height) / 2
    if order == 0:
        u, v = ((source - middle) / unit).T
        one, none = np.ones_like(u), np.zeros_like(u)
        rows = np.concatenate([np.stack([one, none, u, -v], 1), np.stack([none, one, v, u], 1)])
        both = np.concatenate([weights, weights])
        dx, dy, c, s = np.linalg.lstsq(rows * both[:, None], target.T.ravel() * both)[0].tolist()
        return Transform(order=1, middle=middle, unit=unit, x=[dx, -s, c], y=[dy, c, s])
    powers = _powers(source, order, middle, unit)
    found = np.linalg.lstsq(powers * weights[:, None], target * weights[:, None])[0]
    return Transform(
        order=order, middle=middle, unit=unit, x=found[:, 0].tolist(), y=found[:, 1].tolist()
    )


def _powers(points: Points, order: int, middle: tuple[float, float], unit: float) -> Points:
    u, v = ((points - middle) / unit).T
    us, vs = [np.ones_like(u)], [np.ones_like(v)]
    for _ in range(order):
        us.append(us[-1] * u)
        vs.append(vs[-1] * v)
    return np.stack([us[i] * vs[j] for i in range(order + 1) for j in range(order + 1 - i)], axis=1)
