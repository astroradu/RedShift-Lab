from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel


class Surface(BaseModel):
    order: int
    factors: list[float]

    def at(self, places: NDArray[Any], width: int, height: int) -> NDArray[np.float64]:
        out: NDArray[np.float64] = terms(places, self.order, width, height) @ np.array(self.factors)
        return out


def even(value: float = 0.0) -> Surface:
    return Surface(order=0, factors=[value])


def terms(places: NDArray[Any], order: int, width: int, height: int) -> NDArray[np.float64]:
    across = _legendre(2 * places[..., 0] / width - 1, order)
    down = _legendre(2 * places[..., 1] / height - 1, order)
    return np.stack(
        [across[i] * down[j] for i in range(order + 1) for j in range(order + 1 - i)], axis=-1
    )


def _legendre(u: NDArray[Any], order: int) -> list[NDArray[np.float64]]:
    out = [np.ones_like(u, np.float64), np.asarray(u, np.float64)]
    for n in range(1, order):
        out.append(((2 * n + 1) * u * out[n] - n * out[n - 1]) / (n + 1))
    return out[: order + 1]
