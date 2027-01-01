from typing import Any

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Image, Pixels

_RADIUS = 12
_EPS = 1e-3


def level_of(image: Image) -> int:
    return max(0, len(image.levels) - 2)


def surroundings(image: Image) -> Pixels:
    small: NDArray[Any] = np.clip(image.levels[level_of(image)], 0, 1)
    z = small.mean(axis=0, dtype=np.float64)
    mean = _box(z)
    variance = np.maximum(_box(z * z) - mean * mean, 0)
    a = variance / (variance + _EPS)
    b = mean * (1 - a)
    maps: NDArray[Any] = np.stack([_box(a), _box(b)]).astype(np.float16)
    return maps.astype(np.float32)


def rows_of(maps: Pixels, level: int, y0: int, y1: int, width: int) -> Pixels:
    top, bottom, down = _between(np.arange(y0, y1), level, maps.shape[1])
    left, right, across = _between(np.arange(width), level, maps.shape[2])
    rows: Any = maps[:, top] * (1 - down[:, None]) + maps[:, bottom] * down[:, None]
    out: Pixels = rows[..., left] * (1 - across) + rows[..., right] * across
    return out


def _between(at: NDArray[Any], level: int, size: int) -> tuple[Any, Any, Pixels]:
    place = np.clip((at + 0.5) / 2**level - 0.5, 0, size - 1)
    first = place.astype(np.intp)
    return first, np.minimum(first + 1, size - 1), (place - first).astype(np.float32)


def _box(z: NDArray[Any]) -> NDArray[Any]:
    size = 2 * _RADIUS + 1
    for _ in range(2):
        padded = np.pad(z, ((_RADIUS + 1, _RADIUS), (0, 0)), "edge")
        padded[0] = 0
        sums = np.cumsum(padded, axis=0)
        z = ((sums[size:] - sums[:-size]) / size).T
    return z
