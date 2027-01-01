from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel

_ABOVE, _BELOW = 2.5, 4.0
_ROUNDS = 12


@kernel
def sky_levels(plane: Any, missing: Any, corners: Any, size: int, out: Any, n0: int, n1: int) -> None:
    height, width = plane.shape
    values = np.empty(size * size, np.float32)
    for n in range(n0, n1):
        x0, y0 = corners[n]
        count = 0
        for y in range(max(y0, 0), min(y0 + size, height)):
            for x in range(max(x0, 0), min(x0 + size, width)):
                if missing.size and missing[y, x]:
                    continue
                values[count] = plane[y, x]
                count += 1
        out[n] = np.nan
        if 2 * count < size * size:
            continue
        some = np.sort(values[:count])
        low, high = 0, count
        middle = spread = 0.0
        for _ in range(_ROUNDS):
            middle = some[(low + high) // 2]
            spread = max(middle - some[low + int(0.1587 * (high - low))], 1e-12)
            next_low = np.searchsorted(some, middle - _BELOW * spread)
            next_high = np.searchsorted(some, middle + _ABOVE * spread)
            if next_low == low and next_high == high:
                break
            low, high = next_low, next_high
        level = _quantile(some, low, high, 0.5)
        out[n, 0], out[n, 1] = level, max(level - _quantile(some, low, high, 0.1587), 1e-12)


@kernel
def _quantile(some: Any, low: int, high: int, share: float) -> Any:
    at = low + share * (high - low)
    value = some[min(int(at), high - 1)]
    first, last = np.searchsorted(some, value), np.searchsorted(some, value, "right")
    below = (some[first - 1] + value) / 2 if first > 0 else value
    above = (some[last] + value) / 2 if last < some.size else value
    return below + (above - below) * (at - first) / (last - first)


@kernel
def enlarge(maps: Any, step: float, out: Any, y0: int, y1: int) -> None:
    channels, _, width = out.shape
    columns = maps.shape[2]
    row = np.empty(columns)
    for y in range(y0, y1):
        at = (y + 0.5) / step + 1
        j = int(at)
        a, b, c, d = _cubic(at - j)
        for n in range(channels):
            for i in range(columns):
                row[i] = a * maps[n, j - 1, i] + b * maps[n, j, i] + c * maps[n, j + 1, i] + d * maps[n, j + 2, i]
            for x in range(width):
                along = (x + 0.5) / step + 1
                i = int(along)
                p, q, r, s = _cubic(along - i)
                out[n, y, x] = p * row[i - 1] + q * row[i] + r * row[i + 1] + s * row[i + 2]


@kernel
def _cubic(t: float) -> Any:
    return (
        ((-0.5 * t + 1) * t - 0.5) * t,
        (1.5 * t - 2.5) * t * t + 1,
        ((-1.5 * t + 2) * t + 0.5) * t,
        (0.5 * t - 0.5) * t * t,
    )


@kernel
def paint(circles: Any, out: Any, y0: int, y1: int) -> None:
    width = out.shape[1]
    for n in range(len(circles)):
        x, y, radius = circles[n]
        for row in range(max(int(np.ceil(y - radius)), y0), min(int(np.floor(y + radius)) + 1, y1)):
            half = np.sqrt(max(radius**2 - (row - y) ** 2, 0.0))
            out[row, max(int(np.ceil(x - half)), 0) : max(min(int(np.floor(x + half)) + 1, width), 0)] = True


@kernel
def touches(marked: Any, corners: Any, size: int, out: Any, n0: int, n1: int) -> None:
    for n in range(n0, n1):
        x, y = corners[n]
        out[n] = marked[y : y + size, x : x + size].any()


@kernel
def spread_out(order: Any, shape: Any, reach: float, side: int, chosen: Any, count: int) -> int:
    height, width = shape
    closed = np.zeros((height, width), np.bool_)
    for n in range(count):
        _close(closed, chosen[n, 0], chosen[n, 1], reach, side)
    for n in range(len(order)):
        y, x = order[n]
        if closed[y, x]:
            continue
        chosen[count, 0], chosen[count, 1] = y, x
        count += 1
        _close(closed, y, x, reach, side)
    return count


@kernel
def _close(closed: Any, y: int, x: int, reach: float, side: int) -> None:
    height, width = closed.shape
    far = max(int(reach), side - 1)
    for j in range(max(y - far, 0), min(y + far + 1, height)):
        for i in range(max(x - far, 0), min(x + far + 1, width)):
            if (j - y) ** 2 + (i - x) ** 2 < reach**2 or max(abs(j - y), abs(i - x)) < side:
                closed[j, i] = True
