from typing import Any

from numba import njit
from numpy.typing import NDArray

_ACROSS, _DOWN = 3242174889, 2447445414
_ONE = 1 / 2**32


@njit(nogil=True, cache=True)
def to_steps(rows: NDArray[Any], y0: int, step: float, base: NDArray[Any], out: NDArray[Any]) -> None:
    for y in range(rows.shape[0]):
        for x in range(rows.shape[1]):
            if rows[y, x] == 0:
                out[y, x] = 0
                continue
            shift = ((x * _ACROSS + (y0 + y) * _DOWN) & 0xFFFFFFFF) * _ONE
            n = round(rows[y, x] / step - shift - base[y])
            out[y, x] = (2 * n if n >= 0 else -2 * n - 1) + 1


@njit(nogil=True, cache=True)
def from_steps(values: NDArray[Any], y0: int, step: float, base: NDArray[Any], out: NDArray[Any]) -> None:
    width = out.shape[1]
    for y in range(out.shape[0]):
        for x in range(width):
            v = int(values[y * width + x])
            if v == 0:
                out[y, x] = 0
                continue
            v -= 1
            n = v >> 1 if v & 1 == 0 else -(v >> 1) - 1
            shift = ((x * _ACROSS + (y0 + y) * _DOWN) & 0xFFFFFFFF) * _ONE
            out[y, x] = (n + base[y] + shift) * step
