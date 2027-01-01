from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.previews import Area


class Cut(NamedTuple):
    rows: slice
    columns: slice
    factor: int


class Piece(NamedTuple):
    seen: NDArray[np.uint8]
    cut: Cut
    width: int
    height: int


def cut_of(area: Area | None, factor: int, shape: tuple[int, ...]) -> Cut:
    height, width = shape[-2:]
    if area is None:
        return Cut(slice(0, height), slice(0, width), factor)

    def part(start: int, length: int, end: int) -> slice:
        first = min(start // factor, end - 1)
        return slice(first, max(first + 1, min(-(-(start + length) // factor), end)))

    return Cut(part(area.y, area.height, height), part(area.x, area.width, width), factor)


def piece(seen: NDArray[np.uint8], cut: Cut, width: int, height: int) -> Piece:
    if seen.ndim == 2:
        seen = seen[..., None]
    return Piece(np.repeat(seen, 3, axis=2) if seen.shape[2] == 1 else seen, cut, width, height)


class Last[T]:
    def __init__(self) -> None:
        self._last: tuple[object, object, T] | None = None

    def get(self, plan: object, settings: object, make: Callable[[], T]) -> T:
        if self._last and self._last[0] is plan and self._last[1] == settings:
            return self._last[2]
        made = make()
        self._last = plan, settings, made
        return made

    def forget(self) -> None:
        self._last = None
