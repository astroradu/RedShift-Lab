import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.parallel import for_rows
from redshift_lab.stacking import kernels

type Mask = NDArray[np.uint8]
type Halved = NDArray[np.int8]
type Strongest = Callable[[NDArray[np.float32], NDArray[np.int64], float], NDArray[np.uint8]]

SCALE = 25.0
CAP = 3.0
_ON = 4.5
_DIRECTIONS = 36
_HALF_LENGTH = 18
_NO_LINE = 255
_REACH = 4
_SHARED = 0.5
_LINES = np.array(
    [
        [
            (round(math.sin(a) * k), round(math.cos(a) * k))
            for k in range(-_HALF_LENGTH, _HALF_LENGTH + 1)
        ]
        for a in (math.pi * d / _DIRECTIONS for d in range(_DIRECTIONS))
    ]
)


def find_trails(left: Halved, start: float, strongest: Strongest | None = None) -> Mask | None:
    rows = left.shape[0]
    raw = left.astype(np.float32) / np.float32(SCALE)
    calm = np.empty_like(raw)
    for_rows(rows, lambda y0, y1: kernels.soften(raw, calm, y0, y1))
    deviation = 1.4826 * float(np.median(np.abs(calm[::3, ::3])))
    calm /= np.float32(max(deviation, 0.2))
    np.clip(calm, -CAP, CAP, out=calm)

    if strongest:
        which = strongest(calm, _LINES, start).astype(np.int16)
        found = which != _NO_LINE
    else:
        strength, which = _strength(calm, _LINES)
        found = strength > start
    if not found.any():
        return None
    out = np.zeros(raw.shape, np.uint8)
    starts, directions = np.argwhere(found), which[found]
    for direction in np.unique(directions).tolist():
        kernels.follow(calm, _LINES[direction], starts[directions == direction], _ON, out)
    return out


def _strength(calm: NDArray[np.float32], lines: NDArray[np.int64]) -> tuple[NDArray[np.float32], NDArray[np.int16]]:
    strength, which = np.empty_like(calm), np.empty(calm.shape, np.int16)
    for_rows(
        len(calm), lambda y0, y1: kernels.along_lines(calm, lines, strength, which, y0, y1), least=8
    )
    return strength, which


def drop_spikes(trails: dict[int, Mask], lights: int) -> None:
    if not trails:
        return
    near = {i: np.empty_like(t) for i, t in trails.items()}
    keys = list(trails)
    for_rows(
        len(keys),
        lambda a, b: [kernels.widen(trails[i], _REACH, near[i]) for i in keys[a:b]],
        least=1,
    )
    count = np.zeros(trails[keys[0]].shape, np.uint16)
    for mask in near.values():
        count += mask
    allowed = max(int(lights >= 6), int(0.03 * lights))
    for i in keys:
        kernels.drop_shared(trails[i], count - near[i] > allowed, _SHARED)
