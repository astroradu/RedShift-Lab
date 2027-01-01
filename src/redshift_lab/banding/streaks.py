from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.banding.kernels import segments
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.previews import Area

_BLOCK = 8
_LEAST = 12
_SURE = 6.0
_MOST = 6
_THICK = 3
_BESIDE = range(4, 13)
_ALONE = 4.0


class Streaks(NamedTuple):
    rows: NDArray[np.float64]
    columns: NDArray[np.float64]


def find_streaks(rest: Pixels, use: NDArray[np.bool_]) -> Streaks:
    return Streaks(_along(rest, use), _along(np.ascontiguousarray(rest.T), np.ascontiguousarray(use.T)))


def _along(rest: Pixels, use: NDArray[np.bool_]) -> NDArray[np.float64]:
    height, width = rest.shape
    wide = width // _BLOCK * _BLOCK
    if wide < 2 * _LEAST * _BLOCK:
        return np.zeros((0, 4))
    sums = np.where(use, rest, 0)[:, :wide].reshape(height, -1, _BLOCK).sum(-1)
    full = use[:, :wide].reshape(height, -1, _BLOCK).all(-1)
    if full.sum() < 100:
        return np.zeros((0, 4))
    noise = 1.4826 * float(np.median(np.abs(sums[full])))
    if not noise:
        return np.zeros((0, 4))
    out, counts = np.zeros((height, _MOST, 3)), np.zeros(height, np.int64)
    for_rows(height, lambda a, b: segments(rest, use, _BLOCK, noise, _SURE, _LEAST, out, counts, a, b), least=8)
    line, nth = np.nonzero(np.arange(_MOST) < counts[:, None])
    found = np.column_stack([line, out[line, nth]])
    found = found[[_thin(found, *streak) for streak in found]] if len(found) else found
    return found[[_alone(rest, use, *streak) for streak in found]] if len(found) else found


def _thin(found: NDArray[np.float64], line: float, start: float, end: float, level: float) -> bool:
    first, last = np.searchsorted(found[:, 0], (line - _THICK, line + _THICK + 1))
    near = found[first:last]
    same = (near[:, 1] < end) & (near[:, 2] > start) & (near[:, 3] * level > 0)
    return len(np.unique(near[same, 0])) <= _THICK


def _alone(rest: Pixels, use: NDArray[np.bool_], line: float, start: float, end: float, level: float) -> bool:
    part = slice(int(start), int(end))
    sides = 0
    for side in (-1, 1):
        rows = int(line) + side * np.array(_BESIDE)
        rows = rows[(rows >= 0) & (rows < len(rest))]
        if not len(rows):
            continue
        used = use[rows, part]
        counts = used.sum(axis=1)
        if (2 * counts < end - start).mean() > 0.25:
            return False
        levels = np.abs((rest[rows, part] * used).sum(axis=1) / np.maximum(counts, 1))
        if abs(level) < _ALONE * np.quantile(levels, 0.75):
            return False
        sides += 1
    return sides > 0


def add_streaks(out: Pixels, streaks: Streaks, direction: Literal["rows", "columns", "both"], area: Area) -> None:
    x, y, width, height = area
    if direction != "columns":
        _add(out, streaks.rows, y, x, height, width)
    if direction != "rows":
        _add(out.T, streaks.columns, x, y, width, height)


def _add(out: Pixels, streaks: NDArray[np.float64], top: int, left: int, height: int, width: int) -> None:
    for line, start, end, level in streaks:
        row = int(line) - top
        if 0 <= row < height:
            out[row, max(int(start) - left, 0) : max(min(int(end) - left, width), 0)] += np.float32(level)
