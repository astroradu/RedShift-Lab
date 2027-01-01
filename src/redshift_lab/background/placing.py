from typing import Any

import numpy as np
from numpy.typing import NDArray

from redshift_lab.background import kernels

type Mask = NDArray[np.bool_]
type Values = NDArray[np.floating[Any]]

BLOCK = 4
_BRIGHT = 3.0
_APART = 0.8
_HOLE = 1.5


def in_blocks(mask: Mask) -> Mask:
    height, width = (side // BLOCK for side in mask.shape)
    out: Mask = mask[: height * BLOCK, : width * BLOCK].reshape(height, BLOCK, width, BLOCK).any((1, 3))
    return out


def lit(grey: NDArray[np.float32], levels: Values, xs: Values, ys: Values) -> Mask:
    height, width = (side // BLOCK for side in grey.shape)
    blocks = grey[: height * BLOCK, : width * BLOCK].reshape(height, BLOCK, width, BLOCK).mean((1, 3), dtype=np.float32)
    known = np.where(np.isfinite(levels), levels, np.nanmedian(levels))
    x, y = ((np.arange(n) + 0.5) * BLOCK for n in (width, height))
    rows = np.stack([np.interp(x, xs, row) for row in known])
    at = np.clip(np.searchsorted(ys, y) - 1, 0, max(len(ys) - 2, 0))
    after = np.minimum(at + 1, len(ys) - 1)
    share = np.clip((y - ys[at]) / np.maximum(ys[after] - ys[at], 1e-9), 0, 1)[:, None]
    rest = blocks - (rows[at] * (1 - share) + rows[after] * share)
    some = rest[::3, ::3]
    bright = rest > _BRIGHT * float(np.median(-some[some < 0])) / 0.674 if (some < 0).any() else rest > 0
    wide = np.pad(bright, 1)
    out: Mask = np.logical_or.reduce([wide[1 + j : 1 + j + height, 1 + i : 1 + i + width] for j in (-1, 0, 1) for i in (-1, 0, 1)])
    return out


def _within(mask: Mask, side: int, margin: int = 0) -> NDArray[np.int32]:
    table = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), np.int32)
    np.cumsum(np.cumsum(mask, 0, np.int32), 1, out=table[1:, 1:])
    y0, x0 = (np.maximum(np.arange(n - side + 1) - margin, 0) for n in mask.shape)
    y1, x1 = (np.minimum(np.arange(n - side + 1) + side + margin, n) for n in mask.shape)
    top, bottom = table[y0], table[y1]
    out: NDArray[np.int32] = bottom[:, x1] - bottom[:, x0] - top[:, x1] + top[:, x0]
    return out


def placed(stars: Mask, closed: Mask | None, size: int, spacing: float) -> tuple[NDArray[np.int64], int]:
    side = -(-size // BLOCK)
    most = tuple(n - side + 1 for n in stars.shape)
    inside = _within(stars, side)
    may = np.ones(inside.shape, bool) if closed is None else _within(closed, side) == 0
    clear = may & (inside == 0)
    room = np.zeros(inside.shape, np.float32)
    still = clear.copy()
    for margin in range(1, side + 1):
        still &= _within(stars, side, margin) == 0
        room += still
    chance = np.random.default_rng(0).random(inside.shape, np.float32)
    chosen = np.empty((inside.size, 2), np.int64)
    reach = _APART * spacing / BLOCK
    count = clear_ones = kernels.spread_out(_ordered(clear, -room + chance), most, reach, side, chosen, 0)
    count = kernels.spread_out(_ordered(may & ~clear, inside + chance), most, _HOLE * reach, side, chosen, count)
    return chosen[:count, ::-1] * BLOCK + (side * BLOCK - size) // 2, clear_ones


def _ordered(some: Mask, value: NDArray[np.float32]) -> NDArray[np.int64]:
    places = np.argwhere(some)
    return places[np.argsort(value[some], kind="stable")]
