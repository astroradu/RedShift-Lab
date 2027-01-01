from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.registration import kernels
from redshift_lab.registration.transform import Points

type Indices = NDArray[np.int64]

_BRIGHTEST = (40, 90)
_CELLS = 250
_NEAR = 0.003
_LARGEST = 4.0
_SCALE_STEP = 0.01
_TURN_STEP = np.radians(1)
_SHIFT_STEP = 10.0
_OFFSET = 2**24
_GUESSES = 5
_CHECKED = 400
_WITHIN = 6.0
_FEWEST = 6


class Similarity(NamedTuple):
    turn: complex
    shift: complex

    def __call__(self, points: Points) -> Points:
        moved = self.turn * _complex(points) + self.shift
        return np.stack([moved.real, moved.imag], axis=1)


class _Triangles(NamedTuple):
    corners: Indices
    shape: Points


def find_similarity(reference: Points, light: Points) -> Similarity | None:
    for count in _BRIGHTEST:
        a, b = _complex(reference[:count]), _complex(light[:count])
        if min(len(a), len(b)) < 3:
            return None
        middle = a.mean()
        best, most = None, 0.0
        for guess in _guesses(a - middle, b):
            guess = Similarity(guess.turn, guess.shift - guess.turn * middle)
            beyond = _beyond_chance(reference[:_CHECKED], light[:_CHECKED], guess)
            if beyond > most:
                best, most = guess, beyond
        if best:
            return best
        if max(len(reference), len(light)) <= count:
            break
    return None


def nearest_pairs(a: Points, b: Points, radius: float) -> tuple[Indices, Indices]:
    def nearest(points: Points, others: Points) -> Indices:
        order = np.argsort(others[:, 1])
        found = np.empty(len(points), np.int64)
        kernels.nearest(points, others[order], radius, found)
        return np.where(found >= 0, order[found], -1) if len(order) else found

    if not len(a) or not len(b):
        return np.empty(0, np.int64), np.empty(0, np.int64)
    to_b, to_a = nearest(a, b), nearest(b, a)
    mine = np.flatnonzero((to_b >= 0) & (to_a[to_b] == np.arange(len(a))))
    return mine, to_b[mine]


def _guesses(a: NDArray[np.complex128], b: NDArray[np.complex128]) -> list[Similarity]:
    first, second = _triangles(a), _triangles(b)
    if not len(first.shape) or not len(second.shape):
        return []
    cells = (second.shape * _CELLS).astype(np.int64)
    cell = cells[:, 0] * _CELLS + cells[:, 1]
    order = np.argsort(cell)
    starts = np.searchsorted(cell[order], np.arange(_CELLS * _CELLS + 1))
    second = _Triangles(second.corners[order], second.shape[order])

    def join(out: Any) -> int:
        return kernels.alike(first.shape, second.shape, starts, _CELLS, _NEAR, out)

    pairs = np.empty((join(np.empty((0, 2), np.int64)), 2), np.int64)
    join(pairs)
    p, q = a[first.corners[pairs[:, 0]]], b[second.corners[pairs[:, 1]]]
    turns = (q[:, 1] - q[:, 0]) / (p[:, 1] - p[:, 0])
    likely = (np.abs(turns) > 1 / _LARGEST) & (np.abs(turns) < _LARGEST)
    p, q, turns = p[likely], q[likely], turns[likely]
    scales, angles = np.log(np.abs(turns)), np.angle(turns)

    guesses = []
    around = round(2 * np.pi / _TURN_STEP)
    rows = np.floor(scales / _SCALE_STEP).astype(np.int64)
    columns = np.floor(angles / _TURN_STEP).astype(np.int64) % around
    for row, column in _common(rows, columns, around):
        near = (rows - row < 2) & (rows >= row) & ((columns - column) % around < 2)
        turn = complex(np.median(turns[near].real), np.median(turns[near].imag))
        shifts = (q[near] - turn * p[near]).ravel()
        x = np.floor(shifts.real / _SHIFT_STEP).astype(np.int64)
        y = np.floor(shifts.imag / _SHIFT_STEP).astype(np.int64)
        fx, fy = _common(x, y)[0]
        agree = (x >= fx) & (x < fx + 2) & (y >= fy) & (y < fy + 2)
        guesses.append(_fit(p[near].ravel()[agree], q[near].ravel()[agree]))
    return guesses


def _common(rows: Indices, columns: Indices, around: int | None = None) -> list[tuple[int, int]]:
    if not len(rows):
        return []
    blocks = []
    for dy in (0, 1):
        for dx in (0, 1):
            shifted = columns - dx
            shifted = shifted % around if around else shifted
            blocks.append((rows - dy + _OFFSET) * 2 * _OFFSET + shifted + _OFFSET)
    found, counts = np.unique(np.concatenate(blocks), return_counts=True)
    best = found[np.argsort(-counts, kind="stable")[:_GUESSES]]
    return [(int(b // (2 * _OFFSET)) - _OFFSET, int(b % (2 * _OFFSET)) - _OFFSET) for b in best]


def _fit(p: NDArray[np.complex128], q: NDArray[np.complex128]) -> Similarity:
    middle, target = p.mean(), q.mean()
    away = p - middle
    turn = complex(np.vdot(away, q - target) / max(float(np.vdot(away, away).real), 1e-9))
    return Similarity(turn, complex(target - turn * middle))


def _beyond_chance(a: Points, b: Points, guess: Similarity) -> float:
    moved = guess(a)
    low, high = b.min(axis=0), b.max(axis=0)
    inside = moved[((moved >= low) & (moved <= high)).all(axis=1)]
    pairs = len(nearest_pairs(inside, b, _WITHIN)[0])
    chance = len(inside) * len(b) * np.pi * _WITHIN**2 / max(float(np.prod(high - low)), 1.0)
    return pairs - chance if pairs > chance + 5 * chance**0.5 + _FEWEST else 0.0


@lru_cache
def _corners(count: int) -> Indices:
    i, j, k = np.ogrid[:count, :count, :count]
    return np.argwhere((i < j) & (j < k))


def _triangles(stars: NDArray[np.complex128]) -> _Triangles:
    corners = _corners(len(stars))
    p = stars[corners]
    sides = np.abs(np.stack([p[:, 1] - p[:, 2], p[:, 2] - p[:, 0], p[:, 0] - p[:, 1]], 1))
    order = np.argsort(sides, axis=1)
    sides = np.take_along_axis(sides, order, 1)
    corners = np.take_along_axis(corners, order, 1)
    p = stars[corners]
    shape = sides[:, :2] / np.maximum(sides[:, 2:], 1e-9)
    clear = (shape[:, 0] > 0.1) & (shape[:, 1] - shape[:, 0] > _NEAR) & (shape[:, 1] < 1 - _NEAR)
    return _Triangles(corners[clear], shape[clear])


def _complex(points: Points) -> NDArray[np.complex128]:
    out: NDArray[np.complex128] = points @ np.array([1, 1j])
    return out
