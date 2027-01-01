import math
from typing import Any

import numpy as np
from numba import njit

from redshift_lab.measure.kernels import kernel
from redshift_lab.stacking.kernels import middle

BOX = 16


@kernel
def box_medians(pixels: Any, side: int, out: Any, y0: int, y1: int) -> None:
    values = np.empty(side * side, np.float32)
    for y in range(y0, y1):
        for x in range(out.shape[1]):
            k = 0
            for j in range(y * side, (y + 1) * side):
                for i in range(x * side, (x + 1) * side):
                    if pixels[j, i] == pixels[j, i]:
                        values[k] = pixels[j, i]
                        k += 1
            out[y, x] = middle(values, k) if k else np.nan


@kernel
def warp(image: Any, places: Any, side: int, out: Any, y0: int, y1: int) -> None:
    height, width = image.shape
    for y in range(y0, y1):
        for x in range(out.shape[1]):
            px, py = places[y, x, 0] / side - 0.5, places[y, x, 1] / side - 0.5
            if not (px >= 0 and py >= 0 and px < width - 1 and py < height - 1):
                out[y, x] = np.nan
                continue
            i, j = int(px), int(py)
            u, v = px - i, py - j
            upper = image[j, i] * (1 - u) + image[j, i + 1] * u
            lower = image[j + 1, i] * (1 - u) + image[j + 1, i + 1] * u
            out[y, x] = upper * (1 - v) + lower * v


@kernel
def clipped_mean(cube: Any, weights: Any, out: Any, y0: int, y1: int) -> None:
    count = len(cube)
    values = np.empty(count, np.float32)
    for y in range(y0, y1):
        for x in range(cube.shape[2]):
            k = 0
            for i in range(count):
                if cube[i, y, x] == cube[i, y, x]:
                    values[k] = cube[i, y, x]
                    k += 1
            if not k:
                out[y, x] = np.nan
                continue
            centre = middle(values, k)
            k = 0
            for i in range(count):
                if cube[i, y, x] == cube[i, y, x]:
                    values[k] = abs(cube[i, y, x] - centre)
                    k += 1
            limit = 3 * 1.4826 * middle(values, k) + 1e-9
            total = weight = 0.0
            for i in range(count):
                z = cube[i, y, x]
                if z == z and abs(z - centre) <= limit:
                    total += weights[i] * z
                    weight += weights[i]
            out[y, x] = total / weight


@njit(nogil=True)
def _solve(square: Any, right: Any) -> Any:
    count = len(right)
    answer = right.copy()
    for a in range(count):
        for b in range(a + 1):
            t = square[a, b]
            for k in range(b):
                t -= square[a, k] * square[b, k]
            square[a, b] = math.sqrt(max(t, 1e-300)) if a == b else t / square[b, b]
    for a in range(count):
        for k in range(a):
            answer[a] -= square[a, k] * answer[k]
        answer[a] /= square[a, a]
    for a in range(count - 1, -1, -1):
        for k in range(a + 1, count):
            answer[a] -= square[k, a] * answer[k]
        answer[a] /= square[a, a]
    return answer


@kernel
def fit_surface(values: Any, weights: Any, terms: Any, start: Any, clip: float) -> Any:
    count = terms.shape[2]
    off = np.empty(values.size, np.float32)
    factors = np.zeros(count)
    for _ in range(3):
        square, right = np.zeros((count, count)), np.zeros(count)
        for y in range(values.shape[0]):
            for x in range(values.shape[1]):
                w = weights[y, x]
                if w > 0:
                    z = w * (values[y, x] - start[y, x])
                    for a in range(count):
                        right[a] += z * terms[y, x, a]
                        t = w * terms[y, x, a]
                        for b in range(a + 1):
                            square[a, b] += t * terms[y, x, b]
        trace = 0.0
        for a in range(count):
            trace += square[a, a]
            for b in range(a):
                square[b, a] = square[a, b]
        if not trace > 0:
            return factors
        for a in range(count):
            square[a, a] += 1e-6 * trace / count
        factors = _solve(square, right)
        k = 0
        for y in range(values.shape[0]):
            for x in range(values.shape[1]):
                if weights[y, x] > 0:
                    fitted = start[y, x]
                    for a in range(count):
                        fitted += terms[y, x, a] * factors[a]
                    off[k] = values[y, x] - fitted
                    k += 1
        centre = middle(off, k)
        for n in range(k):
            off[n] = abs(off[n] - centre)
        limit = clip * 1.4826 * middle(off, k)
        for y in range(values.shape[0]):
            for x in range(values.shape[1]):
                if weights[y, x] > 0:
                    fitted = start[y, x]
                    for a in range(count):
                        fitted += terms[y, x, a] * factors[a]
                    if math.fabs(values[y, x] - fitted) > limit:
                        weights[y, x] = 0
    return factors
