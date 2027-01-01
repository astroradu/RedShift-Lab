from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel

MISSING = 65535


@kernel
def _curve(counts: Any, limit: float, curve: Any) -> None:
    bins = len(counts)
    total = 0
    for i in range(bins):
        total += counts[i]
    if total == 0:
        for i in range(bins + 1):
            curve[i] = i / bins
        return
    most = limit * total / bins
    share = 0.0
    for _ in range(50):
        found, room = 0.0, 0
        for i in range(bins):
            if counts[i] + share < most:
                found += counts[i] + share
                room += 1
            else:
                found += most
        if room == 0 or total - found <= 1e-6 * total:
            break
        share += (total - found) / room
    so_far = 0.0
    curve[0] = 0
    for i in range(bins):
        so_far += min(counts[i] + share, most)
        curve[i + 1] = so_far
    for i in range(bins + 1):
        curve[i] /= so_far


@kernel
def _curves(codes: Any, reaches: Any, bins: int, limit: float, step: int, row: int, counts: Any, out: Any) -> None:
    height, width = codes.shape
    r = len(reaches) // 2
    y = row * step
    first, last = max(y - r, 0), min(y + r + 1, height)
    counts[:] = 0
    for j in range(first, last):
        for x in range(min(reaches[j - y + r] + 1, width)):
            if codes[j, x] != MISSING:
                counts[codes[j, x]] += 1
    _curve(counts, limit, out[0])
    for i in range(1, len(out)):
        x = i * step
        for j in range(first, last):
            reach = reaches[j - y + r]
            line = codes[j]
            for k in range(max(x - step - reach, 0), min(x - reach, width)):
                if line[k] != MISSING:
                    counts[line[k]] -= 1
            for k in range(max(x - step + reach + 1, 0), min(x + reach + 1, width)):
                if line[k] != MISSING:
                    counts[line[k]] += 1
        _curve(counts, limit, out[i])


@kernel
def equalize(
    light: Any, codes: Any, reaches: Any, bins: int, limit: float, step: int, out: Any, row0: int, row1: int
) -> None:
    height, width = light.shape
    places = (width - 1) // step + 2
    above = np.empty((places, bins + 1), np.float32)
    below = np.empty_like(above)
    counts = np.zeros(bins, np.int64)
    _curves(codes, reaches, bins, limit, step, row0, counts, above)
    for row in range(row0, row1):
        _curves(codes, reaches, bins, limit, step, row + 1, counts, below)
        for y in range(row * step, min((row + 1) * step, height)):
            down = np.float32((y - row * step) / step)
            for x in range(width):
                if codes[y, x] == MISSING:
                    out[y, x] = light[y, x]
                    continue
                i = x // step
                right = np.float32((x - i * step) / step)
                place = light[y, x] * np.float32(bins)
                b = min(int(place), bins - 1)
                part = place - np.float32(b)
                a0 = above[i, b] + part * (above[i, b + 1] - above[i, b])
                a1 = above[i + 1, b] + part * (above[i + 1, b + 1] - above[i + 1, b])
                b0 = below[i, b] + part * (below[i, b + 1] - below[i, b])
                b1 = below[i + 1, b] + part * (below[i + 1, b + 1] - below[i + 1, b])
                upper, lower = a0 + right * (a1 - a0), b0 + right * (b1 - b0)
                out[y, x] = upper + down * (lower - upper)
        above, below = below, above
