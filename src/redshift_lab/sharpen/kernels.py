from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel

LARGEST = 120


@kernel
def _extra(table: Any, dx: float, dy: float) -> float:
    reach = table.shape[0] // 2
    x, y = dx + reach, dy + reach
    i, j = int(np.floor(x)), int(np.floor(y))
    if i < 0 or j < 0 or i + 1 >= table.shape[1] or j + 1 >= table.shape[0]:
        return 0.0
    u, v = x - i, y - j
    return float(
        (table[j, i] * (1 - u) + table[j, i + 1] * u) * (1 - v)
        + (table[j + 1, i] * (1 - u) + table[j + 1, i + 1] * u) * v
    )


@kernel
def paint(out: Any, stars: Any, exponent: float, table: Any, faintest: float, y0: int, y1: int) -> None:
    width = out.shape[1]
    for n in range(len(stars)):
        x, y, height, a, b, c = stars[n]
        if height <= faintest:
            continue
        size = (height / faintest) ** (1 / exponent) - 1
        area = a * c - b * b
        across, down = min((size * c / area) ** 0.5, LARGEST), min((size * a / area) ** 0.5, LARGEST)
        for j in range(max(int(y - down), y0), min(int(y + down) + 2, y1)):
            dy = j + 0.5 - y
            for i in range(max(int(x - across), 0), min(int(x + across) + 2, width)):
                dx = i + 0.5 - x
                v = height * (1 + a * dx * dx + 2 * b * dx * dy + c * dy * dy) ** -exponent - faintest
                if v > 0:
                    out[j, i] += v + height * _extra(table, dx, dy)


@kernel
def paint_rings(out: Any, stars: Any, rings: Any, faintest: float, y0: int, y1: int) -> None:
    width, reach = out.shape[1], len(rings) - 1
    most = np.abs(rings).max()
    for n in range(len(stars)):
        x, y, height = stars[n, 0], stars[n, 1], stars[n, 2]
        if height * most <= faintest:
            continue
        for j in range(max(int(y - reach), y0), min(int(y + reach) + 2, y1)):
            dy = j + 0.5 - y
            for i in range(max(int(x - reach), 0), min(int(x + reach) + 2, width)):
                dx = i + 0.5 - x
                r = (dx * dx + dy * dy) ** 0.5
                k = int(r)
                if k < reach:
                    out[j, i] += height * (rings[k] + (r - k) * (rings[k + 1] - rings[k]))


@kernel
def paint_tables(out: Any, stars: Any, table: Any, faintest: float, y0: int, y1: int) -> None:
    width, reach = out.shape[1], table.shape[0] // 2
    most = np.abs(table).max()
    for n in range(len(stars)):
        x, y, height = stars[n, 0], stars[n, 1], stars[n, 2]
        if height * most <= faintest:
            continue
        for j in range(max(int(y - reach), y0), min(int(y + reach) + 2, y1)):
            for i in range(max(int(x - reach), 0), min(int(x + reach) + 2, width)):
                out[j, i] += height * _extra(table, i + 0.5 - x, j + 0.5 - y)


@kernel
def heights(
    plane: Any, model: Any, usable: Any, stars: Any, exponent: float, table: Any, radius: float, out: Any,
    n0: int, n1: int,
) -> None:
    height, width = plane.shape
    for n in range(n0, n1):
        x, y, before, a, b, c = stars[n]
        count, sp, sq, spp, spq = 0, 0.0, 0.0, 0.0, 0.0
        for j in range(max(int(y - radius), 0), min(int(y + radius) + 1, height)):
            dy = j + 0.5 - y
            for i in range(max(int(x - radius), 0), min(int(x + radius) + 1, width)):
                dx = i + 0.5 - x
                if dx * dx + dy * dy > radius * radius or not usable[j, i]:
                    continue
                p = (1 + a * dx * dx + 2 * b * dx * dy + c * dy * dy) ** -exponent + _extra(table, dx, dy)
                q = plane[j, i] - model[j, i] + before * p
                count, sp, sq, spp, spq = count + 1, sp + p, sq + q, spp + p * p, spq + p * q
        spread = count * spp - sp * sp
        out[n] = max((count * spq - sp * sq) / spread, 0.0) if count > 6 and spread > 1e-9 else before


@kernel
def left_over(rest: Any, usable: Any, stars: Any, out: Any, n0: int, n1: int) -> None:
    height, width = rest.shape
    size = out.shape[1]
    reach = size // 2
    for n in range(n0, n1):
        x, y, high = stars[n, 0] - 0.5, stars[n, 1] - 0.5, stars[n, 2]
        for v in range(size):
            for u in range(size):
                px, py = x + u - reach, y + v - reach
                i, j = int(np.floor(px)), int(np.floor(py))
                out[n, v, u] = np.nan
                if i < 0 or j < 0 or i + 1 >= width or j + 1 >= height:
                    continue
                if not (usable[j, i] and usable[j, i + 1] and usable[j + 1, i] and usable[j + 1, i + 1]):
                    continue
                f, g = px - i, py - j
                out[n, v, u] = (
                    (rest[j, i] * (1 - f) + rest[j, i + 1] * f) * (1 - g)
                    + (rest[j + 1, i] * (1 - f) + rest[j + 1, i + 1] * f) * g
                ) / high


@kernel
def grow(small: Any, own: Any, weight: Any, y0: int, y1: int) -> None:
    width = own.shape[1]
    high, wide = small.shape
    for y in range(y0, y1):
        v = (y + 0.5) / 2 - 0.5
        j = min(max(int(np.floor(v)), 0), high - 1)
        k = min(j + 1, high - 1)
        v = min(max(v - j, 0.0), 1.0)
        for x in range(width):
            w = weight[y, x]
            if w >= 1:
                continue
            u = (x + 0.5) / 2 - 0.5
            i = min(max(int(np.floor(u)), 0), wide - 1)
            m = min(i + 1, wide - 1)
            u = min(max(u - i, 0.0), 1.0)
            around = (small[j, i] * (1 - u) + small[j, m] * u) * (1 - v) + (small[k, i] * (1 - u) + small[k, m] * u) * v
            own[y, x] += (1 - w) * around


@kernel
def _seen(tables: Any, nodes: Any, shares: Any, u: float, v: float, out: Any) -> None:
    phases = tables.shape[1] - 1
    p, q = min(int(v * phases), phases - 1), min(int(u * phases), phases - 1)
    b, a = v * phases - p, u * phases - q
    out[:] = 0
    for n in range(len(nodes)):
        if shares[n] <= 0:
            continue
        table = tables[nodes[n]]
        for j, i, share in ((p, q, (1 - b) * (1 - a)), (p, q + 1, (1 - b) * a), (p + 1, q, b * (1 - a)), (p + 1, q + 1, b * a)):
            out += np.float32(shares[n] * share) * table[j, i]


@kernel
def paint_shapes(out: Any, stars: Any, nodes: Any, shares: Any, tables: Any, y0: int, y1: int) -> None:
    size = tables.shape[3]
    reach, one = size // 2, np.empty((size, size), np.float32)
    for n in range(len(stars)):
        x, y, light = stars[n]
        i0, j0 = int(np.floor(x)) - reach, int(np.floor(y)) - reach
        if light == 0 or j0 >= y1 or j0 + size <= y0 or i0 >= out.shape[1] or i0 + size <= 0:
            continue
        _seen(tables, nodes[n], shares[n], x - np.floor(x), y - np.floor(y), one)
        left, right = max(-i0, 0), min(out.shape[1] - i0, size)
        for j in range(max(y0 - j0, 0), min(y1 - j0, size)):
            for i in range(left, right):
                out[j0 + j, i0 + i] += np.float32(light) * one[j, i]


@kernel
def meet_shapes(
    plane: Any, weight: Any, stars: Any, nodes: Any, shares: Any, tables: Any, square: bool, out: Any, n0: int, n1: int
) -> None:
    size = tables.shape[3]
    reach, one = size // 2, np.empty((size, size), np.float32)
    for n in range(n0, n1):
        x, y = stars[n, 0], stars[n, 1]
        i0, j0 = int(np.floor(x)) - reach, int(np.floor(y)) - reach
        _seen(tables, nodes[n], shares[n], x - np.floor(x), y - np.floor(y), one)
        total = 0.0
        for j in range(max(-j0, 0), min(plane.shape[0] - j0, size)):
            for i in range(max(-i0, 0), min(plane.shape[1] - i0, size)):
                value = one[j, i] if square else plane[j0 + j, i0 + i]
                total += weight[j0 + j, i0 + i] * one[j, i] * value
        out[n] = total
