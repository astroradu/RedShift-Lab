from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel


@kernel
def alike(a: Any, b: Any, starts: Any, cells: int, near: float, out: Any) -> int:
    count = 0
    for i in range(len(a)):
        cy, cx = int(a[i, 0] * cells), int(a[i, 1] * cells)
        for y in range(max(cy - 1, 0), min(cy + 2, cells)):
            first = y * cells + max(cx - 1, 0)
            last = y * cells + min(cx + 1, cells - 1)
            for j in range(starts[first], starts[last + 1]):
                if abs(a[i, 0] - b[j, 0]) < near and abs(a[i, 1] - b[j, 1]) < near:
                    if count < len(out):
                        out[count, 0], out[count, 1] = i, j
                    count += 1
    return count


@kernel
def nearest(points: Any, others: Any, radius: float, out: Any) -> None:
    ys = others[:, 1]
    for i in range(len(points)):
        x, y = points[i, 0], points[i, 1]
        best, out[i] = radius * radius, -1
        j = np.searchsorted(ys, y - radius)
        while j < len(others) and ys[j] <= y + radius:
            away = (others[j, 0] - x) ** 2 + (ys[j] - y) ** 2
            if away < best:
                best, out[i] = away, j
            j += 1


@kernel
def add_resampled(
    light: Any, grid: Any, step: int, factor: float, offset: float, total: Any, y0: int, y1: int
) -> None:
    height, width = light.shape
    for y in range(y0, y1):
        v = (y + 0.5) / step
        j = int(v)
        v -= j
        for x in range(total.shape[1]):
            u = (x + 0.5) / step
            i = int(u)
            u -= i
            a, b, c, d = (1 - v) * (1 - u), (1 - v) * u, v * (1 - u), v * u
            px = a * grid[j, i, 0] + b * grid[j, i + 1, 0] + c * grid[j + 1, i, 0] + d * grid[j + 1, i + 1, 0] - 0.5
            py = a * grid[j, i, 1] + b * grid[j, i + 1, 1] + c * grid[j + 1, i, 1] + d * grid[j + 1, i + 1, 1] - 0.5
            if not (0 <= px < width - 1 and 0 <= py < height - 1):
                continue
            left, top = int(px), int(py)
            fx, fy = px - left, py - top
            upper = (1 - fx) * light[top, left] + fx * light[top, left + 1]
            lower = (1 - fx) * light[top + 1, left] + fx * light[top + 1, left + 1]
            total[y, x] += ((1 - fy) * upper + fy * lower) * factor + offset


@kernel
def _place(factors: Any, order: int, u: float, v: float) -> Any:
    x = y = 0.0
    k, across = 0, 1.0
    for i in range(order + 1):
        power = across
        for _ in range(order + 1 - i):
            x += factors[k, 0] * power
            y += factors[k, 1] * power
            power *= v
            k += 1
        across *= u
    return x, y


@kernel
def reach(
    factors: Any, order: int, middle: Any, unit: float, corner: Any, step: int,
    width: int, height: int, covered: Any, every: int, limits: Any,
) -> None:
    columns, rows = limits[1], limits[3]
    limits[0], limits[1], limits[2], limits[3] = columns, -1, rows, -1
    for j in range(rows):
        v = (corner[1] + j * step - middle[1]) / unit
        for i in range(columns):
            x, y = _place(factors, order, (corner[0] + i * step - middle[0]) / unit, v)
            if not (0 < x < width and 0 < y < height):
                continue
            limits[0], limits[1] = min(limits[0], i), max(limits[1], i)
            limits[2], limits[3] = min(limits[2], j), max(limits[3], j)
            if i % every == 0 and j % every == 0:
                covered[j // every, i // every] = True


@kernel
def add_covered(
    factors: Any, order: int, middle: Any, unit: float, corner: Any, step: int,
    width: int, height: int, shift: float, total: Any, j0: int, j1: int,
) -> None:
    columns = (total.shape[1] + step - 1) // step
    grid = np.empty((2, columns + 1, 2))
    for j in range(j0, j1):
        for row in range(2):
            v = (corner[1] + (j + row) * step - middle[1]) / unit
            for i in range(columns + 1):
                u = (corner[0] + i * step - middle[0]) / unit
                x, y = _place(factors, order, u, v)
                grid[row, i, 0], grid[row, i, 1] = x - shift - 0.5, y - shift - 0.5
        for i in range(columns):
            ax, bx, cx, dx = grid[0, i, 0], grid[0, i + 1, 0], grid[1, i, 0], grid[1, i + 1, 0]
            ay, by, cy, dy = grid[0, i, 1], grid[0, i + 1, 1], grid[1, i, 1], grid[1, i + 1, 1]
            left, right = min(ax, bx, cx, dx), max(ax, bx, cx, dx)
            top, bottom = min(ay, by, cy, dy), max(ay, by, cy, dy)
            if right < 0 or left >= width - 1 or bottom < 0 or top >= height - 1:
                continue
            whole = left >= 0 and right < width - 1 and top >= 0 and bottom < height - 1
            for y in range(j * step, min((j + 1) * step, total.shape[0])):
                v = (y + 0.5) / step - j
                for x in range(i * step, min((i + 1) * step, total.shape[1])):
                    if not whole:
                        u = (x + 0.5) / step - i
                        px = (1 - v) * ((1 - u) * ax + u * bx) + v * ((1 - u) * cx + u * dx)
                        py = (1 - v) * ((1 - u) * ay + u * by) + v * ((1 - u) * cy + u * dy)
                        if not (0 <= px < width - 1 and 0 <= py < height - 1):
                            continue
                    total[y, x] += 1
