import math
from typing import Any

import numpy as np
from numba import njit

from redshift_lab.measure.kernels import kernel


def _lanczos_table(steps: int) -> Any:
    away = np.arange(steps + 1)[:, None] / steps - np.arange(-2, 4)
    weights = np.sinc(away) * np.sinc(away / 3)
    return (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)


_STEPS = 2048
_TABLE = _lanczos_table(_STEPS)


@kernel
def resample(
    src: Any, grid: Any, step: int, top: int, apart: int, limit: float, out: Any, factor: Any,
    y0: int, y1: int,
) -> None:
    height, width = src.shape
    for y in range(y0, y1):
        v = (top + apart * y + 0.5) / step
        j = int(v)
        v -= j
        row = (1 - v) * grid[j] + v * grid[j + 1]
        for x in range(out.shape[1]):
            u = (x + 0.5) / step
            i = int(u)
            u -= i
            px = (1 - u) * row[i, 0] + u * row[i + 1, 0] - 0.5
            py = (1 - u) * row[i, 1] + u * row[i + 1, 1] - 0.5
            if not (px >= 2 and py >= 2 and px < width - 3 and py < height - 3):
                out[y, x] = np.nan
                factor[y, x] = 0
                continue
            left, above = int(px), int(py)
            a, b = int((px - left) * _STEPS + 0.5), int((py - above) * _STEPS + 0.5)
            total, across, down = np.float32(0), np.float32(0), np.float32(0)
            low, high = np.float32(np.inf), np.float32(-np.inf)
            for r in range(6):
                line = src[above - 2 + r]
                part = np.float32(0)
                for q in range(6):
                    part += _TABLE[a, q] * line[left - 2 + q]
                total += _TABLE[b, r] * part
                across += _TABLE[a, r] * _TABLE[a, r]
                down += _TABLE[b, r] * _TABLE[b, r]
                if 1 <= r <= 4:
                    for q in range(1, 5):
                        low = min(low, line[left - 2 + q])
                        high = max(high, line[left - 2 + q])
            out[y, x] = low if total < low else total
            factor[y, x] = -across * down if high >= limit else across * down


@kernel
def correct(
    light: Any, factor: Any, share: Any, grid: Any, step: int, top: int, apart: int,
    y0: int, y1: int,
) -> None:
    for y in range(y0, y1):
        v = (top + apart * y + 0.5) / step
        j = int(v)
        v -= j
        row = (1 - v) * grid[j] + v * grid[j + 1]
        for x in range(light.shape[1]):
            u = (x + 0.5) / step
            i = int(u)
            u -= i
            gain = (1 - u) * row[i, 0] + u * row[i + 1, 0]
            scale = (1 - u) * row[i, 2] + u * row[i + 1, 2]
            light[y, x] = light[y, x] * gain - ((1 - u) * row[i, 1] + u * row[i + 1, 1])
            factor[y, x] *= gain * gain
            share[y, x] = scale * scale


@njit(nogil=True)
def middle(values: Any, count: int) -> float:
    k = count // 2
    low, high = 0, count - 1
    while low < high:
        pivot = values[(low + high) // 2]
        i, j = low, high
        while i <= j:
            while values[i] < pivot:
                i += 1
            while values[j] > pivot:
                j -= 1
            if i <= j:
                values[i], values[j] = values[j], values[i]
                i += 1
                j -= 1
        if k <= j:
            high = j
        elif k >= i:
            low = i
        else:
            break
    if count % 2:
        return float(values[k])
    below = values[0]
    for i in range(1, k):
        below = max(below, values[i])
    return 0.5 * (float(below) + float(values[k]))


@kernel
def medians(cube: Any, out: Any, y0: int, y1: int) -> None:
    count, _, width = cube.shape
    values = np.empty(count, np.float32)
    for y in range(y0, y1):
        for x in range(width):
            k = 0
            for i in range(count):
                if cube[i, y, x] == cube[i, y, x]:
                    values[k] = cube[i, y, x]
                    k += 1
            out[y, x] = middle(values, k) if k else np.nan


@kernel
def measure_boxes(
    light: Any, centre: Any, variance: float, gain: float, edges: Any, level: Any, spread: Any
) -> None:
    values = np.empty(light.size, np.float32)
    for b in range(len(edges) - 1):
        level[b] = spread[b] = 0
        for turn in range(2):
            k = 0
            for y in range(light.shape[0]):
                for x in range(edges[b], edges[b + 1]):
                    off = light[y, x] - centre[y, x]
                    if off == off:
                        if turn:
                            noise = math.sqrt(variance + gain * max(centre[y, x], 0.0))
                            off = abs(off - level[b]) / noise
                        values[k] = off
                        k += 1
            if not k:
                break
            if turn:
                spread[b] = middle(values, k)
            else:
                level[b] = middle(values, k)


@kernel
def enlarge(boxes: Any, box_y: Any, box_x: Any, top: int, out: Any, y0: int, y1: int) -> None:
    rows, columns = boxes.shape
    for y in range(y0, y1):
        j = 0
        while j < rows - 2 and top + y > box_y[j + 1]:
            j += 1
        j1 = min(j + 1, rows - 1)
        t = (top + y - box_y[j]) / (box_y[j1] - box_y[j]) if j1 > j else 0.0
        i = 0
        for x in range(out.shape[1]):
            while i < columns - 2 and x > box_x[i + 1]:
                i += 1
            i1 = min(i + 1, columns - 1)
            u = (x - box_x[i]) / (box_x[i1] - box_x[i]) if i1 > i else 0.0
            upper = boxes[j, i] * (1 - u) + boxes[j, i1] * u
            lower = boxes[j1, i] * (1 - u) + boxes[j1, i1] * u
            out[y, x] = upper * (1 - t) + lower * t


@kernel
def faintest_good(cube: Any, factor: Any, signal: Any, out: Any, y0: int, y1: int) -> None:
    count, _, width = cube.shape
    out[y0:y1] = np.inf
    for i in range(count):
        for y in range(y0, y1):
            for x in range(width):
                if factor[i, y, x] > 0 and signal[i] < out[y, x]:
                    out[y, x] = signal[i]


@kernel
def drop_clipped(light: Any, factor: Any, signal: float, faintest: Any, y0: int, y1: int) -> None:
    for y in range(y0, y1):
        for x in range(light.shape[1]):
            if factor[y, x] < 0:
                factor[y, x] = -factor[y, x]
                if faintest[y, x] <= signal * (2 / 3):
                    light[y, x] = np.nan


@kernel
def spread(centre: Any, reach: int, out: Any, y0: int, y1: int) -> None:
    height, width = centre.shape
    first, last = max(y0 - reach, 0), min(y1 + reach, height)
    low = np.empty((last - first, width), np.float32)
    high = np.empty((last - first, width), np.float32)
    for y in range(first, last):
        for x in range(width):
            a, b = np.float32(np.inf), np.float32(-np.inf)
            for i in range(max(x - reach, 0), min(x + reach + 1, width)):
                z = centre[y, i]
                if z == z:
                    a = min(a, z)
                    b = max(b, z)
            low[y - first, x] = a
            high[y - first, x] = b
    for y in range(y0, y1):
        for x in range(width):
            a, b = np.float32(np.inf), np.float32(-np.inf)
            for j in range(max(y - reach, 0) - first, min(y + reach + 1, height) - first):
                a = min(a, low[j, x])
                b = max(b, high[j, x])
            out[y, x] = b - a if b > a else 0


@kernel
def clip(
    cube: Any, factor: Any, variance: Any, gain: Any, above: Any, below: Any, contrast: Any,
    high: float, low: float, weights: Any, centre: Any, out: Any, y0: int, y1: int,
) -> None:
    count, _, width = cube.shape
    for y in range(y0, y1):
        for x in range(width):
            m, t = float(centre[y, x]), contrast[y, x]
            found, of_median, total = 0, 0.0, 0.0
            for i in range(count):
                out[i, y, x] = 0
                if cube[i, y, x] == cube[i, y, x]:
                    found += 1
                    total += weights[i]
                    e = (variance[i] + gain[i] * max(m, 0.0)) * factor[i, y, x]
                    of_median += weights[i] ** 2 * e
            if found < 3:
                continue
            of_median *= 1.57 / total**2
            for turn in range(4):
                changed, sums, total = False, 0.0, 0.0
                for i in range(count):
                    z = cube[i, y, x]
                    if z != z:
                        continue
                    d = z - m
                    e = (variance[i] + gain[i] * max(m, 0.0)) * factor[i, y, x] + of_median
                    e = math.sqrt(e)
                    off = d > high * e + above[i] * t or d < -low * e - below[i] * t
                    if off != out[i, y, x]:
                        changed = True
                        out[i, y, x] = off
                    if not off:
                        sums += weights[i] * z
                        total += weights[i]
                if total <= 0:
                    break
                m, of_median = sums / total, 0.0
                if not changed and turn:
                    break
            centre[y, x] = m


@kernel
def residuals(
    light: Any, factor: Any, centre: Any, variance: float, gain: float, above: float, below: float,
    contrast: Any, out: Any,
) -> None:
    for y in range(light.shape[0]):
        for x in range(light.shape[1]):
            z = light[y, x] - centre[y, x]
            if z != z:
                out[y, x] = 0
                continue
            up, down = above * contrast[y, x], below * contrast[y, x]
            z = z - up if z > up else (z + down if z < -down else 0.0)
            e = math.sqrt((variance + gain * max(centre[y, x], 0.0)) * max(factor[y, x], 1e-6))
            out[y, x] = min(max(z / e, -8.0), 8.0)


@kernel
def grow(mask: Any, off: Any, least: float, out: Any) -> None:
    height, width = mask.shape
    for y in range(height):
        for x in range(width):
            out[y, x] = mask[y, x]
            if not mask[y, x] and abs(off[y, x]) > least:
                for j in range(max(y - 1, 0), min(y + 2, height)):
                    for i in range(max(x - 1, 0), min(x + 2, width)):
                        if mask[j, i]:
                            out[y, x] = 1


@kernel
def halve(off: Any, rejected: Any, cap: float, scale: float, out: Any) -> None:
    for y in range(out.shape[0]):
        for x in range(out.shape[1]):
            total = 0.0
            for j in range(2 * y, 2 * y + 2):
                for i in range(2 * x, 2 * x + 2):
                    z = off[j, i]
                    total += min(max(z, -cap), cap) if rejected[j, i] else z
            out[y, x] = round(min(max(total / 4 * scale, -127.0), 127.0))


@kernel
def soften(src: Any, out: Any, y0: int, y1: int) -> None:
    height, width = src.shape
    for y in range(y0, y1):
        for x in range(width):
            total, weight = 0.0, 0.0
            for j in range(max(y - 1, 0), min(y + 2, height)):
                for i in range(max(x - 1, 0), min(x + 2, width)):
                    w = (2 - abs(j - y)) * (2 - abs(i - x))
                    total += w * src[j, i]
                    weight += w
            out[y, x] = total / weight


_exact = njit(nogil=True, cache=True)


@_exact
def along_lines(src: Any, lines: Any, out: Any, which: Any, y0: int, y1: int) -> None:
    height, width = src.shape
    directions, length, _ = lines.shape
    total, seen = np.empty(width, np.float32), np.empty(width, np.float32)
    for y in range(y0, y1):
        out[y] = 0
        which[y] = 0
        for d in range(directions):
            total[:] = 0
            seen[:] = 0
            rows = 0
            k = 0
            while k < length:
                many = 4 if k + 4 <= length and y + lines[d, k, 0] >= 0 and y + lines[d, k + 3, 0] < height else 1
                first, last = 0, width
                for n in range(k, k + many):
                    first, last = max(first, -lines[d, n, 1]), min(last, width - lines[d, n, 1])
                first, last = min(first, width), max(last, 0)
                if many == 4 and first < last:
                    into = total[first:last]
                    a = src[y + lines[d, k, 0], first + lines[d, k, 1] : last + lines[d, k, 1]]
                    b = src[y + lines[d, k + 1, 0], first + lines[d, k + 1, 1] : last + lines[d, k + 1, 1]]
                    c = src[y + lines[d, k + 2, 0], first + lines[d, k + 2, 1] : last + lines[d, k + 2, 1]]
                    e = src[y + lines[d, k + 3, 0], first + lines[d, k + 3, 1] : last + lines[d, k + 3, 1]]
                    for x in range(into.size):
                        into[x] = into[x] + a[x] + b[x] + c[x] + e[x]
                else:
                    first, last = 0, 0
                for n in range(k, k + many):
                    j, i = y + lines[d, n, 0], lines[d, n, 1]
                    if j < 0 or j >= height:
                        continue
                    rows += 1
                    row = src[j]
                    left, right = min(max(0, -i), width), max(min(width, width - i), 0)
                    for x in range(left, first):
                        total[x] += row[x + i]
                    for x in range(max(last, left), right):
                        total[x] += row[x + i]
                    seen[:left] -= 1
                    seen[right:] -= 1
                k += many
            seen += rows
            for x in range(width):
                if seen[x] > length * 0.5:
                    value = total[x] / math.sqrt(seen[x])
                    if value > out[y, x]:
                        out[y, x] = value
                        which[y, x] = d


@_exact
def _along(src: Any, line: Any, y: int, x: int) -> Any:
    height, width = src.shape
    total, seen = np.float32(0), np.float32(0)
    for k in range(len(line)):
        j, i = y + line[k, 0], x + line[k, 1]
        if 0 <= j < height and 0 <= i < width:
            total += src[j, i]
            seen += np.float32(1)
    return total / math.sqrt(seen) if seen > len(line) * 0.5 else np.float32(0)


@_exact
def follow(src: Any, line: Any, starts: Any, least: float, out: Any) -> None:
    height, width = src.shape
    waiting = [(0, 0)]
    waiting.pop()
    for n in range(len(starts)):
        y, x = starts[n]
        if not out[y, x]:
            waiting.append((y, x))
            out[y, x] = 1
        while waiting:
            b, a = waiting.pop()
            for j in range(max(b - 1, 0), min(b + 2, height)):
                for i in range(max(a - 1, 0), min(a + 2, width)):
                    if not out[j, i] and _along(src, line, j, i) > least:
                        out[j, i] = 1
                        waiting.append((j, i))


@kernel
def widen(mask: Any, reach: int, out: Any) -> None:
    height, width = mask.shape
    out[:] = 0
    for y in range(height):
        for x in range(width):
            if mask[y, x]:
                out[max(y - reach, 0) : y + reach + 1, max(x - reach, 0) : x + reach + 1] = 1


@kernel
def drop_shared(mask: Any, shared: Any, most: float) -> None:
    height, width = mask.shape
    seen = np.zeros(mask.shape, np.uint8)
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or seen[y, x]:
                continue
            seen[y, x] = 1
            part, at, on_shared = [(y, x)], 0, 0
            while at < len(part):
                b, a = part[at]
                at += 1
                on_shared += shared[b, a]
                for j in range(max(b - 1, 0), min(b + 2, height)):
                    for i in range(max(a - 1, 0), min(a + 2, width)):
                        if mask[j, i] and not seen[j, i]:
                            seen[j, i] = 1
                            part.append((j, i))
            if on_shared > most * len(part):
                for b, a in part:
                    mask[b, a] = 0


@kernel
def add(
    light: Any, weight: float, share: Any, rejected: Any, trail: Any, kept: Any, every: Any,
    covered: Any, dropped: Any, y0: int, y1: int,
) -> int:
    lost = 0
    for y in range(y0, y1):
        for x in range(light.shape[1]):
            z = light[y, x]
            if z != z:
                continue
            w = weight * share[y, x]
            covered[y, x] += 1
            every[y, x, 0] += w * z
            every[y, x, 1] += w
            j, i = y // 2, x // 2
            on_trail = j < trail.shape[0] and i < trail.shape[1] and trail[j, i]
            if on_trail or (rejected[y, x >> 3] >> (7 - (x & 7))) & 1:
                dropped[y, x] += 1
                lost += 1
            else:
                kept[y, x, 0] += w * z
                kept[y, x, 1] += w
    return lost


@njit(nogil=True)
def between(grid: Any, j: int, i: int, v: float, u: float, k: int) -> float:
    upper = (1 - u) * grid[j, i, k] + u * grid[j, i + 1, k]
    lower = (1 - u) * grid[j + 1, i, k] + u * grid[j + 1, i + 1, k]
    return float((1 - v) * upper + v * lower)


@kernel
def drop(
    src: Any, grid: Any, step: int, scale: int, size: float, sky: float, signal: float,
    corrections: Any, corrected: bool, weight: float, limit: float, faintest: Any,
    rejected: Any, trail: Any, free: Any, out: Any, y0: int, y1: int,
) -> None:
    height, width = src.shape
    for y in range(y0, y1):
        v = (y + 0.5) / scale / step
        j = int(v)
        v -= j
        b = y // scale
        for x in range(out.shape[1]):
            a = x // scale
            if not free[b, a]:
                on_trail = (
                    b // 2 < trail.shape[0] and a // 2 < trail.shape[1] and trail[b // 2, a // 2]
                )
                if on_trail or (rejected[b, a >> 3] >> (7 - (a & 7))) & 1:
                    continue
            u = (x + 0.5) / scale / step
            i = int(u)
            u -= i
            here, down = between(grid, j, i, v, u, 0), between(grid, j, i, v, u, 1)
            if not (here >= 0 and down >= 0 and here < width and down < height):
                continue
            xx = (grid[j, i + 1, 0] - grid[j, i, 0]) / step
            yx = (grid[j, i + 1, 1] - grid[j, i, 1]) / step
            xy = (grid[j + 1, i, 0] - grid[j, i, 0]) / step
            yy = (grid[j + 1, i, 1] - grid[j, i, 1]) / step
            area = xx * yy - xy * yx
            zoom = scale / math.sqrt(abs(area))
            half = size * zoom / 2
            reach = 1.5 * (0.5 + half) / zoom
            gain, offset, w = 1.0, sky / signal, weight
            if corrected:
                gain, offset = between(corrections, j, i, v, u, 0), between(corrections, j, i, v, u, 1)
                w = weight * between(corrections, j, i, v, u, 2) ** 2
            if faintest[b, a] <= signal * (2 / 3):
                left, above, clipped = int(here - 0.5), int(down - 0.5), False
                for q in range(max(above - 1, 0), min(above + 3, height)):
                    for p in range(max(left - 1, 0), min(left + 3, width)):
                        clipped |= src[q, p] >= limit
                if clipped:
                    continue
            total, seen = 0.0, 0.0
            for q in range(
                max(math.ceil(down - reach - 0.5), 0), min(int(down + reach + 0.5), height)
            ):
                for p in range(
                    max(math.ceil(here - reach - 0.5), 0), min(int(here + reach + 0.5), width)
                ):
                    z = src[q, p]
                    if z != z:
                        continue
                    ox, oy = p + 0.5 - here, q + 0.5 - down
                    dx = scale * (yy * ox - xy * oy) / area
                    dy = scale * (xx * oy - yx * ox) / area
                    wide = min(dx + half, 0.5) - max(dx - half, -0.5)
                    high = min(dy + half, 0.5) - max(dy - half, -0.5)
                    if wide > 0 and high > 0:
                        total += wide * high * (z / signal * gain - offset)
                        seen += wide * high
            out[y, x, 0] += w * total
            out[y, x, 1] += w * seen
            out[y, x, 2] += w * size * size


@kernel
def enlarge_twice(src: Any, covered: Any, out: Any, y0: int, y1: int) -> None:
    height, width = src.shape
    for y in range(y0, y1):
        j = y // 2
        j1 = min(max(j + (1 if y % 2 else -1), 0), height - 1)
        for x in range(out.shape[1]):
            i = x // 2
            i1 = min(max(i + (1 if x % 2 else -1), 0), width - 1)
            out[y, x] = 0
            if not covered[j, i]:
                continue
            total, weight = 0.0, 0.0
            for b, wy in ((j, 0.75), (j1, 0.25)):
                for a, wx in ((i, 0.75), (i1, 0.25)):
                    if covered[b, a]:
                        total += wy * wx * src[b, a]
                        weight += wy * wx
            out[y, x] = total / weight
