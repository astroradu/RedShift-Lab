from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel

PATCH = 8
NEAR = PATCH + 2
_FEW = 32
_CLOSE = 0.15


@kernel
def _nth(values: Any, count: int, n: int) -> Any:
    first, last = 0, count - 1
    while first < last:
        pivot = values[(first + last) // 2]
        i, j = first, last
        while i <= j:
            while values[i] < pivot:
                i += 1
            while values[j] > pivot:
                j -= 1
            if i <= j:
                values[i], values[j] = values[j], values[i]
                i, j = i + 1, j - 1
        if n <= j:
            last = j
        elif n >= i:
            first = i
        else:
            break
    return values[n]


@kernel
def median_grid(plane: Any, step: int, reach: int, out: Any, y0: int, y1: int) -> None:
    height, width = plane.shape
    size = (2 * reach + 1) ** 2
    values, close = np.empty(size, np.float32), np.empty(size + 1, np.float32)
    for gy in range(y0, y1):
        y = min(gy * step, height - 1)
        middle, near = np.float32(0), np.float32(-1)
        for gx in range(out.shape[1]):
            x = min(gx * step, width - 1)
            count = 0
            for j in range(max(y - reach, 0), min(y + reach + 1, height)):
                row = plane[j, max(x - reach, 0) : min(x + reach + 1, width)]
                into = values[count : count + row.size]
                for i in range(row.size):
                    into[i] = row[i]
                count += row.size
            half = count // 2
            low, high = middle - near, middle + near
            below, inside = 0, 0
            if near > 0 and count > _FEW:
                for i in range(count):
                    below += values[i] < low
                for i in range(count):
                    close[inside] = values[i]
                    inside += (values[i] >= low) & (values[i] <= high)
            if below <= half < below + inside:
                found = _nth(close, inside, half - below)
                near *= min(max(np.float32(_CLOSE) * count / inside, np.float32(0.5)), np.float32(1.5))
            else:
                found = _nth(values, count, half)
                near = np.float32(0)
                for i in range(count):
                    near += abs(values[i] - found)
                near *= np.float32(1.3 * _CLOSE / count)
            out[gy, gx] = middle = found


@kernel
def from_grid(grid: Any, step: int, out: Any, y0: int, y1: int) -> None:
    for y in range(y0, y1):
        j, v = y // step, np.float32((y % step) / step)
        for x in range(out.shape[1]):
            i, u = x // step, np.float32((x % step) / step)
            top = grid[j, i] * (1 - u) + grid[j, i + 1] * u
            low = grid[j + 1, i] * (1 - u) + grid[j + 1, i + 1] * u
            out[y, x] = top * (1 - v) + low * v


@kernel
def filter_groups(
    noisy: Any, guide: Any, guided: bool, waves: Any, haar: Any, window: Any, variance: Any, shared: Any,
    rows: Any, step: int, reach: int, most: int, far: float, limit: float, boost: float, total: Any, weight: Any,
) -> None:
    channels, height, width = noisy.shape
    size = PATCH * PATCH
    bottom, right = height - PATCH, width - PATCH
    room = (2 * reach + 1) ** 2
    distance, ys, xs = np.empty(room, np.float32), np.empty(room, np.int32), np.empty(room, np.int32)
    seen, clean = np.empty((most, size), np.float32), np.empty((most, size), np.float32)
    mixed, half = np.empty((most, size), np.float32), np.empty((PATCH, PATCH), np.float32)
    line, model = np.empty(size, np.float32), np.empty(size, np.float32)
    first, second = np.empty(size, np.float32), np.empty(size, np.float32)
    alike, zero, tiny = guide[0], np.float32(0), np.float32(1e-6)
    squared, least = np.float32(limit * limit), np.float32(0.02)
    for y in rows:
        for start in range(0, right + step, step):
            x = min(start, right)
            n = 0
            for j in range(max(0, y - reach), min(bottom, y + reach) + 1):
                for i in range(max(0, x - reach), min(right, x + reach) + 1):
                    d = zero
                    for v in range(PATCH):
                        part = zero
                        for u in range(PATCH):
                            t = alike[y + v, x + u] - alike[j + v, i + u]
                            part += t * t
                        d += part
                        if d > far:
                            break
                    if d <= far:
                        distance[n], ys[n], xs[n] = d, j, i
                        n += 1
            count, power = 1, 0
            while count * 2 <= min(n, most):
                count, power = count * 2, power + 1
            chosen = np.argpartition(distance[:n], count)[:count] if count < n else np.arange(n)
            chosen = np.sort(chosen)
            turn = haar[power]

            for c in range(channels):
                for q in range(count):
                    j, i = ys[chosen[q]], xs[chosen[q]]
                    for source, to in ((noisy, seen), (guide, clean)):
                        for v in range(PATCH):
                            half[v] = zero
                            for u in range(PATCH):
                                value = source[c, j + v, i + u]
                                for k in range(PATCH):
                                    half[v, k] += waves[k, u] * value
                        to[q] = zero
                        for k in range(PATCH):
                            for v in range(PATCH):
                                for u in range(PATCH):
                                    to[q, k * PATCH + u] += waves[k, v] * half[v, u]
                        if not guided:
                            break

                usual = variance[c]
                first[:], second[:] = usual, usual
                for q in range(count):
                    for p in range(q):
                        dy, dx = ys[chosen[q]] - ys[chosen[p]], xs[chosen[q]] - xs[chosen[p]]
                        if abs(dy) <= NEAR and abs(dx) <= NEAR:
                            both = shared[c, dy + NEAR, dx + NEAR]
                            add = np.float32(2 / count)
                            side = add if (q < count // 2) == (p < count // 2) else -add
                            for m in range(size):
                                first[m] += add * both[m]
                                second[m] += side * both[m]

                left = zero
                for q in range(count):
                    line[:], model[:] = zero, zero
                    for p in range(count):
                        k = turn[q, p]
                        if k != 0:
                            for m in range(size):
                                line[m] += k * seen[p, m]
                            if guided:
                                for m in range(size):
                                    model[m] += k * clean[p, m]
                    here = first if q == 0 else (second if q == 1 else usual)
                    for m in range(size):
                        noise = max(here[m], least * usual[m])
                        if guided:
                            strength = model[m] * model[m] * np.float32(boost)
                            keep = strength / (strength + noise)
                        else:
                            keep = np.float32(line[m] * line[m] > squared * noise)
                        if q == 0 and m == 0:
                            keep = np.float32(1)
                        left += keep * keep * noise
                        mixed[q, m] = keep * line[m]
                trust = 1 / max(left, tiny)

                for q in range(count):
                    line[:] = zero
                    for p in range(count):
                        k = turn[p, q]
                        if k != 0:
                            for m in range(size):
                                line[m] += k * mixed[p, m]
                    for v in range(PATCH):
                        half[v] = zero
                        for k in range(PATCH):
                            for u in range(PATCH):
                                half[v, u] += waves[k, v] * line[k * PATCH + u]
                    j, i = ys[chosen[q]], xs[chosen[q]]
                    for v in range(PATCH):
                        for u in range(PATCH):
                            value = zero
                            for k in range(PATCH):
                                value += waves[k, u] * half[v, k]
                            w = trust * window[v, u]
                            total[c, j + v, i + u] += w * value
                            weight[c, j + v, i + u] += w


@kernel
def find_lost(
    height: Any, gone: Any, blocked: Any, low: float, high: float, least: float, edge: int, y0: int, y1: int
) -> Any:
    found = []
    for y in range(max(y0, edge), min(y1, height.shape[0] - edge)):
        for x in range(edge, height.shape[1] - edge):
            h = height[y, x]
            if not low < h < high or blocked[y, x]:
                continue
            if h < height[y - 2 : y + 3, x - 2 : x + 3].max() or gone[y - 1 : y + 2, x - 1 : x + 2].max() < least:
                continue
            up, down, left, right = height[y - 1, x], height[y + 1, x], height[y, x - 1], height[y, x + 1]
            dy = 0.5 * (up - down) / (up - 2 * h + down - 1e-9)
            dx = 0.5 * (left - right) / (left - 2 * h + right - 1e-9)
            found.append((float(x), float(y), min(max(dx, -0.6), 0.6), min(max(dy, -0.6), 0.6)))
    out = np.empty((len(found), 4))
    for n in range(len(found)):
        for i in range(4):
            out[n, i] = found[n][i]
    return out


@kernel
def add_stars(height: Any, stars: Any, shape: Any, reach: int, out: Any) -> None:
    c, s = np.cos(shape[2]), np.sin(shape[2])
    for n in range(len(stars)):
        x, y, dx, dy = int(stars[n, 0]), int(stars[n, 1]), stars[n, 2], stars[n, 3]
        slope_y, slope_x = height[y - 1, x] - height[y + 1, x], height[y, x - 1] - height[y, x + 1]
        peak = height[y, x] - 0.25 * (slope_y * dy + slope_x * dx)
        for j in range(-reach, reach + 1):
            for i in range(-reach, reach + 1):
                u, v = i - dx, j - dy
                along, across = (c * u + s * v) / shape[0], (c * v - s * u) / shape[1]
                out[y + j, x + i] += peak * (1 + along * along + across * across) ** -shape[3]
