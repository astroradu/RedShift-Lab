from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel


@kernel
def medians(rest: Any, use: Any, down: bool, out: Any, n0: int, n1: int) -> None:
    length = rest.shape[0] if down else rest.shape[1]
    line = np.empty(length, np.float32)
    for n in range(n0, n1):
        count = 0
        for i in range(length):
            y, x = (i, n) if down else (n, i)
            if use[y, x]:
                line[count] = rest[y, x]
                count += 1
        out[n, 0] = np.median(line[:count]) if count else 0
        out[n, 1] = count


@kernel
def centres(plane: Any, use: Any, limits: Any, reach: float, out: Any, n0: int, n1: int) -> None:
    line = np.empty(plane.shape[0], np.float32)
    for x in range(n0, n1):
        for part in range(limits.size - 1):
            count = 0
            for y in range(limits[part], limits[part + 1]):
                if use[y, x]:
                    line[count] = plane[y, x]
                    count += 1
            if count < 8:
                out[x, part] = np.nan
                continue
            middle = np.median(line[:count])
            total, near = 0.0, 0
            for i in range(count):
                if abs(line[i] - middle) <= reach:
                    total += line[i]
                    near += 1
            out[x, part] = total / near if near else middle


@kernel
def smoothed(values: Any, weights: Any, stiff: float) -> Any:
    n, m = values.shape
    k = stiff**4
    a, b, c = weights + 1e-6, np.zeros(n), np.zeros(n)
    for i in range(n - 2):
        a[i] += k
        a[i + 1] += 4 * k
        a[i + 2] += k
        b[i] -= 2 * k
        b[i + 1] -= 2 * k
        c[i] += k
    for i in range(n):
        if i >= 1:
            a[i] -= b[i - 1] ** 2 * a[i - 1]
            if i >= 2:
                a[i] -= c[i - 2] ** 2 * a[i - 2]
            b[i] -= b[i - 1] * a[i - 1] * c[i - 1]
        b[i] /= a[i]
        c[i] /= a[i]
    out = values.copy()
    for i in range(1, n):
        for j in range(m):
            out[i, j] -= b[i - 1] * out[i - 1, j]
            if i >= 2:
                out[i, j] -= c[i - 2] * out[i - 2, j]
    for i in range(n - 1, -1, -1):
        for j in range(m):
            out[i, j] /= a[i]
            if i + 1 < n:
                out[i, j] -= b[i] * out[i + 1, j]
            if i + 2 < n:
                out[i, j] -= c[i] * out[i + 2, j]
    return out


@kernel
def segments(rest: Any, use: Any, block: int, noise: float, sure: float, least: int, out: Any, counts: Any, n0: int, n1: int) -> None:
    width = rest.shape[1]
    blocks = width // block
    total, pixels = np.zeros(blocks + 1), np.zeros(blocks + 1)
    for y in range(n0, n1):
        for round_ in range(out.shape[1]):
            for i in range(blocks):
                value, count = 0.0, 0
                for x in range(i * block, (i + 1) * block):
                    if use[y, x]:
                        value += rest[y, x]
                        count += 1
                for s in range(round_):
                    a, b, level = out[y, s, 0], out[y, s, 1], out[y, s, 2]
                    if a < (i + 1) * block and b > i * block:
                        for x in range(max(int(a), i * block), min(int(b), (i + 1) * block)):
                            if use[y, x]:
                                value -= level
                total[i + 1] = total[i] + value
                pixels[i + 1] = pixels[i] + count
            best, first, last = 0.0, 0, 0
            for i in range(blocks):
                for j in range(i + least, blocks + 1):
                    count = pixels[j] - pixels[i]
                    if count * 2 < (j - i) * block:
                        continue
                    value = total[j] - total[i]
                    score = value * value / count
                    if score > best:
                        best, first, last = score, i, j
            if best * block < (sure * noise) ** 2:
                break
            level = (total[last] - total[first]) / (pixels[last] - pixels[first])
            start, end = first * block, last * block
            for side in range(2):
                at = start if side == 0 else end
                low, high = max(at - block, 0), min(at + block, width)
                gain, top, place = 0.0, -1e30, at
                for x in range(low, high + 1):
                    if gain > top:
                        top, place = gain, x
                    if x < high and use[y, x]:
                        speaks = (rest[y, x] - level / 2) * level
                        gain += -speaks if side == 0 else speaks
                if side == 0:
                    start = place
                else:
                    end = place
            out[y, round_, 0], out[y, round_, 1], out[y, round_, 2] = start, end, level
            counts[y] = round_ + 1
