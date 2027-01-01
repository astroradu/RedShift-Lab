from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel

LARGEST = 600
_STEP = 0.25


@kernel
def _ring(image: Any, x: float, y: float, r: int, values: Any) -> Any:
    height, width = image.shape
    n = 0
    low, high = max(r - 0.5, 0.0) ** 2, (r + 0.5) ** 2
    for j in range(max(int(y) - r - 1, 0), min(int(y) + r + 2, height)):
        dy = j + 0.5 - y
        left = low - dy * dy
        inner = int(left**0.5) if left > 0 else 0
        reach = high - dy * dy
        if reach <= 0:
            continue
        outer = int(reach**0.5) + 1
        for i in range(max(int(x) - outer, 0), min(int(x) + outer + 1, width)):
            dx = i + 0.5 - x
            if inner > 2 and abs(dx) < inner - 1:
                continue
            if low <= dx * dx + dy * dy < high and image[j, i] != 0:
                values[n] = image[j, i]
                n += 1
    return (np.median(values[:n]) if n else 0.0), n


@kernel
def reach(
    image: Any, stars: Any, noise: float, most: Any, profiles: Any, out: Any, n0: int, n1: int
) -> None:
    values = np.empty(16 * LARGEST, np.float32)
    counts = np.empty(LARGEST + 1)
    for n in range(n0, n1):
        x, y, first = stars[n]
        rings = profiles[n]
        last = min(int(most[n]), LARGEST, rings.size - 2)
        known = -1
        r = int(first)
        while r < last:
            next_ = min(r + max(1, int(_STEP * r)), last)
            while known < next_:
                known += 1
                rings[known], counts[known] = _ring(image, x, y, known, values)
            if counts[r] == 0 or counts[next_] == 0:
                break
            error = 1.25 * noise * (1 / counts[r] + 1 / counts[next_]) ** 0.5
            if rings[r] - rings[next_] < max(0.4 * noise, 2.5 * error):
                break
            r += 1
        out[n, 0] = r
        out[n, 1] = rings[min(r, known)] if known >= 0 else 0.0
        half = int(first)
        while half < r and rings[half] - out[n, 1] > 0.5 * (rings[int(first)] - out[n, 1]):
            half += 1
        out[n, 2] = half


@kernel
def take_away(image: Any, stars: Any, reached: Any, profiles: Any) -> None:
    height, width = image.shape
    for n in range(len(stars)):
        x, y = stars[n, 0], stars[n, 1]
        radius, level = reached[n, 0], reached[n, 1]
        size = int(radius)
        for j in range(max(int(y) - size - 1, 0), min(int(y) + size + 2, height)):
            for i in range(max(int(x) - size - 1, 0), min(int(x) + size + 2, width)):
                r = ((i + 0.5 - x) ** 2 + (j + 0.5 - y) ** 2) ** 0.5
                if r >= size or image[j, i] == 0:
                    continue
                k = int(r)
                light = profiles[n, k] + (r - k) * (profiles[n, k + 1] - profiles[n, k]) - level
                if light > 0:
                    image[j, i] -= light


@kernel
def white_areas(image: Any, white: float, smallest: int) -> Any:
    height, width = image.shape
    seen = np.zeros((height, width), np.bool_)
    found = []
    stack = [(0, 0)]
    for y in range(height):
        for x in range(width):
            if seen[y, x] or image[y, x] < white:
                continue
            stack.append((y, x))
            seen[y, x] = True
            area, sx, sy = 0, 0.0, 0.0
            while len(stack) > 1:
                j, i = stack.pop()
                area, sx, sy = area + 1, sx + i, sy + j
                for v in range(max(j - 1, 0), min(j + 2, height)):
                    for u in range(max(i - 1, 0), min(i + 2, width)):
                        if not seen[v, u] and image[v, u] >= white:
                            seen[v, u] = True
                            stack.append((v, u))
            if area >= smallest:
                found.append((sx / area + 0.5, sy / area + 0.5, float(area)))
    out = np.empty((len(found), 3))
    for n in range(len(found)):
        out[n, 0], out[n, 1], out[n, 2] = found[n]
    return out


@kernel
def draw(out: Any, stars: Any, softness: float, y0: int, y1: int) -> None:
    width = out.shape[1]
    for n in range(len(stars)):
        x, y, major, minor, angle = stars[n]
        cos, sin = np.cos(angle), np.sin(angle)
        for j in range(max(int(y - major) - 1, y0), min(int(y + major) + 2, y1)):
            dy = j + 0.5 - y
            for i in range(max(int(x - major) - 1, 0), min(int(x + major) + 2, width)):
                dx = i + 0.5 - x
                along, across = dx * cos + dy * sin, dy * cos - dx * sin
                r = ((along / major) ** 2 + (across / minor) ** 2) ** 0.5
                if r >= 1:
                    continue
                t = min((1 - r) / max(softness, 1e-3), 1.0)
                v = t * t * (3 - 2 * t)
                if v > out[j, i]:
                    out[j, i] = v
