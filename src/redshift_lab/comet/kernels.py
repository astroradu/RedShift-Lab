from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel


@kernel
def centre(image: Any, x: float, y: float, sigma: float, rounds: int) -> Any:
    height, width = image.shape
    reach = int(3 * sigma) + 1
    strength = 0.0
    for _ in range(rounds):
        x0, x1 = max(int(x) - reach, 0), min(int(x) + reach + 1, width)
        y0, y1 = max(int(y) - reach, 0), min(int(y) + reach + 1, height)
        if x1 - x0 < reach or y1 - y0 < reach:
            return x, y, 0.0
        ring, squares, count = 0.0, 0.0, 0
        for j in range(y0, y1):
            for i in range(x0, x1):
                r = ((i + 0.5 - x) ** 2 + (j + 0.5 - y) ** 2) / sigma**2
                if 5.0 < r <= 9.0:
                    ring += image[j, i]
                    squares += float(image[j, i]) ** 2
                    count += 1
        if not count:
            return x, y, 0.0
        sky = ring / count
        spread = max(squares / count - sky**2, 1e-20) ** 0.5
        total = across = down = weights = 0.0
        for j in range(y0, y1):
            for i in range(x0, x1):
                dx, dy = i + 0.5 - x, j + 0.5 - y
                r = (dx**2 + dy**2) / sigma**2
                if r > 9.0:
                    continue
                w = np.exp(-r / 2)
                v = (image[j, i] - sky) * w
                total += v
                across += v * dx
                down += v * dy
                weights += w**2
        strength = total / (spread * weights**0.5)
        if total <= 0:
            return x, y, 0.0
        sx, sy = 2 * across / total, 2 * down / total
        length = (sx**2 + sy**2) ** 0.5
        if length > sigma:
            sx, sy = sx * sigma / length, sy * sigma / length
        x, y = x + sx, y + sy
        if length < 1e-3:
            break
    return x, y, strength


@kernel
def grow(image: Any, limit: float, seeds: Any, reach: Any, out: Any) -> None:
    height, width = image.shape
    stack = np.empty((height + width) * 64, np.int64)
    for s in range(len(seeds)):
        x0, y0 = int(seeds[s, 0]), int(seeds[s, 1])
        if not (0 <= x0 < width and 0 <= y0 < height):
            continue
        far = float(reach[s]) ** 2
        stack[0], n = y0 * width + x0, 1
        out[y0, x0] = 1
        while n:
            n -= 1
            y, x = divmod(stack[n], width)
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                j, i = y + dy, x + dx
                if not (0 <= j < height and 0 <= i < width) or out[j, i]:
                    continue
                if (j - y0) ** 2 + (i - x0) ** 2 > far or not image[j, i] > limit or n >= len(stack):
                    continue
                out[j, i] = 1
                stack[n] = j * width + i
                n += 1
