from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel


@kernel
def convolve(src: Any, taps: Any, out: Any, y0: int, y1: int) -> None:
    height, width = src.shape
    size = taps.shape[1]
    r = size // 2
    line = np.empty(width + 2 * r, np.float32)
    for y in range(y0, y1):
        total = np.zeros(width, np.float32)
        v = np.float32(2 * (y + 0.5) / height - 1)
        for j in range(size):
            row = src[min(max(y + j - r, 0), height - 1)]
            line[r : r + width] = row
            line[:r] = row[0]
            line[r + width :] = row[-1]
            for i in range(size):
                still = taps[0, j, i] + v * taps[2, j, i]
                turn = taps[1, j, i] * np.float32(2 / width)
                start = still - taps[1, j, i]
                part = line[i : i + width]
                for x in range(width):
                    total[x] += (start + turn * (np.float32(x) + np.float32(0.5))) * part[x]
        out[y] = total


@kernel
def discs(plane: Any, places: Any, limit: float, most: int, out: Any, n0: int, n1: int) -> None:
    height, width = plane.shape
    ring = np.empty(16 * most + 16, np.float32)
    for n in range(n0, n1):
        cx, cy = int(places[n, 0]), int(places[n, 1])
        out[n] = 0
        if not (0 <= cx < width and 0 <= cy < height):
            continue
        levels = np.full(most + 1, np.nan)
        for r in range(most + 1):
            count = 0
            for k in range(max(8 * r, 1)):
                angle = 2 * np.pi * k / max(8 * r, 1)
                x, y = int(np.round(cx + r * np.cos(angle))), int(np.round(cy + r * np.sin(angle)))
                if 0 <= x < width and 0 <= y < height:
                    ring[count] = plane[y, x]
                    count += 1
            if count:
                levels[r] = np.median(ring[:count])
        for r in range(most):
            around = levels[min(2 * r + 4, most)]
            if not levels[r] - around > limit:
                out[n] = r
                break
        else:
            out[n] = most


@kernel
def paint(places: Any, radii: Any, out: Any, y0: int, y1: int) -> None:
    width = out.shape[1]
    for n in range(len(places)):
        r = radii[n]
        if r <= 0:
            continue
        x, y = places[n, 0] - 0.5, places[n, 1] - 0.5
        for j in range(max(int(y - r - 2), y0), min(int(y + r + 3), y1)):
            for i in range(max(int(x - r - 2), 0), min(int(x + r + 3), width)):
                t = min(max((r + 2 - np.hypot(i - x, j - y)) / 2, 0.0), 1.0)
                out[j, i] = max(out[j, i], np.float32(t * t * (3 - 2 * t)))


@kernel
def leftover(result: Any, smooth: Any, places: Any, radii: Any, out: Any, n0: int, n1: int) -> None:
    height, width = result.shape
    for n in range(n0, n1):
        r = radii[n]
        x, y = places[n, 0] - 0.5, places[n, 1] - 0.5
        total, count = 0.0, 0
        for j in range(max(int(y - r), 0), min(int(y + r + 1), height)):
            for i in range(max(int(x - r), 0), min(int(x + r + 1), width)):
                if (i - x) ** 2 + (j - y) ** 2 <= r * r:
                    d = result[j, i] - smooth[j, i]
                    total += d * d
                    count += 1
        out[n] = (total / count) ** 0.5 if count else 0.0


@kernel
def mark_stars(plane: Any, bright: float, most: float, steps: int, out: Any) -> None:
    height, width = plane.shape
    seen = np.zeros((height, width), np.int32)
    done = np.zeros((height, width), np.bool_)
    places = np.empty(height * width, np.int64)
    patch = 0
    for start in range(height * width):
        if done[start // width, start % width] or not plane[start // width, start % width] >= bright:
            continue
        patch += 1
        places[0] = start
        seen[start // width, start % width] = patch
        first, size = 0, 1
        while first < size:
            y, x = places[first] // width, places[first] % width
            done[y, x] = True
            first += 1
            for j in range(max(y - 1, 0), min(y + 2, height)):
                for i in range(max(x - 1, 0), min(x + 2, width)):
                    if seen[j, i] != patch and plane[j, i] >= bright:
                        seen[j, i] = patch
                        places[size] = j * width + i
                        size += 1
        first, last = 0, size
        for step in range(steps):
            end = last
            for n in range(first, last):
                y, x = places[n] // width, places[n] % width
                for j in range(max(y - 1, 0), min(y + 2, height)):
                    for i in range(max(x - 1, 0), min(x + 2, width)):
                        if seen[j, i] != patch and (step % 2 or j == y or i == x):
                            seen[j, i] = patch
                            places[end] = j * width + i
                            end += 1
            first, last = last, end
        around = np.empty(last - first, np.float32)
        for n in range(first, last):
            around[n - first] = plane[places[n] // width, places[n] % width]
        if around.size and np.median(around) < most:
            for n in range(size):
                out[places[n] // width, places[n] % width] = 1
