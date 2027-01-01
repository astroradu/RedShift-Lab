from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel

_CORE, _HALO = 0.6, 1.8
_WHOLE = 2.5
_HOT = 8.0
_ALONE = 0.1


@kernel
def light_of(image: Any, stars: Any, out: Any, n0: int, n1: int) -> None:
    height, width = image.shape
    for n in range(n0, n1):
        out[n] = np.nan
        sx, sy, fwhm, sky = stars[n, 0] - 0.5, stars[n, 1] - 0.5, stars[n, 2], stars[n, 3]
        reach = int(np.ceil(_WHOLE * fwhm))
        cx, cy = round(sx), round(sy)
        if cx < reach or cy < reach or cx + reach >= width or cy + reach >= height:
            continue
        light = spread = halo = right = down = 0.0
        for y in range(cy - reach, cy + reach + 1):
            for x in range(cx - reach, cx + reach + 1):
                dx, dy = x - sx, y - sy
                r = np.hypot(dx, dy) / fwhm
                if r > _WHOLE:
                    continue
                value = image[y, x] - sky
                light += value
                spread += value * r * fwhm
                if _CORE <= r <= _HALO:
                    halo += value
                    right += value * dx
                    down += value * dy
        if light > 0 and halo > 0 and spread > 0:
            out[n, 0], out[n, 1], out[n, 2] = 2 * spread / light, right / halo, down / halo


@kernel
def label(on: Any, labels: Any) -> int:
    height, width = on.shape
    stack = np.empty((height * width, 2), np.int32)
    count = 0
    for y0 in range(height):
        for x0 in range(width):
            if not on[y0, x0] or labels[y0, x0]:
                continue
            count += 1
            labels[y0, x0] = count
            stack[0] = y0, x0
            size = 1
            while size:
                size -= 1
                y, x = stack[size]
                for j, i in ((y - 1, x + 0), (y + 1, x + 0), (y + 0, x - 1), (y + 0, x + 1)):
                    if 0 <= j < height and 0 <= i < width and on[j, i] and not labels[j, i]:
                        labels[j, i] = count
                        stack[size] = j, i
                        size += 1
    return count


@kernel
def cool(image: Any, sky: Any, deviation: Any, out: Any, y0: int, y1: int) -> None:
    height, width = image.shape
    for y in range(y0, y1):
        out[y] = image[y]
        if y < 2 or y >= height - 2:
            continue
        for x in range(2, width - 2):
            level = sky[y % 2, x % 2]
            light = image[y, x] - level
            if light < _HOT * deviation[y % 2, x % 2]:
                continue
            row, column = sky[y % 2, 1 - x % 2], sky[1 - y % 2, x % 2]
            beside = image[y, x - 1] + image[y, x + 1] - 2 * row
            beside += image[y - 1, x] + image[y + 1, x] - 2 * column
            same = image[y, x - 2] + image[y, x + 2] + image[y - 2, x] + image[y + 2, x] - 4 * level
            if beside < 4 * _ALONE * light and same < 4 * _ALONE * light:
                out[y, x] = level + same / 4
