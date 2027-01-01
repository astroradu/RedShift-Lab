from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel

STAR = 4


@kernel
def photometry(
    plane: Any, missing: Any, places: Any, radius: float, out: Any, n0: int, n1: int
) -> None:
    height, width = plane.shape
    wide, inner, outer = 2 * radius, 2 * radius, 3 * radius
    reach = int(np.ceil(outer)) + 1
    ring = np.empty((2 * reach + 1) ** 2)
    for n in range(n0, n1):
        out[n] = np.nan
        x, y = places[n, 0] - 0.5, places[n, 1] - 0.5
        cx, cy = int(np.round(x)), int(np.round(y))
        if cx < reach or cy < reach or cx + reach >= width or cy + reach >= height:
            continue
        total = total_wide = area = area_wide = 0.0
        peak, count, whole = -np.inf, 0, True
        for j in range(cy - reach, cy + reach + 1):
            for i in range(cx - reach, cx + reach + 1):
                r = ((i - x) ** 2 + (j - y) ** 2) ** 0.5
                if r > outer:
                    continue
                value = float(plane[j, i])
                whole = whole and not missing[j, i]
                share = min(max(radius + 0.5 - r, 0.0), 1.0)
                if share > 0:
                    total += share * value
                    area += share
                    peak = max(peak, value)
                share = min(max(wide + 0.5 - r, 0.0), 1.0)
                total_wide += share * value
                area_wide += share
                if r > inner:
                    ring[count] = value
                    count += 1
        if not whole or count < 8:
            continue
        around = ring[:count]
        sky = np.median(around)
        spread = 1.4826 * np.median(np.abs(around - sky))
        out[n, 0] = total - area * sky
        out[n, 1] = total_wide - area_wide * sky
        out[n, 2] = spread * (area + 1.57 * area * area / count) ** 0.5
        out[n, 3] = peak


@kernel
def block_medians(plane: Any, missing: Any, size: int, out: Any, y0: int, y1: int) -> None:
    values = np.empty(size * size, np.float32)
    for y in range(y0, y1):
        for x in range(out.shape[1]):
            count = lost = 0
            for j in range(y * size, (y + 1) * size):
                for i in range(x * size, (x + 1) * size):
                    values[count] = plane[j, i]
                    count += 1
                    lost += missing[j, i]
            out[y, x] = np.nan if lost else np.median(values)
