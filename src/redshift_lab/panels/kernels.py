from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel


@kernel
def edge_distance(missing: Any, out: Any) -> None:
    height, width = missing.shape
    a, b = np.float32(0.9619), np.float32(1.3604)
    for y in range(height):
        for x in range(width):
            if missing[y, x]:
                out[y, x] = 0
                continue
            best = np.float32(min(x, y) + 1)
            best = min(best, np.float32(width - x))
            if x:
                best = min(best, out[y, x - 1] + a)
            if y:
                best = min(best, out[y - 1, x] + a)
                if x:
                    best = min(best, out[y - 1, x - 1] + b)
                if x + 1 < width:
                    best = min(best, out[y - 1, x + 1] + b)
            out[y, x] = best
    for y in range(height - 1, -1, -1):
        for x in range(width - 1, -1, -1):
            best = min(out[y, x], np.float32(height - y))
            if x + 1 < width:
                best = min(best, out[y, x + 1] + a)
            if y + 1 < height:
                best = min(best, out[y + 1, x] + a)
                if x:
                    best = min(best, out[y + 1, x - 1] + b)
                if x + 1 < width:
                    best = min(best, out[y + 1, x + 1] + b)
            out[y, x] = best


@kernel
def add(
    panel: Any, edge: Any, trim: float, power: float, quality: float, gain: float, surface: Any, step: float,
    total: Any, weight: Any, top: int, left: int, y0: int, y1: int,
) -> None:
    for y in range(y0, y1):
        v = (y + 0.5) / step
        j = min(int(v), surface.shape[0] - 2)
        v -= j
        for x in range(panel.shape[1]):
            away = edge[y, x] - trim
            value = panel[y, x]
            if away <= 0 or not np.isfinite(value):
                continue
            u = (x + 0.5) / step
            i = min(int(u), surface.shape[1] - 2)
            u -= i
            under = (1 - v) * ((1 - u) * surface[j, i] + u * surface[j, i + 1]) + v * (
                (1 - u) * surface[j + 1, i] + u * surface[j + 1, i + 1]
            )
            w = quality * away**power
            total[top + y, left + x] += w * (gain * value - under)
            weight[top + y, left + x] += w
