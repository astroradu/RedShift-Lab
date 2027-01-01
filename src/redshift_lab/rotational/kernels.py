from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel


@kernel
def _taps(t: float, out: Any) -> None:
    out[0] = ((-0.5 * t + 1) * t - 0.5) * t
    out[1] = (1.5 * t - 2.5) * t * t + 1
    out[2] = ((-1.5 * t + 2) * t + 0.5) * t
    out[3] = (0.5 * t - 0.5) * t * t


@kernel
def differences(
    pixels: Any, missing: Any, x: float, y: float, cos: float, sin: float, radial: float,
    left: int, top: int, out: Any, row0: int, row1: int,
) -> None:
    channels, height, width = pixels.shape
    across, down = np.empty(4), np.empty(4)
    sums = np.empty(channels)
    for j in range(row0, row1):
        for i in range(out.shape[2]):
            dx, dy = left + i + 0.5 - x, top + j + 0.5 - y
            if radial > 0:
                r = (dx * dx + dy * dy) ** 0.5
                share = (r - radial) / r if r > radial else 0.0
                dx, dy = dx * share, dy * share
            sums[:] = 0
            whole = not (missing.size and missing[top + j, left + i])
            for side in (-1.0, 1.0):
                px = x + cos * dx - side * sin * dy - 0.5
                py = y + side * sin * dx + cos * dy - 0.5
                if not (whole and 0 <= px <= width - 1 and 0 <= py <= height - 1):
                    whole = False
                    break
                column, row = int(px), int(py)
                _taps(px - column, across)
                _taps(py - row, down)
                for b in range(4):
                    v = min(max(row + b - 1, 0), height - 1)
                    for a in range(4):
                        u = min(max(column + a - 1, 0), width - 1)
                        weight = down[b] * across[a]
                        if missing.size and missing[v, u]:
                            whole = False
                        for c in range(channels):
                            sums[c] += weight * pixels[c, v, u]
            for c in range(channels):
                out[c, j, i] = 2 * pixels[c, top + j, left + i] - sums[c] if whole else 0
