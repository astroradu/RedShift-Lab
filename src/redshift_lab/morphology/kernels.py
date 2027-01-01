from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel


@kernel
def brightest(plane: Any, reaches: Any, sign: float, out: Any, y0: int, y1: int) -> None:
    height, width = plane.shape
    middle = len(reaches) // 2
    room = width + 2 * int(reaches.max())
    line = np.empty(room, np.float32)
    before, after = np.empty_like(line), np.empty_like(line)
    turn = np.float32(sign)
    nothing = np.float32(-np.inf)
    for y in range(y0, y1):
        best = out[y]
        best[:] = nothing
        for j in range(len(reaches)):
            row = y + j - middle
            if row < 0 or row >= height:
                continue
            reach = int(reaches[j])
            source = plane[row]
            if reach == 0:
                for x in range(width):
                    best[x] = max(best[x], turn * source[x])
                continue
            total, span = width + 2 * reach, 2 * reach + 1
            line[:total] = nothing
            for x in range(width):
                line[x + reach] = turn * source[x]
            for i in range(total):
                before[i] = line[i] if i % span == 0 else max(before[i - 1], line[i])
            for i in range(total - 1, -1, -1):
                last = i == total - 1 or (i + 1) % span == 0
                after[i] = line[i] if last else max(after[i + 1], line[i])
            for x in range(width):
                best[x] = max(best[x], after[x], before[x + 2 * reach])
        for x in range(width):
            best[x] *= turn
