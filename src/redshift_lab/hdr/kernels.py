from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel


@kernel
def reduce(src: Any, out: Any, y0: int, y1: int) -> None:
    height, width = src.shape
    a, b, c = np.float32(0.0625), np.float32(0.25), np.float32(0.375)
    line = np.empty(width, np.float32)
    for y in range(y0, y1):
        m = 2 * y
        r = [min(max(m + k, 0), height - 1) for k in (-2, -1, 0, 1, 2)]
        s0, s1, s2, s3, s4 = src[r[0]], src[r[1]], src[r[2]], src[r[3]], src[r[4]]
        for x in range(width):
            line[x] = a * (s0[x] + s4[x]) + b * (s1[x] + s3[x]) + c * s2[x]
        for x in range(out.shape[1]):
            n = 2 * x
            out[y, x] = (
                a * (line[max(n - 2, 0)] + line[min(n + 2, width - 1)])
                + b * (line[max(n - 1, 0)] + line[min(n + 1, width - 1)])
                + c * line[n]
            )


@kernel
def _enlarged(small: Any, y: int, line: Any, out: Any) -> None:
    rows, columns = small.shape
    m = y // 2
    if y % 2:
        p, q = small[m], small[min(m + 1, rows - 1)]
        for x in range(columns):
            line[x] = np.float32(0.5) * (p[x] + q[x])
    else:
        o, p, q = small[max(m - 1, 0)], small[m], small[min(m + 1, rows - 1)]
        for x in range(columns):
            line[x] = np.float32(0.125) * (o[x] + q[x]) + np.float32(0.75) * p[x]
    for x in range(out.size):
        n = x // 2
        if x % 2:
            out[x] = np.float32(0.5) * (line[n] + line[min(n + 1, columns - 1)])
        else:
            out[x] = np.float32(0.125) * (line[max(n - 1, 0)] + line[min(n + 1, columns - 1)]) + np.float32(0.75) * line[n]


@kernel
def add_enlarged(small: Any, fine: Any, y0: int, y1: int) -> None:
    line, row = np.empty(small.shape[1], np.float32), np.empty(fine.shape[1], np.float32)
    for y in range(y0, y1):
        _enlarged(small, y, line, row)
        for x in range(row.size):
            fine[y, x] += row[x]


@kernel
def remap(
    light: Any, middle: float, reach: float, detail: float, large: float, noise: float, out: Any, y0: int, y1: int
) -> None:
    for y in range(y0, y1):
        for x in range(light.shape[1]):
            d = light[y, x] - middle
            size = abs(d)
            if size >= reach:
                new = reach + large * (size - reach)
            elif detail == 1 or size == 0:
                new = size
            else:
                raised = reach * (size / reach) ** detail
                t = min(max(size / noise - 1, 0.0), 1.0) if noise > 0 else 1.0
                t = t * t * (3 - 2 * t)
                new = t * raised + (1 - t) * size
            out[y, x] = middle + (new if d >= 0 else -new)


@kernel
def add_share(
    fine: Any, small: Any, guide: Any, first: float, step: float, index: int, last: int, out: Any, y0: int, y1: int
) -> None:
    line, row = np.empty(small.shape[1], np.float32), np.empty(fine.shape[1], np.float32)
    for y in range(y0, y1):
        _enlarged(small, y, line, row)
        for x in range(fine.shape[1]):
            at = min(max((guide[y, x] - first) / step, 0.0), float(last))
            share = 1 - abs(at - index)
            if share > 0:
                out[y, x] += np.float32(share) * (fine[y, x] - row[x])


@kernel
def highest(src: Any, radius: int, out: Any, y0: int, y1: int) -> None:
    height, width = src.shape
    line = np.empty(width, np.float32)
    for y in range(y0, y1):
        line[:] = src[y]
        for j in range(max(y - radius, 0), min(y + radius + 1, height)):
            for x in range(width):
                line[x] = max(line[x], src[j, x])
        for x in range(width):
            top = line[x]
            for i in range(max(x - radius, 0), min(x + radius + 1, width)):
                top = max(top, line[i])
            out[y, x] = top
