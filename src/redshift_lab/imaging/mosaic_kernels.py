from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel


@kernel
def fill(src: Any, row: int, column: int, green: bool, out: Any, y0: int, y1: int) -> None:
    half, quarter = np.float32(0.5), np.float32(0.25)
    for y in range(y0, y1):
        up, own, down = src[y], src[y + 1], src[y + 2]
        same_row = (y + row) % 2 == 0
        for x in range(out.shape[1]):
            i = x + 1
            same_column = (x + column) % 2 == 0
            if same_row == same_column if green else same_row and same_column:
                out[y, x] = own[i]
            elif green:
                out[y, x] = quarter * (up[i] + down[i] + own[i - 1] + own[i + 1])
            elif same_row:
                out[y, x] = half * (own[i - 1] + own[i + 1])
            elif same_column:
                out[y, x] = half * (up[i] + down[i])
            else:
                out[y, x] = quarter * (up[i - 1] + up[i + 1] + down[i - 1] + down[i + 1])
