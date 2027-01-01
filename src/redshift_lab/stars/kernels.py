from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel


@kernel
def _profile(a: float, b: float, c: float, exponent: float, rings: Any, dx: float, dy: float) -> float:
    out = (1 + a * dx * dx + 2 * b * dx * dy + c * dy * dy) ** -exponent
    r = (dx * dx + dy * dy) ** 0.5
    k = int(r)
    if k + 1 < len(rings):
        out += rings[k] + (r - k) * (rings[k + 1] - rings[k])
    return max(out, 0.0)


@kernel
def paint(out: Any, stars: Any, reach: Any, exponent: float, rings: Any, weights: Any, y0: int, y1: int) -> None:
    planes, _, width = out.shape
    for n in range(len(stars)):
        x, y, height, a, b, c = stars[n]
        far = reach[n]
        if height <= 0:
            continue
        for j in range(max(int(y - far), y0), min(int(y + far) + 2, y1)):
            dy = j + 0.5 - y
            for i in range(max(int(x - far), 0), min(int(x + far) + 2, width)):
                dx = i + 0.5 - x
                r = (dx * dx + dy * dy) ** 0.5
                if r >= far:
                    continue
                v = height * _profile(a, b, c, exponent, rings, dx, dy)
                v *= min((far - r) / (0.3 * far), 1.0)
                for k in range(planes):
                    out[k, j, i] += v * weights[n, k]


@kernel
def heights(
    plane: Any, model: Any, usable: Any, stars: Any, reach: Any, exponent: float, rings: Any, out: Any,
    n0: int, n1: int,
) -> None:
    height, width = plane.shape
    for n in range(n0, n1):
        x, y, before, a, b, c = stars[n]
        far = reach[n]
        count, sp, sq, spp, spq = 0, 0.0, 0.0, 0.0, 0.0
        for j in range(max(int(y - far), 0), min(int(y + far) + 1, height)):
            dy = j + 0.5 - y
            for i in range(max(int(x - far), 0), min(int(x + far) + 1, width)):
                dx = i + 0.5 - x
                if dx * dx + dy * dy > far * far or not usable[j, i]:
                    continue
                p = _profile(a, b, c, exponent, rings, dx, dy)
                q = plane[j, i] - model[j, i] + before * p
                count, sp, sq, spp, spq = count + 1, sp + p, sq + q, spp + p * p, spq + p * q
        spread = count * spp - sp * sp
        if count > 6 and spread > 1e-12:
            out[n, 0] = max((count * spq - sp * sq) / spread, 0.0)
            out[n, 1] = (count / spread) ** 0.5
        else:
            out[n, 0], out[n, 1] = before, np.inf
