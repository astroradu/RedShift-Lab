from typing import Any

import numpy as np

from redshift_lab.measure.kernels import kernel

REACH = 11
ACROSS = 2 * REACH + 1
HALF = REACH + 1


@kernel
def smooth(
    noisy: Any, draft: Any, power: Any, near: Any, tables: Any, limit: float, out: Any, y0: int, y1: int
) -> None:
    channels, _, width = out.shape
    cosine, sine = tables[0], tables[1]
    one, two, half, zero = np.float32(1), np.float32(2), np.float32(0.5), np.float32(0)
    sharp = np.float32(limit / 16)
    area = np.float32(1 / ACROSS**2)
    steps = np.arange(-REACH, REACH + 1).astype(np.float32)
    times = np.full(HALF, two)
    times[0] = one
    weight = np.empty((ACROSS, ACROSS), np.float32)
    first = np.empty((ACROSS, ACROSS), np.float32)
    rows = np.empty((ACROSS, 4, HALF), np.float32)
    even, odd = np.empty((4, HALF), np.float32), np.empty((4, HALF), np.float32)
    for y in range(y0, y1):
        for x in range(width):
            for j in range(ACROSS):
                line = draft[0, y + j, x : x + ACROSS]
                for i in range(ACROSS):
                    first[j, i] = line[i]
            middle = first[REACH, REACH]
            down = across = zero
            for turn in range(2):
                s = sy = sx = syy = sxx = sxy = v = vy = vx = squares = zero
                for j in range(ACROSS):
                    dy = np.float32(j - REACH)
                    level = middle + down * dy
                    values, row_near, w_row = first[j], near[j], weight[j]
                    for i in range(ACROSS):
                        d = values[i] - level - across * steps[i]
                        w = max(one - d * d * sharp, zero)
                        w *= w
                        w *= w
                        w *= w
                        w *= w
                        w_row[i] = w * row_near[i]
                    r = rx = rxx = rv = rvx = zero
                    for i in range(ACROSS):
                        w, dx, above = w_row[i], steps[i], values[i] - middle
                        r += w
                        squares += w * w
                        rx += w * dx
                        rxx += w * dx * dx
                        rv += w * above
                        rvx += w * above * dx
                    s, sy, sx = s + r, sy + r * dy, sx + rx
                    syy, sxx, sxy = syy + r * dy * dy, sxx + rxx, sxy + rx * dy
                    v, vy, vx = v + rv, vy + rv * dy, vx + rvx
                my, mx = sy / s, sx / s
                yy, xx, xy = syy / s - my * my + half, sxx / s - mx * mx + half, sxy / s - mx * my
                inverse = one / (yy * xx - xy * xy)
                if turn == 0:
                    a, b = vy / s - v / s * my, vx / s - v / s * mx
                    down, across = (a * xx - b * xy) * inverse, (b * yy - a * xy) * inverse
            for c in range(channels):
                here, there = draft[c, y + REACH, x + REACH], noisy[c, y + REACH, x + REACH]
                v = vy = vx = u = uy = ux = zero
                for j in range(ACROSS):
                    dy = np.float32(j - REACH)
                    clean, line = draft[c, y + j, x : x + ACROSS], noisy[c, y + j, x : x + ACROSS]
                    w_row = weight[j]
                    rv = rvx = ru = rux = zero
                    for i in range(ACROSS):
                        g, n = w_row[i] * (clean[i] - here), w_row[i] * (line[i] - there)
                        rv += g
                        rvx += g * steps[i]
                        ru += n
                        rux += n * steps[i]
                    v, vy, vx = v + rv, vy + rv * dy, vx + rvx
                    u, uy, ux = u + ru, uy + ru * dy, ux + rux
                a, b = vy / s - v / s * my, vx / s - v / s * mx
                gy, gx = (a * xx - b * xy) * inverse, (b * yy - a * xy) * inverse
                a, b = uy / s - u / s * my, ux / s - u / s * mx
                ny, nx = (a * xx - b * xy) * inverse, (b * yy - a * xy) * inverse
                g0, n0 = here + v / s - gy * my - gx * mx, there + u / s - ny * my - nx * mx
                for j in range(ACROSS):
                    dy = np.float32(j - REACH)
                    clean, line = draft[c, y + j, x : x + ACROSS], noisy[c, y + j, x : x + ACROSS]
                    gr, nr = g0 + gy * dy, n0 + ny * dy
                    w = weight[j, REACH]
                    g, n = w * (clean[REACH] - gr), w * (line[REACH] - nr)
                    row = rows[j]
                    for f in range(HALF):
                        row[0, f], row[1, f], row[2, f], row[3, f] = g, zero, n, zero
                    for i in range(1, HALF):
                        dx = np.float32(i)
                        w, w2 = weight[j, REACH + i], weight[j, REACH - i]
                        a, b = w * (clean[REACH + i] - gr - gx * dx), w2 * (clean[REACH - i] - gr + gx * dx)
                        p, q = w * (line[REACH + i] - nr - nx * dx), w2 * (line[REACH - i] - nr + nx * dx)
                        g, h, n, m = a + b, b - a, p + q, q - p
                        for f in range(HALF):
                            row[0, f] += g * cosine[i, f]
                            row[1, f] += h * sine[i, f]
                            row[2, f] += n * cosine[i, f]
                            row[3, f] += m * sine[i, f]
                part = squares / np.float32(16) + np.float32(1e-20)
                total = zero
                for f2 in range(HALF):
                    for k in range(4):
                        for f in range(HALF):
                            even[k, f], odd[k, f] = rows[REACH, k, f], zero
                    for j in range(1, HALF):
                        cos, sin = cosine[f2, j], sine[f2, j]
                        below, above_ = rows[REACH + j], rows[REACH - j]
                        for k in range(4):
                            for f in range(HALF):
                                even[k, f] += cos * (below[k, f] + above_[k, f])
                                odd[k, f] += sin * (below[k, f] - above_[k, f])
                    for side in range(1 if f2 == 0 else 2):
                        sign = one if side == 0 else -one
                        noise = power[c, REACH + f2 if side == 0 else REACH - f2]
                        for f in range(HALF):
                            re, im = even[0, f] + sign * odd[1, f], even[1, f] - sign * odd[0, f]
                            strength = re * re + im * im
                            keep = strength / (strength + noise[f] * part)
                            keep *= keep
                            keep *= keep
                            keep *= keep
                            keep *= keep
                            total += times[f] * keep * (even[2, f] + sign * odd[3, f])
                out[c, y, x] = n0 + total * area
