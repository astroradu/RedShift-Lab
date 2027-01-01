from collections.abc import Callable
from typing import Any, cast

import numpy as np
from numba import njit

BORDER = 6
STAR_FIELDS = 9
PSF_FIELDS = 12

_MOFFAT = 4
_HALF = 2 * (2 ** (1 / _MOFFAT) - 1) ** 0.5
_MOST = (20 ** (1 / (_MOFFAT - 1)) - 1) ** 0.5
PROFILE_NORM = (np.pi / (2 * _MOFFAT - 1)) ** 0.5 / _HALF
_STEPS = 40
_BATCH = 128
_WORK = 11
PSF_RADIUS = 3.5
PSF_LARGEST = 60
_TRUSTED = 0.8
_SOFTEST, _HARDEST = 1.2, 20.0


def kernel[F: Callable[..., Any]](function: F) -> F:
    compiled: Any = njit(nogil=True, cache=True, fastmath={"contract", "reassoc", "nsz"})(function)
    return cast(F, compiled)


@kernel
def _blur(r0: Any, r1: Any, r2: Any, r3: Any, r4: Any, gap: int, line: Any, out: Any) -> None:
    width = r2.size
    a, b, c = np.float32(0.0625), np.float32(0.25), np.float32(0.375)
    edge = 2 * gap
    for x in range(width):
        line[x] = a * (r0[x] + r4[x]) + b * (r1[x] + r3[x]) + c * r2[x]
    count = max(width - 2 * edge, 0)
    l0, l1, l2 = line[:count], line[gap : gap + count], line[edge : edge + count]
    l3, l4 = line[3 * gap : 3 * gap + count], line[2 * edge : 2 * edge + count]
    inner = out[edge : edge + count]
    for x in range(count):
        inner[x] = a * (l0[x] + l4[x]) + b * (l1[x] + l3[x]) + c * l2[x]
    last = width - 1
    for x in range(edge):
        for i in (x, last - x):
            out[i] = (
                a * (line[abs(i - 2 * gap)] + line[last - abs(last - i - 2 * gap)])
                + b * (line[abs(i - gap)] + line[last - abs(last - i - gap)])
                + c * line[i]
            )


@kernel
def smooth(src: Any, dst: Any, gap: int, y0: int, y1: int) -> None:
    height, width = src.shape
    line = np.empty(width, np.float32)
    last = height - 1
    for y in range(y0, y1):
        r0, r1 = src[abs(y - 2 * gap)], src[abs(y - gap)]
        r3, r4 = src[last - abs(last - y - gap)], src[last - abs(last - y - 2 * gap)]
        _blur(r0, r1, src[y], r3, r4, gap, line, dst[y])


@kernel
def split_layers(
    grey: Any, usual: float, fine: Any, coarse: Any, detail: Any, y0: int, y1: int
) -> None:
    height, width = grey.shape
    count, last = 3, height - 1
    fill = np.float32(usual)
    line = np.empty(width, np.float32)
    sizes = [4 * (1 << j) + 1 for j in range(count)]
    kept = [np.empty((size, width), np.float32) for size in sizes]
    beyond = np.zeros(count + 1, np.int64)
    for j in range(count - 1, -1, -1):
        beyond[j] = beyond[j + 1] + 2 * (1 << j)

    for y in range(y0 - 2 * beyond[0], y1):
        for j in range(count + 1):
            r = y + beyond[j]
            if not max(y0 - beyond[j], 0) <= r <= last:
                continue
            if j == 0:
                v, out = grey[r], kept[0][r % sizes[0]]
                for x in range(width):
                    out[x] = fill if v[x] <= 0 else v[x]
                continue
            gap, src, size = 1 << (j - 1), kept[j - 1], sizes[j - 1]
            r0, r1 = src[abs(r - 2 * gap) % size], src[abs(r - gap) % size]
            r3 = src[(last - abs(last - r - gap)) % size]
            r4 = src[(last - abs(last - r - 2 * gap)) % size]
            out = coarse[r] if j == count else kept[j][r % sizes[j]]
            _blur(r0, r1, src[r % size], r3, r4, gap, line, out)
            if j == 1 and y0 <= r < y1:
                fine[r] = out
                v, d = grey[r], detail[r]
                for x in range(width):
                    d[x] = np.float32(np.nan) if v[x] <= 0 else v[x] - out[x]


@kernel
def with_surroundings(detail: Any, step: int, found: Any, n0: int, n1: int) -> None:
    height, width = detail.shape
    for n in range(n0, n1):
        y = n * step
        top, bottom = max(y - 2, 0), min(y + 3, height)
        for m in range(found.shape[1]):
            x = m * step
            own = detail[y, x]
            found[n, m, 0] = abs(own)
            total, count = 0.0, 0
            for j in range(top, bottom):
                for i in range(max(x - 2, 0), min(x + 3, width)):
                    v = detail[j, i]
                    if v == v and (i != x or j != y):
                        total += v * v
                        count += 1
            found[n, m, 1] = total / count if count else np.nan


@kernel
def find_peaks(fine: Any, coarse: Any, limit: float, y0: int, y1: int) -> Any:
    height, width = fine.shape
    found = []
    k = np.float32(limit)
    for y in range(max(y0, BORDER), min(y1, height - BORDER)):
        f, c = fine[y], coarse[y]
        for x in range(BORDER, width - BORDER):
            v = f[x] - c[x]
            if v <= k:
                continue
            highest = True
            for j in range(-2, 3):
                fj, cj = fine[y + j], coarse[y + j]
                for i in range(-2, 3):
                    w = fj[x + i] - cj[x + i]
                    if w > v or (w == v and (j > 0 or (j == 0 and i > 0))):
                        highest = False
                        break
                if not highest:
                    break
            if highest:
                found.append((x, y))
    out = np.empty((len(found), 2), np.int32)
    for n in range(len(found)):
        out[n, 0], out[n, 1] = found[n]
    return out


@kernel
def _solve(matrix: Any, right: Any, damping: float, step: Any) -> bool:
    n = right.size
    low = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = matrix[i, j] * (1 + damping if i == j else 1.0)
            for m in range(j):
                s -= low[i, m] * low[j, m]
            if i == j:
                if not s > 0:
                    return False
                low[i, i] = s**0.5
            else:
                low[i, j] = s / low[j, j]
    for i in range(n):
        s = right[i]
        for m in range(i):
            s -= low[i, m] * step[m]
        step[i] = s / low[i, i]
    for i in range(n - 1, -1, -1):
        s = step[i]
        for m in range(i + 1, n):
            s -= low[m, i] * step[m]
        step[i] = s / low[i, i]
    return True


@kernel
def _listed(box: Any, use: Any) -> Any:
    pixels = np.empty((3, box.size))
    n = 0
    for y in range(box.shape[0]):
        for x in range(box.shape[1]):
            if use[y, x]:
                pixels[0, n], pixels[1, n], pixels[2, n] = x, y, box[y, x]
                n += 1
    return pixels[:, :n]


@kernel
def _log(values: Any, out: Any, bits: Any) -> None:
    numbers = values.view(np.int64)
    n = values.size
    power = np.empty(n)
    powers = power.view(np.int64)
    for i in range(n):
        powers[i] = (numbers[i] >> 52) | 0x4330000000000000
        bits[i] = (numbers[i] & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000
    for i in range(n):
        large = out[i] > 1.4142135623730951
        f = (out[i] * 0.5 if large else out[i]) - 1
        k = power[i] - 4503599627371519.0 + (1.0 if large else 0.0)
        s = f / (2 + f)
        z = s * s
        r = z * (0.6666666666666735130 + z * (0.3999999999940941908 + z * (0.2857142874366239149
            + z * (0.2222219843214978396 + z * (0.1818357216161805012 + z * (0.1531383769920937332
            + z * 0.1479819860511658591))))))
        half = 0.5 * f * f
        out[i] = k * 0.6931471805599453 + (f - (half - s * (half + r)))


@kernel
def _exp(values: Any, out: Any, bits: Any) -> None:
    n = values.size
    power = np.empty(n)
    powers = power.view(np.int64)
    for i in range(n):
        k = np.floor(values[i] * 1.4426950408889634 + 0.5)
        r = values[i] - k * 0.6931471805599453
        power[i] = k + 4503599627371519.0
        total = 1 / 6227020800
        for d in (479001600, 39916800, 3628800, 362880, 40320, 5040, 720, 120, 24, 6, 2, 1, 1):
            total = total * r + 1 / d
        out[i] = total
    for i in range(n):
        powers[i] <<= 52
    for i in range(n):
        out[i] *= power[i]


@kernel
def _normal(pixels: Any, p: Any, matrix: Any, right: Any, work: Any) -> float:
    size = right.size
    matrix[:] = 0
    right[:] = 0
    exponent = p[7] if p.size > 7 else float(_MOFFAT)
    background, amplitude, px, py, a, b, c = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
    error = 0.0
    for first in range(0, pixels.shape[1], _BATCH):
        xs, ys = pixels[0, first : first + _BATCH], pixels[1, first : first + _BATCH]
        values = pixels[2, first : first + _BATCH]
        n = xs.size
        g1, g2, g3, g4 = work[1, :n], work[2, :n], work[3, :n], work[4, :n]
        g5, g6, g7, away = work[5, :n], work[6, :n], work[7, :n], work[8, :n]
        us, log = work[9, :n], work[10, :n]
        for i in range(n):
            dx, dy = xs[i] - px, ys[i] - py
            us[i] = 1 / (1 + a * dx * dx + 2 * b * dx * dy + c * dy * dy)
        if p.size > 7:
            _log(us, log, log.view(np.int64))
            for i in range(n):
                g7[i] = exponent * log[i]
            _exp(g7, g1, g1.view(np.int64))
            for i in range(n):
                g7[i] = amplitude * g1[i] * log[i]
        else:
            for i in range(n):
                g1[i] = (us[i] * us[i]) * (us[i] * us[i])
        for i in range(n):
            dx, dy = xs[i] - px, ys[i] - py
            k = exponent * amplitude * g1[i] * us[i]
            away[i] = values[i] - background - amplitude * g1[i]
            g2[i] = 2 * k * (a * dx + b * dy)
            g3[i] = 2 * k * (b * dx + c * dy)
            g4[i] = -k * dx * dx
            g5[i] = -2 * k * dx * dy
            g6[i] = -k * dy * dy
        work[0, :n] = 1
        s = 0.0
        for i in range(n):
            s += away[i] * away[i]
        error += s
        for m in range(size):
            row = work[m, :n]
            s = 0.0
            for i in range(n):
                s += row[i] * away[i]
            right[m] += s
            for j in range(m + 1):
                other = work[j, :n]
                s = 0.0
                for i in range(n):
                    s += row[i] * other[i]
                matrix[m, j] += s
    return error


@kernel
def _angle(p: Any) -> float:
    return float(0.5 * np.arctan2(-2 * p[5], p[6] - p[4]))


@kernel
def fit_stars(image: Any, peaks: Any, radius: int, fwhm: float, out: Any, n0: int, n1: int) -> None:
    height, width = image.shape
    matrix, trial_matrix = np.empty((7, 7)), np.empty((7, 7))
    right, trial_right = np.empty(7), np.empty(7)
    p, step = np.empty(7), np.empty(7)
    work = np.empty((_WORK, _BATCH))
    for n in range(n0, n1):
        out[n] = 0
        px, py = peaks[n]
        x0, x1 = max(px - radius, 0), min(px + radius + 1, width)
        y0, y1 = max(py - radius, 0), min(py + radius + 1, height)
        box = image[y0:y1, x0:x1].astype(np.float64)
        if (box <= 0).any():
            continue
        p[0] = np.median(box)
        p[1] = image[py, px] - p[0]
        if p[1] <= 0:
            continue
        p[2], p[3] = px - x0, py - y0
        p[4] = p[6] = (_HALF / fwhm) ** 2
        p[5] = 0
        pixels = _listed(box, box > 0)
        error = _normal(pixels, p, matrix, right, work)
        damping = 1e-3
        converged = False
        for _ in range(_STEPS):
            if not _solve(matrix, right, damping, step):
                break
            trial = p + step
            valid = trial[4] > 0 and trial[6] > 0 and trial[4] * trial[6] > trial[5] ** 2
            trial_error = _normal(pixels, trial, trial_matrix, trial_right, work) if valid else np.inf
            if trial_error < error:
                converged = error - trial_error < 1e-6 * error
                p[:], error = trial, trial_error
                matrix[:], right[:] = trial_matrix, trial_right
                damping *= 0.1
                if converged:
                    break
            else:
                damping *= 10
                if damping > 1e8:
                    converged = True
                    break
        if not converged or p[1] <= 0:
            continue
        x, y = p[2] + x0, p[3] + y0
        if (x - px) ** 2 + (y - py) ** 2 > (0.5 * fwhm + 1) ** 2:
            continue

        middle, spread = (p[4] + p[6]) / 2, np.hypot((p[4] - p[6]) / 2, p[5])
        if middle - spread <= 0:
            continue
        major, minor = (middle - spread) ** -0.5, (middle + spread) ** -0.5

        inside, expected, shape = 0.0, 0.0, 0.0
        for j in range(box.shape[0]):
            for i in range(box.shape[1]):
                dx, dy = i - p[2], j - p[3]
                r = p[4] * dx * dx + 2 * p[5] * dx * dy + p[6] * dy * dy
                z = (1 + r) ** -_MOFFAT
                shape += z * z
                to_edge = np.hypot(dx, dy) * (_MOST / r**0.5 - 1) if r > 0 else 1.0
                share = min(max(to_edge + 0.5, 0.0), 1.0)
                inside += share * (box[j, i] - p[0])
                expected += share * z
        if not expected > 0:
            continue
        noise = (error / (box.size - 7)) ** 0.5
        out[n, 0], out[n, 1] = x + 0.5, y + 0.5
        out[n, 2], out[n, 3] = _HALF * major, _HALF * minor
        out[n, 4] = p[1]
        out[n, 5] = p[1] * shape**0.5 / noise if noise > 0 else np.inf
        out[n, 6] = inside / expected * np.pi * major * minor / (_MOFFAT - 1)
        out[n, 7] = image[py, px]
        out[n, 8] = _angle(p)


@kernel
def _refine(box: Any, use: Any, p: Any, size: int) -> float:
    matrix, trial_matrix = np.empty((size, size)), np.empty((size, size))
    right, trial_right, step = np.empty(size), np.empty(size), np.empty(size)
    trial, work = p.copy(), np.empty((_WORK, _BATCH))
    pixels = _listed(box, use)
    error = _normal(pixels, p, matrix, right, work)
    damping = 1e-3
    for _ in range(_STEPS):
        if not _solve(matrix, right, damping, step):
            return -1.0
        trial[:size] = p[:size] + step
        valid = trial[4] > 0 and trial[6] > 0 and trial[4] * trial[6] > trial[5] ** 2
        valid = valid and _SOFTEST <= trial[7] <= _HARDEST
        trial_error = _normal(pixels, trial, trial_matrix, trial_right, work) if valid else np.inf
        if trial_error < error:
            converged = error - trial_error < 1e-6 * error
            p[:], error = trial, trial_error
            matrix[:], right[:] = trial_matrix, trial_right
            damping *= 0.1
            if converged:
                return error
        else:
            damping *= 10
            if damping > 1e8:
                return error
    return -1.0


@kernel
def fit_psf(
    image: Any, stars: Any, white: float, typical: float, least: float, out: Any, n0: int, n1: int
) -> None:
    height, width = image.shape
    p = np.empty(8)
    for n in range(n0, n1):
        out[n] = 0
        sx, sy, first_major, first_minor = stars[n, 0] - 0.5, stars[n, 1] - 0.5, stars[n, 2], stars[n, 3]
        radius = min(max(int(np.ceil(PSF_RADIUS * first_major)), 5), PSF_LARGEST)
        cx, cy = round(sx), round(sy)
        x0, x1 = max(cx - radius, 0), min(cx + radius + 1, width)
        y0, y1 = max(cy - radius, 0), min(cy + radius + 1, height)
        box = image[y0:y1, x0:x1].astype(np.float64)
        use = (box > 0) & (box < _TRUSTED * white)
        clipped = box >= _TRUSTED * white

        for m in range(len(stars)):
            mx, my = stars[m, 0] - 0.5 - x0, stars[m, 1] - 0.5 - y0
            reach = 3 * stars[m, 2]
            if m == n or not (-reach < mx < x1 - x0 + reach and -reach < my < y1 - y0 + reach):
                continue
            c, s = np.cos(stars[m, 8]), np.sin(stars[m, 8])
            major, minor = (_HALF / stars[m, 2]) ** 2, (_HALF / stars[m, 3]) ** 2
            for y in range(box.shape[0]):
                for x in range(box.shape[1]):
                    dx, dy = x - mx, y - my
                    along, across = dx * c + dy * s, dy * c - dx * s
                    r = major * along * along + minor * across * across
                    box[y, x] -= stars[m, 4] * (1 + r) ** -_MOFFAT
                    if clipped[y, x] and r < 1:
                        clipped[y, x] = False

        c, s = np.cos(stars[n, 8]), np.sin(stars[n, 8])
        half = 4 * (2 ** (1 / typical) - 1)
        major, minor = half / first_major**2, half / first_minor**2
        size = 8 if stars[n, 5] >= least and not clipped.any() else 7
        if use.sum() < 2 * size:
            continue
        start = np.array([
            np.median(box.ravel()[use.ravel()]), stars[n, 4], sx - x0, sy - y0,
            major * c * c + minor * s * s, (major - minor) * c * s,
            major * s * s + minor * c * c, typical,
        ])
        p[:] = start
        error = _refine(box, use, p, size)
        if error < 0 and size == 8:
            size = 7
            p[:] = start
            error = _refine(box, use, p, size)
        away = (p[2] + x0 - sx) ** 2 + (p[3] + y0 - sy) ** 2
        if error < 0 or p[1] <= 0 or away > (0.5 * first_major + 1) ** 2:
            continue
        middle, spread = (p[4] + p[6]) / 2, np.hypot((p[4] - p[6]) / 2, p[5])
        if middle - spread <= 0:
            continue
        major, minor = (middle - spread) ** -0.5, (middle + spread) ** -0.5

        shape = 0.0
        saturated = False
        for y in range(box.shape[0]):
            for x in range(box.shape[1]):
                dx, dy = x - p[2], y - p[3]
                z = (1 + p[4] * dx * dx + 2 * p[5] * dx * dy + p[6] * dy * dy) ** -p[7]
                if use[y, x]:
                    shape += z * z
                elif clipped[y, x] and p[0] + p[1] * z > 1.02 * white:
                    saturated = True
        residual = (error / (use.sum() - size)) ** 0.5
        if not residual > 0:
            continue
        width_at_half = 2 * (2 ** (1 / p[7]) - 1) ** 0.5
        out[n, 0], out[n, 1] = p[2] + x0 + 0.5, p[3] + y0 + 0.5
        out[n, 2], out[n, 3] = p[0], p[1]
        out[n, 4], out[n, 5] = width_at_half * major, width_at_half * minor
        out[n, 6] = _angle(p)
        out[n, 7] = p[7] if size == 8 else 0
        out[n, 8] = np.pi * p[1] * major * minor / (p[7] - 1)
        out[n, 9] = p[1] * shape**0.5 / residual
        out[n, 10] = residual
        out[n, 11] = saturated


@kernel
def first_of_each(places: Any, near: float, keep: Any) -> None:
    n = len(places)
    if not n:
        return
    cells = (places / near).astype(np.int64) + 1
    rows, columns = cells[:, 1].max() + 2, cells[:, 0].max() + 2
    first, after = np.full(rows * columns, -1, np.int64), np.empty(n, np.int64)
    for i in range(n):
        cx, cy = cells[i]
        keep[i] = True
        for y in range(cy - 1, cy + 2):
            for x in range(cx - 1, cx + 2):
                j = first[y * columns + x]
                while j >= 0:
                    if (places[i, 0] - places[j, 0]) ** 2 + (places[i, 1] - places[j, 1]) ** 2 < near**2:
                        keep[i] = False
                    j = after[j]
        if keep[i]:
            after[i] = first[cy * columns + cx]
            first[cy * columns + cx] = i


@kernel
def block_corners(marked: Any, size: int, out: Any, y0: int, y1: int) -> None:
    width = marked.shape[1] - size + 1
    every = np.empty(marked.shape[1], np.bool_)
    for y in range(y0, y1):
        every[:] = marked[y]
        for j in range(1, size):
            row = marked[y + j]
            for x in range(row.size):
                every[x] &= row[x]
        line = out[y, :width]
        line[:] = every[:width]
        for i in range(1, size):
            part = every[i : i + width]
            for x in range(width):
                line[x] &= part[x]


@kernel
def blocks_at(corners: Any, size: int, out: Any, y0: int, y1: int) -> None:
    width = corners.shape[1] - size + 1
    some = np.empty(width, np.bool_)
    for y in range(y0, y1):
        some[:] = False
        for j in range(max(y - size + 1, 0), y + 1):
            row = corners[j, :width]
            for x in range(width):
                some[x] |= row[x]
        out[y] = False
        for i in range(size):
            part = out[y, i : i + width]
            for x in range(width):
                part[x] |= some[x]
