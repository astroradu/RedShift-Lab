import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine.fit import Numbers
from redshift_lab.emission import kernels
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows

LEAST = 15
_MOST = 300
_WIDTHS = ((0.5, 4), (1.0, 2), (2.0, 2))
_RIDGE = 1e-4
_VARIED = 60
_FIELDS = 4


def matching(sharp: Pixels, wide: Pixels, places: Numbers, fluxes: Numbers, fwhm: float) -> Pixels | None:
    r = int(np.clip(np.ceil(1.2 * fwhm), 3, 9))
    reach = int(np.ceil(2 * fwhm)) + 1
    base = _filters(r, fwhm / 2.355)
    chosen = _apart(places, fluxes, wide.shape, reach + r + 1)
    if len(chosen) < LEAST:
        return None
    varied = len(chosen) >= _VARIED
    height, width = wide.shape
    rows, wanted = [], []
    for n in chosen:
        x, y = (int(v) for v in places[n])
        big = np.s_[y - reach - r : y + reach + r + 1, x - reach - r : x + reach + r + 1]
        small = np.s_[y - reach : y + reach + 1, x - reach : x + reach + 1]
        a, b = sharp[big].astype(np.float64) / fluxes[0, n], wide[small].astype(np.float64) / fluxes[1, n]
        seen = np.lib.stride_tricks.sliding_window_view(a, (2 * r + 1, 2 * r + 1))
        design = np.tensordot(seen, base, axes=((2, 3), (1, 2))).reshape(-1, len(base))
        if varied:
            u, v = 2 * places[n, 0] / width - 1, 2 * places[n, 1] / height - 1
            design = np.concatenate([design, u * design, v * design], axis=1)
        off = (b - a[r:-r, r:-r]).ravel()
        rows.append(design - design.mean(axis=0))
        wanted.append(off - off.mean())
    spare = np.arange(len(rows)) % 5 == 4
    weights = _weights(rows, wanted, ~spare)
    before = np.array([np.sqrt(np.mean(w**2)) for w in wanted])
    after = np.array([np.sqrt(np.mean((w - d @ weights) ** 2)) for d, w in zip(rows, wanted, strict=True)])
    if np.median(after[spare] / before[spare]) > 0.95:
        return None
    weights = _weights(rows, wanted, np.ones(len(rows), bool))
    parts = weights.reshape(-1, len(base))
    taps: Pixels = np.zeros((3, 2 * r + 1, 2 * r + 1), np.float32)
    for to, part in zip(taps, parts, strict=False):
        to[:] = np.tensordot(part, base, axes=1)
    taps[0, r, r] += 1
    return taps


def apply(plane: Pixels, taps: Pixels) -> Pixels:
    out: Pixels = np.empty_like(plane)
    for_rows(len(plane), lambda a, b: kernels.convolve(plane, taps, out, a, b))
    return out


def _weights(rows: list[Numbers], wanted: list[Numbers], use: NDArray[np.bool_]) -> Numbers:
    trust = use.astype(float)
    found: Numbers = np.empty(0)
    squares = np.stack([d.T @ d for d in rows])
    sides = np.stack([d.T @ w for d, w in zip(rows, wanted, strict=True)])
    for _ in range(4):
        a = np.tensordot(trust, squares, axes=1)
        b = np.tensordot(trust, sides, axes=1)
        a = a + _RIDGE * np.trace(a) / len(a) * np.eye(len(a))
        found = np.linalg.solve(a, b)
        left = np.array([np.sqrt(np.mean((w - d @ found) ** 2)) for d, w in zip(rows, wanted, strict=True)])
        usual = float(np.median(left[use])) or 1.0
        trust = use / (1 + (left / (2 * usual)) ** 4)
    return found


def _filters(r: int, sigma: float) -> Numbers:
    y, x = np.mgrid[-r : r + 1, -r : r + 1].astype(float)
    out = []
    for width, powers in _WIDTHS:
        s = max(width * sigma, 0.5)
        bell = np.exp(-(x**2 + y**2) / 2 / s**2)
        for i in range(powers + 1):
            for j in range(powers + 1 - i):
                f = bell * (x / s) ** i * (y / s) ** j
                f /= np.sqrt((f**2).sum())
                f[r, r] -= f.sum()
                out.append(f)
    return np.stack(out)


def _apart(places: Numbers, fluxes: Numbers, shape: tuple[int, ...], edge: int) -> list[int]:
    height, width = shape
    chosen: list[int] = []
    counts = np.zeros((_FIELDS, _FIELDS), int)
    for n in np.argsort(-fluxes[1]):
        x, y = places[n]
        if not (edge <= x < width - edge - 1 and edge <= y < height - edge - 1):
            continue
        near = np.hypot(*(places - places[n]).T) < edge
        if near.sum() > 1 and fluxes[1][near].sum() > 1.1 * fluxes[1, n]:
            continue
        cell = int(y / height * _FIELDS), int(x / width * _FIELDS)
        if counts[cell] < _MOST // _FIELDS**2:
            counts[cell] += 1
            chosen.append(int(n))
    return chosen
