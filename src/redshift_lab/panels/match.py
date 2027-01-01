from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine.fit import median_of, slope

type Values = NDArray[np.floating[Any]]

BLOCK = 32
_NODES = 4000
_CLOSEST = 4
_STIFF = 0.3
_FLAT = 0.02
_RELATIVE = 0.004
_ROUNDS = 12
_CALM = 3000
_ROBUST = 2.5


class Blocks(NamedTuple):
    levels: Values
    x: int
    y: int
    noise: float


class Surface(NamedTuple):
    factors: Values
    x: float
    y: float
    apart: float

    def at(self, x: Values, y: Values) -> Values:
        down = _basis((y - self.y) / self.apart, self.factors.shape[0])
        across = _basis((x - self.x) / self.apart, self.factors.shape[1])
        out: Values = down @ self.factors @ across.T
        return out


def gains_of(count: int, ratios: dict[tuple[int, int], tuple[float, float]], reference: int) -> tuple[Values, float]:
    normal, right = np.eye(count) * 4.0, np.zeros(count)
    normal[reference, reference] = 1e12
    for (i, j), (ratio, sure) in ratios.items():
        normal[i, i] += sure
        normal[j, j] += sure
        normal[i, j] -= sure
        normal[j, i] -= sure
        right[j] += sure * np.log(ratio)
        right[i] -= sure * np.log(ratio)
    errors = np.linalg.inv(normal)
    out: Values = np.exp(errors @ right)
    return out, float(np.sqrt(np.diag(errors).max()))


def ratio_of_light(a: Blocks, b: Blocks) -> tuple[float, float] | None:
    x0, y0, x1, y1 = _shared(a, b)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    parts = []
    for p in (a, b):
        v = p.levels[y0 - p.y : y1 - p.y, x0 - p.x : x1 - p.x]
        parts.append(np.concatenate([(2 * v[1:-1] - v[2:] - v[:-2]).ravel(), (2 * v[:, 1:-1] - v[:, 2:] - v[:, :-2]).ravel()]) / p.noise)
    good = np.isfinite(parts[0]) & np.isfinite(parts[1])
    u, v = (p[good].astype(np.float64) for p in parts)
    signal = np.hypot(u, v)
    clear = signal > 10
    if clear.sum() < 20 or (u[clear] * v[clear]).sum() <= 0:
        return None
    try:
        steep = slope(v[clear], u[clear], signal[clear])
    except ValueError:
        return None
    share = np.abs(u[clear] - steep * v[clear]) / signal[clear]
    error = 1.25 * 1.4826 * median_of(share, signal[clear]) / clear.sum() ** 0.5
    return steep * a.noise / b.noise, 1 / max(error, 0.005) ** 2


def surfaces_of(panels: list[Blocks], gains: Values, reference: int, level: bool = True) -> list[Surface]:
    levels = [g * p.levels for g, p in zip(gains, panels, strict=True)]
    noises = [max(g * p.noise, 1e-12) for g, p in zip(gains, panels, strict=True)]
    unit = float(np.median(noises))
    skies = [_sky(v) for v in levels]
    sky = skies[reference]
    apart = float(_CLOSEST)
    while sum(_nodes(p.levels.shape[0], apart) * _nodes(p.levels.shape[1], apart) for p in panels) > _NODES:
        apart *= 1.1
    empty = [Surface(np.zeros((_nodes(p.levels.shape[0], apart), _nodes(p.levels.shape[1], apart))), p.x, p.y, apart) for p in panels]
    starts = np.cumsum([0, *(s.factors.size for s in empty)])
    fixed = np.zeros((starts[-1], starts[-1]))
    for s, a, b in zip(empty, starts[:-1], starts[1:], strict=True):
        fixed[a:b, a:b] += _STIFF * _bending(s.factors.shape) + 1e-7 * np.eye(b - a)
    pairs = _pairs(panels, levels, noises, skies, empty, unit)
    calm, parts = [], []
    for p, s, v in zip(panels, empty, levels, strict=True):
        rows, columns = np.nonzero(np.isfinite(v))
        every = max(1, len(rows) // _CALM)
        parts.append(1e6 / max(len(rows), 1))
        rows, columns = rows[::every], columns[::every]
        terms = _terms(s, columns + p.x + 0.5, rows + p.y + 0.5)
        calm.append((terms, (v[rows, columns] - sky) / unit))
    factors = np.zeros(starts[-1])
    width = max(float(np.median([_spread(v, s) for v, s in zip(levels, skies, strict=True)])) / unit, 3.0)
    for _ in range(_ROUNDS):
        normal, right = fixed.copy(), np.zeros(starts[-1])
        for i, j, left, other, wanted, sigma in pairs:
            a, b = np.s_[starts[i] : starts[i + 1]], np.s_[starts[j] : starts[j + 1]]
            off = (left @ factors[a] - other @ factors[b] - wanted) / sigma
            usual = max(1.0, 1.4826 * float(np.median(np.abs(off))))
            w = 1 / (1 + (off / (_ROBUST * usual)) ** 2) / sigma**2
            one, two = left * w[:, None], other * w[:, None]
            normal[a, a] += one.T @ left
            normal[b, b] += two.T @ other
            cross = one.T @ other
            normal[a, b] -= cross
            normal[b, a] -= cross.T
            right[a] += one.T @ wanted
            right[b] -= two.T @ wanted
        if level:
            for k, (terms, over) in enumerate(calm):
                a = np.s_[starts[k] : starts[k + 1]]
                off = (over - terms @ factors[a]) / width
                w = np.where(off > 0, 1 / (1 + (2 * off) ** 2) ** 2, 1.0) * _FLAT * parts[k] / width**2
                part = terms * w[:, None]
                normal[a, a] += part.T @ terms
                right[a] += part.T @ over
        new = np.linalg.solve(normal, right)
        change = float(np.abs(new - factors).max())
        factors = new
        if change < 0.02:
            break
    return [
        s._replace(factors=factors[a:b].reshape(s.factors.shape) * unit)
        for s, a, b in zip(empty, starts[:-1], starts[1:], strict=True)
    ]


def _shared(a: Blocks, b: Blocks) -> tuple[int, int, int, int]:
    return (
        max(a.x, b.x),
        max(a.y, b.y),
        min(a.x + a.levels.shape[1], b.x + b.levels.shape[1]),
        min(a.y + a.levels.shape[0], b.y + b.levels.shape[0]),
    )


class _Pair(NamedTuple):
    i: int
    j: int
    left: Values
    right: Values
    wanted: Values
    sigma: Values


def _pairs(
    panels: list[Blocks], levels: list[Values], noises: list[float], skies: list[float], empty: list[Surface], unit: float
) -> list[_Pair]:
    out = []
    for i in range(len(panels)):
        for j in range(i + 1, len(panels)):
            a, b = panels[i], panels[j]
            x0, y0, x1, y1 = _shared(a, b)
            if x1 <= x0 or y1 <= y0:
                continue
            u = levels[i][y0 - a.y : y1 - a.y, x0 - a.x : x1 - a.x]
            v = levels[j][y0 - b.y : y1 - b.y, x0 - b.x : x1 - b.x]
            rows, columns = np.nonzero(np.isfinite(u) & np.isfinite(v))
            if not len(rows):
                continue
            u, v = u[rows, columns], v[rows, columns]
            above = np.maximum((u - skies[i] + v - skies[j]) / 2, 0)
            sigma = np.sqrt(noises[i] ** 2 + noises[j] ** 2 + (_RELATIVE * above) ** 2) / unit
            x, y = columns + x0 + 0.5, rows + y0 + 0.5
            out.append(_Pair(i, j, _terms(empty[i], x, y), _terms(empty[j], x, y), (u - v) / unit, sigma))
    return out


def _sky(levels: Values) -> float:
    return float(np.nanpercentile(levels, 20))


def _spread(levels: Values, sky: float) -> float:
    return float(sky - np.nanpercentile(levels, 3))


def _nodes(blocks: int, apart: float) -> int:
    return int(np.ceil(blocks / apart)) + 3


def _basis(at: Values, count: int) -> Values:
    first = np.clip(np.floor(at).astype(int), 0, count - 4)
    t = at - first
    parts = np.stack([(1 - t) ** 3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1, t**3], 1) / 6
    out: Values = np.zeros((len(at), count))
    for k in range(4):
        out[np.arange(len(at)), first + k] = parts[:, k]
    return out


def _terms(s: Surface, x: Values, y: Values) -> Values:
    down = _basis((y - s.y) / s.apart, s.factors.shape[0])
    across = _basis((x - s.x) / s.apart, s.factors.shape[1])
    out: Values = (down[:, :, None] * across[:, None, :]).reshape(len(x), -1)
    return out


def _bending(shape: tuple[int, ...]) -> Values:
    rows, columns = shape

    def second(n: int) -> Values:
        out: Values = np.diff(np.eye(n), 2, axis=0)
        return out

    def first(n: int) -> Values:
        out: Values = np.diff(np.eye(n), axis=0)
        return out

    dd, da = second(rows), second(columns)
    fd, fa = first(rows), first(columns)
    out: Values = (
        np.kron(dd.T @ dd, np.eye(columns))
        + np.kron(np.eye(rows), da.T @ da)
        + 2 * np.kron(fd.T @ fd, fa.T @ fa)
    )
    return out
