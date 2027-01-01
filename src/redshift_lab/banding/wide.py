import numpy as np
from numpy.typing import NDArray

from redshift_lab.banding.kernels import centres, smoothed
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows

_PARTS = 24
_SHORTEST = 24
_THIN = 7
_REACHES = (4, 8)
_STIFF = 60.0
_SURE = 5.0
_CALM = 0.001
_FITS = 4.0
_APART = 4
_LEFT = 0.5
_ROUNDS = 12
_MOST = 400
_SKY = 0.2
_OBJECT = 5.0

type Floats = NDArray[np.float64]


def steps(plane: Pixels, use: NDArray[np.bool_], noise: float) -> Pixels:
    height, width = plane.shape
    none: Pixels = np.zeros(width, np.float32)
    parts = min(_PARTS, height // _SHORTEST)
    if parts < 3 or width < 8 * _REACHES[-1] or not noise:
        return none
    found = np.zeros((width, parts), np.float64)
    limits = np.linspace(0, height, parts + 1).astype(np.int64)
    for_rows(width, lambda a, b: centres(plane, use, limits, 2.5 * noise, found, a, b), least=8)
    known = np.isfinite(found).all(axis=0)
    if known.sum() < 3:
        return none
    sky = found[:, known]
    flat = _without_lines(sky)
    dark = _dark(flat)
    edges: NDArray[np.int64] = np.zeros(0, np.int64)
    false = edges
    off = np.zeros(width)
    for _ in range(_ROUNDS):
        new = _edges(flat - off[:, None], dark)
        taken = np.concatenate([edges, false])
        new = new[(np.abs(new[:, None] - taken) > _APART).all(axis=1)]
        if len(new) and len(edges) + len(new) <= _MOST:
            edges = np.union1d(edges, new)
            edges = _placed(flat, dark, edges, _fitted(flat, dark, edges))
            off = _fitted(flat, dark, edges)
            continue
        left = _left(flat, dark, edges, off)
        if not len(edges) or left.max() < _LEFT:
            break
        while len(edges) and left.max() >= _LEFT:
            false = np.append(false, edges[left.argmax()])
            edges = np.delete(edges, left.argmax())
            off = _fitted(flat, dark, edges)
            left = _left(flat, dark, edges, off)
    return (off - np.median(off)).astype(np.float32)


def _without_lines(sky: Floats) -> Floats:
    half = _THIN // 2
    wide = np.pad(sky, ((half, half), (0, 0)), "edge")
    out: Floats = np.median(np.lib.stride_tricks.sliding_window_view(wide, _THIN, axis=0), axis=-1)
    return out


def _dark(sky: Floats) -> NDArray[np.bool_]:
    level = sky - np.quantile(sky, _SKY, axis=0)
    excess = level - np.quantile(level, _SKY, axis=1)[:, None]
    low = excess[excess <= np.median(excess)]
    dark: NDArray[np.bool_] = excess < np.median(low) + _OBJECT * max(_spread(low), _spread(np.diff(sky, axis=0).ravel()))
    return dark


def _all_around(dark: NDArray[np.bool_], reach: int) -> NDArray[np.bool_]:
    total = np.cumsum(np.pad(~dark, ((reach + 1, reach), (0, 0))), axis=0)
    return np.asarray(total[2 * reach + 1 :] == total[: -2 * reach - 1])


def _certain(values: Floats, use: NDArray[np.bool_]) -> tuple[Floats, Floats]:
    count = use.sum(axis=-1)
    enough = count >= max(3, _SKY * values.shape[-1])
    middle = np.where(enough, _middle(values, use, count), 0)
    spread = 1.4826 * _middle(np.abs(values - middle[..., None]), use, count)
    return middle, np.where(enough, 1.2533 * spread / np.maximum(count, 1) ** 0.5, np.inf)


def _middle(values: Floats, use: NDArray[np.bool_], count: NDArray[np.int64]) -> Floats:
    line = np.sort(np.where(use, values, np.finfo(np.float64).max), axis=-1)
    at = np.maximum(count, 1)[..., None]
    out: Floats = (np.take_along_axis(line, (at - 1) // 2, -1) / 2 + np.take_along_axis(line, at // 2, -1) / 2)[..., 0]
    return np.where(count > 0, out, 0)


def _spread(values: Floats) -> float:
    return 1.4826 * float(np.median(np.abs(values - np.median(values)))) if values.size else 0.0


def _edges(sky: Floats, dark: NDArray[np.bool_]) -> NDArray[np.int64]:
    width, parts = sky.shape
    total = np.concatenate([np.zeros((1, parts)), np.cumsum(sky, axis=0)])
    found = np.zeros(width, bool)
    for reach in _REACHES:
        at = np.arange(reach, width - reach + 1)
        jump = (total[at + reach] - 2 * total[at] + total[at - reach]) / reach
        inside = np.arange(3 * reach, width - 3 * reach + 1)
        sharp = jump[2 * reach : -2 * reach] - (jump[: -4 * reach] + jump[4 * reach :]) / 2
        middle, error = _certain(sharp, _all_around(dark, reach)[inside])
        known = np.isfinite(error)
        if not known.any():
            continue
        sure = np.abs(middle) / np.maximum(error, max(_spread(middle[known]), 1e-30))
        around = 3 * reach
        top = np.lib.stride_tricks.sliding_window_view(np.pad(sure, around), 2 * around + 1).max(-1)
        found[inside[(sure == top) & (sure > _SURE)]] = True
    edges = np.flatnonzero(found)
    return edges[np.diff(edges, prepend=-9) > 2]


def _placed(sky: Floats, dark: NDArray[np.bool_], edges: NDArray[np.int64], off: Floats) -> NDArray[np.int64]:
    middle, error = _certain(sky - off[:, None] - np.median(sky, axis=0), dark)
    known = np.isfinite(error)
    out = edges.copy()
    for i, edge in enumerate(edges):
        a, b = max(int(edge) - 2 * _APART, 0), min(int(edge) + 2 * _APART, len(sky))
        if not known[a:b].all():
            continue
        line = middle[a:b] + np.where(np.arange(a, b) >= edge, off[edge] - off[edge - 1], 0)
        places = np.arange(max(edge - 3, a + 2), min(edge + 4, b - 1))
        parted = [(line[at - a :].mean() - line[: at - a].mean()) ** 2 * (at - a) * (b - at) for at in places]
        out[i] = places[int(np.argmax(parted))]
    return np.unique(out)


def _left(sky: Floats, dark: NDArray[np.bool_], edges: NDArray[np.int64], off: Floats) -> Floats:
    near, gap = 7, 2
    even = sky - off[:, None]
    sides = [even[np.clip(edges[:, None] + np.arange(a, b), 0, len(sky) - 1)].mean(axis=1) for a, b in ((-near, -gap), (gap, near))]
    jump = _certain(sides[1] - sides[0], _all_around(dark, near)[edges])[0]
    share: Floats = np.abs(jump) / np.maximum(np.abs(off[edges] - off[edges - 1]), 1e-30)
    return share


def _fitted(sky: Floats, dark: NDArray[np.bool_], edges: NDArray[np.int64]) -> Floats:
    width, parts = sky.shape
    shape = (np.arange(width)[:, None] >= np.concatenate([[0], edges])).astype(np.float64)
    use = dark.astype(np.float64)
    off = np.zeros(width)
    for _ in range(2):
        ties = _CALM * use.sum() / width * (shape.T @ shape)
        pull = np.zeros(shape.shape[1])
        for part in range(parts):
            weights = use[:, part]
            rough = weights[:, None] * (shape - smoothed(weights[:, None] * shape, weights, _STIFF))
            ties += shape.T @ rough
            pull += rough.T @ sky[:, part]
        off = shape @ np.linalg.solve(ties + 1e-9 * np.trace(ties) * np.eye(len(ties)), pull)
        rest = sky - off[:, None]
        for part in range(parts):
            weights = use[:, part]
            rest[:, part] -= smoothed((weights * rest[:, part])[:, None], weights, _STIFF)[:, 0]
        if dark.any():
            use = (dark & (np.abs(rest) < _FITS * _spread(rest[dark]))).astype(np.float64)
    return off
