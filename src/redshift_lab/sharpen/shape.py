import warnings
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.measure.psf import fit_profiles
from redshift_lab.measure.scan import (
    CLEAR,
    MIN_STARS,
    Stars,
    _box,
    _fit,
    _Layers,
    _without_repeats,
    find_peaks,
)
from redshift_lab.sharpen import kernels

type Rows = NDArray[np.float64]

_BOXES = (3.0, 7.0)
_ALIKE = 0.25
_NARROWEST, _WIDEST, _WIDEST_BRIGHT = 0.6, 1.6, 5.0
_ROUNDNESS = 0.5
_SURE = 10.0
_SOFTEST, _HARDEST = 2.1, 6.0
_CHANGES = 0.15
_TABLE = 2.5
_CORE = 0.6
_HALO = 9
_BRIGHTEST = 60
_MOST = 300
_FITTED = 4000
_TRUSTED = 0.8


class Shape(NamedTuple):
    field: Rows
    exponent: float
    table: Rows
    halo: Rows
    size: tuple[int, int]

    def matrices(self, x: Rows, y: Rows) -> Rows:
        return _exp(_terms(x, y, self.size)@ self.field)

    @property
    def glow(self) -> Rows:
        size = len(self.table)
        away = np.hypot(*(np.mgrid[:size, :size] - size // 2)).round().astype(int).ravel()
        beside = np.bincount(away, self.table.ravel()) / np.bincount(away)
        whole = self.halo.copy()
        n = min(len(whole), len(beside), size // 2 + 1)
        whole[:n] += beside[:n]
        core = min(int(_CORE * size / 2), len(whole) - 1)
        whole[:core] = 0
        return np.asarray(np.maximum.accumulate(np.maximum(whole, 0)[::-1])[::-1])

    def width(self, x: float, y: float) -> float:
        xx, xy, yy = self.matrices(np.array([x]), np.array([y]))[0]
        return float((xx * yy - xy * xy) ** 0.25 * unit(self.exponent))


class Plane(NamedTuple):
    stars: Rows
    shape: Shape


def unit(exponent: float) -> float:
    return float(2 * (2 ** (1 / exponent) - 1) ** 0.5)


def find(grey: Pixels, layers: _Layers, detect: float) -> tuple[Stars, float]:
    peaks = find_peaks(layers, detect)
    white = float(grey.max())
    count, width, round_ = 0, 0.0, 1.0
    for box in _BOXES:
        rows = _fit(grey, peaks, box, _box(box))
        size, ratio = _sizes(rows)
        good = (rows[:, 5] > CLEAR) & (size > 1.2) & (size < 2 * box) & (ratio > 0.5)
        good &= rows[:, 7] < _TRUSTED * white
        if good.sum() < MIN_STARS:
            continue
        typical = np.exp(_densest(np.log(size[good])))
        alike = good & (np.abs(np.log(np.maximum(size, 1e-6) / typical)) < _ALIKE)
        if alike.sum() > 1.5 * count:
            count, width, round_ = int(alike.sum()), float(np.median(size[alike])), float(np.median(ratio[alike]))
    if count < MIN_STARS:
        return np.empty((0, 9)), 0.0
    rows = _fit(grey, peaks, width, _box(width))
    size, _ = _sizes(rows)
    bright = rows[:, 7] > 0.5 * white
    for scale in (2.0, 4.0):
        wide = np.flatnonzero(bright & (size > 0.65 * scale * width) & (size <= 1.3 * scale * width))
        rows[wide] = _fit(grey, peaks[wide], scale * width, _box(scale * width))
    size, ratio = _sizes(rows)
    widest = np.where(bright, _WIDEST_BRIGHT, _WIDEST) * width
    good = (size > _NARROWEST * width) & (size < widest) & (ratio > _ROUNDNESS * round_)
    return _without_repeats(rows[good & (rows[:, 5] > _SURE)], width), width


def model_of(plane: Pixels, stars: Stars, noise: float) -> Plane | None:
    first, exponent = fit_profiles(plane, stars, _FITTED)
    clear = first[(first[:, 7] > 0) & (first[:, 11] == 0)]
    if len(clear) < MIN_STARS:
        return None
    widths = np.log(clear[:, 4] * clear[:, 5]) / 2
    alike = np.abs(widths - _densest(widths)) < _ALIKE
    if alike.sum() >= MIN_STARS:
        clear = clear[alike]
    exponent = min(max(exponent, _SOFTEST), _HARDEST)
    size = plane.shape[0], plane.shape[1]
    width = float(np.median(np.sqrt(clear[:, 4] * clear[:, 5])))
    reach = int(np.ceil(_TABLE * width))
    shape = Shape(_field_of(clear, exponent, size), exponent, np.zeros((2 * reach + 1,) * 2), np.zeros(2), size)
    x, y, high = np.concatenate([first[:, [0, 1, 3]], stars[_FITTED:, [0, 1, 4]]]).T
    out = np.column_stack([x, y, high, _inverse(shape.matrices(x, y))])
    usable = (plane > 0) & (plane < _TRUSTED * plane.max())
    for turn in range(5):
        out[:, 2] = _heights(plane, usable, out, shape, 1.3 * width + 1, noise)
        if turn == 2:
            shape = shape._replace(table=_table_of(plane, usable, out, shape, noise))
    return Plane(out, shape._replace(halo=_halo_of(plane, usable, out, shape, int(_HALO * width), noise)))


def painted(stars: Rows, exponent: float, table: Rows, faintest: float, shape: tuple[int, ...]) -> Pixels:
    out: Pixels = np.zeros(shape, np.float32)
    for_rows(shape[0], lambda y0, y1: kernels.paint(out, stars, exponent, table, faintest, y0, y1), 16)
    return out


def rings_painted(stars: Rows, rings: Rows, faintest: float, shape: tuple[int, ...]) -> Pixels:
    out: Pixels = np.zeros(shape, np.float32)
    for_rows(shape[0], lambda y0, y1: kernels.paint_rings(out, stars, rings, faintest, y0, y1), 16)
    return out


def tables_painted(stars: Rows, table: Rows, faintest: float, shape: tuple[int, ...]) -> Pixels:
    out: Pixels = np.zeros(shape, np.float32)
    for_rows(shape[0], lambda y0, y1: kernels.paint_tables(out, stars, table, faintest, y0, y1), 16)
    return out


def _sizes(rows: Stars) -> tuple[Rows, Rows]:
    ratio = np.divide(rows[:, 3], rows[:, 2], out=np.zeros(len(rows)), where=rows[:, 2] > 0)
    return np.sqrt(np.maximum(rows[:, 2] * rows[:, 3], 0)), ratio


def _densest(values: Rows) -> float:
    values = np.sort(values)
    while len(values) > 3:
        half = (len(values) + 1) // 2
        first = int(np.argmin(values[half - 1 :] - values[: len(values) - half + 1]))
        values = values[first : first + half]
    return float(np.median(values))


def _terms(x: Rows, y: Rows, size: tuple[int, int]) -> Rows:
    u, v = np.clip(2 * x / size[1] - 1, -1, 1), np.clip(2 * y / size[0] - 1, -1, 1)
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], 1)


def _field_of(clear: Rows, exponent: float, size: tuple[int, int]) -> Rows:
    major, minor = (np.log((clear[:, i] / unit(exponent)) ** 2) for i in (4, 5))
    c, s = np.cos(clear[:, 6]), np.sin(clear[:, 6])
    values = np.stack([major * c * c + minor * s * s, (major - minor) * c * s, major * s * s + minor * c * c], 1)
    terms, weights = _terms(clear[:, 0], clear[:, 1], size), np.ones(len(clear))
    field = np.zeros((terms.shape[1], 3))
    off = np.abs(values - np.median(values, axis=0)).sum(1)
    for _ in range(8):
        typical = max(float(np.median(off)), 1e-9)
        weights = 1 / np.sqrt(1 + (off / (2 * typical)) ** 2)
        calm = np.diag([0.0] + [(typical / _CHANGES) ** 2] * (terms.shape[1] - 1))
        heavy = terms * weights[:, None] ** 2
        field = np.linalg.solve(heavy.T @ terms + calm, heavy.T @ values)
        off = np.abs(values - terms @ field).sum(1)
    return np.asarray(field, np.float64)


def _exp(logs: Rows) -> Rows:
    middle, half = (logs[:, 0] + logs[:, 2]) / 2, (logs[:, 0] - logs[:, 2]) / 2
    spread = np.maximum(np.hypot(half, logs[:, 1]), 1e-9)
    even, odd = np.exp(middle) * np.cosh(spread), np.exp(middle) * np.sinh(spread) / spread
    return np.stack([even + odd * half, odd * logs[:, 1], even - odd * half], 1)


def _inverse(matrices: Rows) -> Rows:
    xx, xy, yy = matrices.T
    return np.asarray(np.stack([yy, -xy, xx], 1) / (xx * yy - xy * xy)[:, None])


def _heights(plane: Pixels, usable: NDArray[np.bool_], stars: Rows, shape: Shape, radius: float, noise: float) -> Rows:
    model = painted(stars, shape.exponent, shape.table, 0.05 * noise, plane.shape)
    out = np.empty(len(stars))
    for_rows(
        len(stars),
        lambda n0, n1: kernels.heights(
            plane, model, usable, stars, shape.exponent, shape.table, radius, out, n0, n1
        ),
    )
    return out


def _table_of(plane: Pixels, usable: NDArray[np.bool_], stars: Rows, shape: Shape, noise: float) -> Rows:
    rest = plane - painted(stars, shape.exponent, shape.table, 0.05 * noise, plane.shape)
    clear = stars[stars[:, 2] > 50 * noise]
    clear = clear[plane[clear[:, 1].astype(int), clear[:, 0].astype(int)] < _TRUSTED * plane.max()]
    clear = clear[np.argsort(-clear[:, 2])][:_MOST]
    size = len(shape.table)
    if len(clear) < 2 * MIN_STARS:
        return shape.table
    found: Pixels = np.empty((len(clear), size, size), np.float32)
    for_rows(len(clear), lambda n0, n1: kernels.left_over(rest, usable, clear, found, n0, n1), 8)
    away = np.hypot(*(np.mgrid[:size, :size] - size // 2)) / (size // 2)
    rim = found[:, (away > 0.8) & (away <= 1)]
    with np.errstate(all="ignore"):
        found -= np.nanmedian(rim, axis=1)[:, None, None]
        middle = np.nanmedian(found, axis=0)
        error = 1.2533 * 1.4826 * np.nanmedian(np.abs(found - middle), axis=0) / len(clear) ** 0.5
    middle, error = np.nan_to_num(middle), np.nan_to_num(error)
    middle *= middle**2 / np.maximum(middle**2 + error**2, 1e-20)
    return np.asarray(middle * np.clip((1 - away) / 0.3, 0, 1), np.float64)


def _halo_of(plane: Pixels, usable: NDArray[np.bool_], stars: Rows, shape: Shape, reach: int, noise: float) -> Rows:
    height, width = plane.shape
    x, y = stars[:, 0], stars[:, 1]
    inside = (x > reach) & (y > reach) & (x < width - reach - 1) & (y < height - reach - 1) & (stars[:, 2] > 200 * noise)
    bright = stars[inside][np.argsort(-stars[inside, 2])][:_BRIGHTEST]
    if len(bright) < MIN_STARS:
        return shape.halo
    rest = plane - painted(stars, shape.exponent, shape.table, 0.05 * noise, plane.shape)
    found = np.full((len(bright), reach + 1), np.nan)
    for n, (x0, y0, high) in enumerate(bright[:, :3]):
        part = np.s_[int(y0) - reach : int(y0) + reach + 1, int(x0) - reach : int(x0) + reach + 1]
        rows, columns = np.ogrid[part]
        away = np.hypot(rows + 0.5 - y0, columns + 0.5 - x0).round().astype(int)
        good = usable[part] & (away <= reach)
        values, away = rest[part][good], away[good]
        order = np.argsort(away, kind="stable")
        ends = np.searchsorted(away[order], np.arange(reach + 2))
        for r in range(reach + 1):
            if ends[r + 1] - ends[r] >= 4:
                found[n, r] = np.median(values[order[ends[r] : ends[r + 1]]]) / high
        found[n] -= np.nanmedian(found[n, int(0.8 * reach) :])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        middle = np.nanmedian(found, axis=0)
        error = 1.2533 * 1.4826 * np.nanmedian(np.abs(found - middle), axis=0) / len(bright) ** 0.5
    middle, error = np.nan_to_num(middle), np.nan_to_num(error)
    middle *= middle**2 / np.maximum(middle**2 + error**2, 1e-20)
    return np.asarray(middle * np.clip((1 - np.arange(reach + 1) / reach) / 0.2, 0, 1))
