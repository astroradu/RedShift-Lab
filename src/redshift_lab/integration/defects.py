from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.readers import Raw
from redshift_lab.integration import kernels

type Mask = NDArray[np.bool_]

_ABOVE_DARK = 10.0
_ABOVE_LIGHT = 5.0
_COLD = 0.8
_COLOURS_DIFFER = 0.02
_BESIDE = 2.5


def spacing(raw: Raw) -> int:
    mosaic = any(name == "BAYERPAT" and value for name, value, _ in raw.headers)
    return 2 if mosaic and len(raw.planes) == 1 else 1


def is_mosaic(lit: Pixels) -> bool:
    if len(lit) != 1:
        return False
    places = [(y, x) for y in (0, 1) for x in (0, 1)]
    close = for_rows(4, lambda a, b: [_about(lit[0], *place) for place in places[a:b]], least=1)
    lows, highs = zip(*(bounds for part in close for bounds in part), strict=True)
    if min(lows) > 0:
        if max(highs) - min(lows) <= _COLOURS_DIFFER * max(lows):
            return False
        if max(lows) - min(highs) > _COLOURS_DIFFER * max(highs):
            return True
    exact = for_rows(4, lambda a, b: [float(np.median(lit[0, y::2, x::2])) for y, x in places[a:b]], least=1)
    levels = [level for part in exact for level in part]
    return max(levels) - min(levels) > _COLOURS_DIFFER * abs(max(levels))


def _about(plane: Pixels, y: int, x: int) -> tuple[float, float]:
    sample = plane[y::14, x::14]
    if sample.size:
        beside = min(_BESIDE / sample.size**0.5, 0.5)
        low, high = (float(v) for v in np.quantile(sample, (0.5 - beside, 0.5 + beside)))
        below, inside, count = kernels.ranks(plane, y, x, low, high)
        if below <= (count - 1) // 2 and inside > count // 2:
            return low, high
    return -np.inf, np.inf


def noise(light: Pixels, step: int) -> Pixels:
    return _deviation(_compare(light, step, np.subtract))


def find_hot(dark: Pixels, light_noise: Pixels, step: int) -> Mask:
    excess = _compare(dark, step, np.subtract)
    limit = np.maximum(
        _ABOVE_DARK * _deviation(excess),
        _ABOVE_LIGHT * light_noise,
    )
    hot: Mask = excess > limit
    return hot


def find_cold(flat: Pixels, step: int) -> Mask:
    cold: Mask = _compare(flat, step, lambda own, around: own - _COLD * around) < 0
    return cold


def repair(pixels: Pixels, bad: Mask, step: int) -> None:
    channel, y, x = np.nonzero(bad)
    if not len(y):
        return
    _, height, width = pixels.shape
    fixed = pixels[channel, y, x]
    done = np.zeros(len(y), bool)
    for reach in (1, 2):
        shifts = np.arange(-reach, reach + 1) * step
        dy, dx = (d.ravel() for d in np.meshgrid(shifts, shifts, indexing="ij"))
        ys, xs = y[:, None] + dy, x[:, None] + dx
        inside = (ys >= 0) & (ys < height) & (xs >= 0) & (xs < width)
        at = channel[:, None], ys.clip(0, height - 1), xs.clip(0, width - 1)
        good = inside & ~bad[at]
        found = good.any(axis=1) & ~done
        around = np.where(good[found], pixels[at][found], np.nan)
        fixed[found] = np.nanmedian(around, axis=1)
        done |= found
    pixels[channel, y, x] = fixed


def _compare(pixels: Pixels, step: int, how: Callable[[Any, Any], Any]) -> Pixels:
    out: Pixels = np.empty_like(pixels)
    padded = np.pad(pixels, ((0, 0), (step, step), (step, step)), mode="reflect")

    def work(y0: int, y1: int) -> None:
        for plane, wide, to in zip(pixels, padded, out, strict=True):
            around = np.empty_like(to[y0:y1])
            kernels.median_of_8(wide[y0:], step, around, 0, y1 - y0)
            to[y0:y1] = how(plane[y0:y1], around)

    for_rows(pixels.shape[1], work)
    return out


def _deviation(differences: Pixels) -> Pixels:
    flat = differences.reshape(len(differences), -1)
    away = np.abs(flat - np.median(flat, axis=1, keepdims=True))
    deviation: Pixels = 1.4826 * np.median(away, axis=1)[:, None, None]
    return deviation
