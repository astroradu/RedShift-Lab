from typing import Any

import numpy as np

from redshift_lab.imaging.geometry import check_size
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.measure.kernels import kernel

_REACH = 3


def scale(image: Image, width: int, height: int) -> Image:
    pixels = image.levels[0]
    channels, rows, columns = pixels.shape
    check_size(channels * width * height)
    across, down = _filter(columns, width), _filter(rows, height)
    out: Pixels = np.empty((channels, height, width), np.float32)
    for plane, scaled in zip(pixels, out, strict=True):
        for_rows(height, lambda y0, y1: _scale(plane, *across, *down, scaled, y0, y1))
    return image.with_pixels(out)


def _filter(size: int, new: int) -> tuple[Any, Any, Any]:
    step = size / new
    wide = max(step, 1.0)
    centre = ((np.arange(new) + 0.5) * step - 0.5)[:, None]
    at = np.ceil(centre - _REACH * wide) + np.arange(int(2 * _REACH * wide) + 1)
    away = (at - centre) / wide
    weights = np.where(np.abs(away) < _REACH, np.sinc(away) * np.sinc(away / _REACH), 0)
    weights /= weights.sum(axis=1, keepdims=True)
    old = np.clip(at, 0, size - 1).astype(np.int32)
    return old, weights.astype(np.float32), np.abs(away) < 2


@kernel
def _scale(
    src: Any, xs: Any, across: Any, beside: Any, ys: Any, down: Any, above: Any, out: Any,
    y0: int, y1: int,
) -> None:
    top = ys[y0, 0]
    width = out.shape[1]
    wide = np.empty((ys[y1 - 1, -1] + 1 - top, width), np.float32)
    for y in range(wide.shape[0]):
        line = src[top + y]
        for x in range(width):
            total, low, high = np.float32(0), np.float32(np.inf), np.float32(-np.inf)
            for k in range(xs.shape[1]):
                value = line[xs[x, k]]
                total += across[x, k] * value
                if beside[x, k]:
                    low, high = min(low, value), max(high, value)
            wide[y, x] = min(max(total, low), high)
    lows, highs = np.empty(width, np.float32), np.empty(width, np.float32)
    for y in range(y0, y1):
        row = out[y]
        row[:] = 0
        lows[:] = np.inf
        highs[:] = -np.inf
        for k in range(ys.shape[1]):
            line, weight = wide[ys[y, k] - top], down[y, k]
            for x in range(width):
                row[x] += weight * line[x]
            if above[y, k]:
                for x in range(width):
                    lows[x], highs[x] = min(lows[x], line[x]), max(highs[x], line[x])
        for x in range(width):
            row[x] = min(max(row[x], lows[x]), highs[x])
