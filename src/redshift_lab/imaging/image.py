from copy import copy
from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.mosaic import (
    interpolate,
    is_from_colour_camera,
    pattern_of,
)
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.readers import Raw

type Pixels = NDArray[np.float32]

TILE = 512
_LINEAR_BELOW = 0.08
_STATS_SAMPLES = 1_000_000
_ONE_BELOW = 0.1587
_SKY = 0.2
_CONTRAST = 0.06


class Stretch(NamedTuple):
    shadows: float
    midtones: float


class Image:
    def __init__(self, raw: Raw, show_dark: bool = False, former: bool = False) -> None:
        self._former = former
        pixels, pattern = to_unit(raw, clip=False), pattern_of(raw)
        for_rows(pixels.shape[1], lambda y0, y1: np.clip(pixels[:, y0:y1], -1, 1, pixels[:, y0:y1]))
        self.levels = _levels(interpolate(pixels[0], pattern) if pattern else pixels)
        self.filled = pattern is not None
        found = _background(self.levels[0], former)
        median, deviation = (float(np.mean(values)) for values in zip(*found, strict=True))
        self._own_stretch = is_from_colour_camera(raw)
        each = found if self._own_stretch else [(median, deviation)] * len(found)
        self.stretch = tuple(_auto_stretch(m, 0 if show_dark else d, former) for m, d in each)
        self.year = raw.year
        self.linear = raw.may_be_linear and median < _LINEAR_BELOW

    @property
    def shape(self) -> tuple[int, int, int]:
        channels, height, width = self.levels[0].shape
        return channels, height, width

    def grey(self) -> Pixels:
        pixels = self.levels[0]
        return pixels[0] if len(pixels) == 1 else pixels.mean(axis=0, dtype=np.float32)

    def level_for(self, longest: int) -> int:
        fits = (i for i, pixels in enumerate(self.levels) if max(pixels.shape[1:]) <= longest)
        return next(fits, len(self.levels) - 1)

    def tile(self, level: int, tx: int, ty: int) -> bytes:
        if not 0 <= level < len(self.levels):
            raise IndexError("No such level")
        src = self.levels[level]
        channels, height, width = src.shape
        x0, y0 = tx * TILE, ty * TILE
        if not (0 <= x0 < width and 0 <= y0 < height):
            raise IndexError("No such tile")
        xs = np.clip(np.arange(x0 - 1, min(x0 + TILE, width) + 1), 0, width - 1)
        ys = np.clip(np.arange(y0 - 1, min(y0 + TILE, height) + 1), 0, height - 1)
        area = src[:, ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1][:, ys - ys[0]][:, :, xs - xs[0]]
        if channels == 1:
            return bytes(area[0].astype("<f2").tobytes())
        out = np.ones((ys.size, xs.size, 4), "<f2")
        for c in range(3):
            out[..., c] = area[c]
        return out.tobytes()

    def pixel(self, x: int, y: int, radius: int = 0) -> list[float]:
        _, height, width = self.shape
        if not (0 <= x < width and 0 <= y < height):
            raise IndexError("Outside the image")
        rows, columns = (slice(max(at - radius, 0), at + radius + 1) for at in (y, x))
        return [float(v) for v in self.levels[0][:, rows, columns].mean(axis=(1, 2))]

    def cutout(self, x: int, y: int, radius: int) -> bytes:
        _, height, width = self.shape
        if not (0 <= x < width and 0 <= y < height):
            raise IndexError("Outside the image")
        out = np.full((2 * radius + 1, 2 * radius + 1), np.nan, "<f4")
        x0, y0 = max(x - radius, 0), max(y - radius, 0)
        part = self.levels[0][:, y0 : y + radius + 1, x0 : x + radius + 1].mean(axis=0)
        top, left = y0 - (y - radius), x0 - (x - radius)
        out[top : top + part.shape[0], left : left + part.shape[1]] = part
        return out.tobytes()

    def crop(self, x: int, y: int, width: int, height: int) -> Self:
        _, rows, columns = self.shape
        if not (0 <= x < x + width <= columns and 0 <= y < y + height <= rows):
            raise IndexError("Outside the image")
        return self.with_pixels(self.levels[0][:, y : y + height, x : x + width].copy())

    def with_pixels(self, pixels: Pixels) -> Self:
        out = copy(self)
        out.levels = _levels(pixels)
        return out

    def adjusted(self, pixels: Pixels, balanced: bool = False) -> Self:
        out = self.with_pixels(pixels)
        if balanced:
            out._own_stretch = False
        found = _background(pixels, out._former)
        median, deviation = (float(np.mean(values)) for values in zip(*found, strict=True))
        each = found if out._own_stretch else [(median, deviation)] * len(found)
        out.stretch = tuple(_auto_stretch(m, d, out._former) for m, d in each)
        out.linear = self.linear and median < _LINEAR_BELOW
        return out

    def balanced(self, pixels: Pixels) -> Self:
        return self.adjusted(pixels, balanced=True)

    def finished(self, pixels: Pixels) -> Self:
        out = self.balanced(pixels)
        out.linear = False
        return out


def invert(image: Image, weights: Pixels | None = None) -> Image:
    pixels = image.levels[0]
    out: Pixels = np.empty_like(pixels)

    def work(y0: int, y1: int) -> None:
        before = pixels[:, y0:y1]
        out[:, y0:y1] = blend(before, 1 - before, weights, y0)

    for_rows(pixels.shape[1], work)
    return image.adjusted(out)


def blend(before: Pixels, after: Pixels, weights: Pixels | None, y0: int) -> Pixels:
    if weights is None:
        return after
    w = weights[y0 : y0 + before.shape[1]]
    out: Pixels = before * (1 - w) + after * w
    return out


def _levels(pixels: Pixels) -> list[Pixels]:
    levels = [pixels]
    while max(levels[-1].shape[1:]) > TILE:
        levels.append(halve(levels[-1]))
    return levels


def to_unit(raw: Raw, clip: bool = True) -> Pixels:
    src: NDArray[Any] = raw.planes[: 3 if len(raw.planes) >= 3 else 1]
    out: Pixels = np.empty(src.shape, np.float32)
    rows = src.shape[1]

    def scale(y0: int, y1: int, lo: float, hi: float) -> None:
        part = out[:, y0:y1]
        if lo:
            part -= np.float32(lo)
        if hi - lo != 1:
            part /= np.float32(hi - lo)
        with np.errstate(over="ignore", invalid="ignore"):
            whole = np.isfinite(part.sum())
        if not whole:
            np.nan_to_num(part, copy=False, nan=0.0)
        if clip:
            np.clip(part, 0, 1, out=part)

    if raw.limits is not None:
        lo, hi = raw.limits

        def convert(y0: int, y1: int) -> None:
            out[:, y0:y1] = src[:, y0:y1]
            scale(y0, y1, lo, hi)

        for_rows(rows, convert)
        return out

    def load(y0: int, y1: int) -> float:
        out[:, y0:y1] = src[:, y0:y1]
        part = out[:, y0:y1]
        return float(np.max(part, where=np.isfinite(part), initial=0.0))

    top = float_top(max(for_rows(rows, load)))
    for_rows(rows, lambda y0, y1: scale(y0, y1, 0.0, top))
    return out


def float_top(peak: float) -> float:
    if peak <= 2:
        return 1.0
    return 65535.0 if peak <= 65535 * 1.1 else peak


def halve(src: Pixels) -> Pixels:
    channels, height, width = src.shape
    out: Pixels = np.empty((channels, (height + 1) // 2, (width + 1) // 2), np.float32)
    half = width // 2

    def work(y0: int, y1: int) -> None:
        top = src[:, 2 * y0 : 2 * y1 : 2]
        bottom = src[:, 2 * y0 + 1 : 2 * y1 : 2]
        if bottom.shape[1] < top.shape[1]:
            bottom = np.concatenate([bottom, top[:, -1:]], axis=1)
        pair = top + bottom
        dst = out[:, y0:y1]
        np.add(pair[..., 0 : 2 * half : 2], pair[..., 1 : 2 * half : 2], out=dst[..., :half])
        if width % 2:
            dst[..., -1] = pair[..., -1] * 2
        dst *= 0.25

    for_rows(out.shape[1], work)
    return out


def _background(pixels: Pixels, former: bool = False) -> list[tuple[float, float]]:
    step = max(1, int((pixels[0].size / _STATS_SAMPLES) ** 0.5))
    out = []
    for plane in pixels:
        sample = plane[::step, ::step].ravel()
        median = float(np.median(sample))
        if former:
            noise = 1.4826 * float(np.median(np.abs(sample - median)))
        else:
            noise = noise_below(sample[sample != 0]) if median else 0.0
        out.append((median, noise) if median or noise else (float(sample.mean()), 0.0))
    return out


def noise_below(sample: NDArray[Any]) -> float:
    low, middle = np.quantile(sample, (_ONE_BELOW, 0.5))
    return float(middle - low)


def _auto_stretch(median: float, noise: float, former: bool = False) -> Stretch:
    sky, contrast = (0.25, 0.25 * 0.75 / 2.8) if former else (_SKY, _CONTRAST)
    shadows = max(0.0, median - sky * (1 - sky) / contrast * noise) if noise else 0.0
    shadows = min(shadows, 0.9999)
    x = min(max((median - shadows) / (1 - shadows), 1e-5), 1.0) if shadows < 1 else 1.0
    midtones = (sky - 1) * x / ((2 * sky - 1) * x - sky)
    return Stretch(shadows, min(max(midtones, 1e-5), 0.99999))
