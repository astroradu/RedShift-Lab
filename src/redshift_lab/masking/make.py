import math
from collections.abc import Callable

import numpy as np

from redshift_lab.adjust.maths import ghs, hue_place, levels
from redshift_lab.adjust.surroundings import rows_of
from redshift_lab.imaging.image import Image, Pixels, halve
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.masking.settings import Colour, Range, Recipe
from redshift_lab.measure import kernels

_CHANNELS = ("r", "g", "b")
_WIDEST = 4.0


def make(image: Image, recipe: Recipe) -> Pixels:
    source = source_of(image, recipe)
    match recipe.mode:
        case "range":
            chosen = _by_rows(source, lambda v: in_range(v, recipe.range))
            return blur(chosen, recipe.range.smoothness)
        case "stretch" if recipe.stretch.how == "ghs":
            return _by_rows(source, lambda v: ghs(v[None], recipe.stretch.ghs)[0])
        case "stretch":
            return _by_rows(source, lambda v: levels(v, recipe.stretch.histogram.channels[0]))
        case "lightness":
            return _by_rows(source, lambda v: levels(v, recipe.lightness.levels))
        case "colour":
            return _by_rows(source, lambda v: levels(v, recipe.colour.levels))
    raise ValueError(f"Unknown mode: {recipe.mode}")


def source_of(image: Image, recipe: Recipe) -> Pixels:
    pixels = image.levels[0]
    as_shown = image.linear and recipe.mode != "stretch"
    shown = image.stretch if len(image.stretch) == len(pixels) else image.stretch[:1] * len(pixels)
    chosen = _CHANNELS.index(recipe.source) if recipe.source in _CHANNELS else None
    used = [chosen] if chosen is not None and len(pixels) == 3 else range(len(pixels))
    out: Pixels = np.empty(pixels.shape[1:], np.float32)

    def seen(c: int, y0: int, y1: int) -> Pixels:
        v: Pixels = np.clip(pixels[c, y0:y1], 0, 1)
        if as_shown:
            low, m = np.float32(shown[c].shadows), np.float32(shown[c].midtones)
            v = np.maximum(v - low, 0) / (1 - low)
            v = (m - 1) * v / ((2 * m - 1) * v - m)
        return v

    def work(y0: int, y1: int) -> None:
        total = out[y0:y1]
        total[:] = 0
        if recipe.mode == "colour":
            if len(pixels) == 3:
                total[:] = in_colour(np.stack([seen(c, y0, y1) for c in range(3)]), recipe.colour)
            return
        for c in used:
            total += seen(c, y0, y1)
        total /= len(used)

    for_rows(out.shape[0], work)
    return without_layers(out, recipe.lightness.layers) if recipe.mode == "lightness" else out


def without_layers(v: Pixels, layers: int) -> Pixels:
    for i in range(layers):
        gap = 2**i
        if 4 * gap >= min(v.shape):
            break
        v = _smoothed(v, gap)
    return v


def _smoothed(v: Pixels, gap: int) -> Pixels:
    out: Pixels = np.empty_like(v)
    for_rows(len(v), lambda y0, y1: kernels.smooth(v, out, gap, y0, y1))
    return out


def in_range(v: Pixels, s: Range) -> Pixels:
    below, above = s.fuzziness * s.lower, s.fuzziness * (1 - s.upper)
    out: Pixels = _rise(v - np.float32(s.lower), below) * _rise(np.float32(s.upper) - v, above)
    return out * v if s.screening else out


def in_colour(c: Pixels, s: Colour) -> Pixels:
    away = np.abs(np.mod(hue_place(c) * 360 + np.float32(120 - s.hue + 180), 360) - 180)
    outer, fade = s.width / 2 * (1 + s.softness), max(s.width * s.softness, 1e-3)
    near = _smooth((np.float32(outer) - away) / np.float32(fade))
    out: Pixels = near * _smooth((c.max(axis=0) - c.min(axis=0)) / np.float32(s.strength))
    return out


def _smooth(v: Pixels) -> Pixels:
    t = np.clip(v, 0, 1)
    out: Pixels = t * t * (3 - 2 * t)
    return out


def _rise(inside: Pixels, width: float) -> Pixels:
    if width < 1e-6:
        return (inside >= 0).astype(np.float32)
    return _smooth(inside / np.float32(width) + 1)


def blur(v: Pixels, sigma: float) -> Pixels:
    if sigma <= 0:
        return v
    small, level = v, 0
    while sigma / 2**level > _WIDEST and min(small.shape) > 8:
        small, level = halve(small[None])[0], level + 1
    size = 2**level
    left = math.sqrt(max(sigma**2 - (size**2 - 1) / 12 - (size**2 / 6 if level else 0), 0)) / size
    for _ in range(2):
        small = _blur_rows(small, left).T
    if not level:
        return np.ascontiguousarray(small)
    maps, out = small[None], np.empty_like(v)

    def grow(y0: int, y1: int) -> None:
        out[y0:y1] = rows_of(maps, level, y0, y1, v.shape[1])[0]

    for_rows(len(v), grow)
    return out


def _blur_rows(v: Pixels, sigma: float) -> Pixels:
    reach = max(1, math.ceil(4 * sigma))
    taps = np.exp(-0.5 * (np.arange(reach + 1) / max(sigma, 1e-3)) ** 2)
    taps = (taps / (2 * taps.sum() - taps[0])).astype(np.float32)
    out: Pixels = np.empty(v.shape, np.float32)
    width = v.shape[1]

    def work(y0: int, y1: int) -> None:
        wide = np.pad(v[y0:y1], ((0, 0), (reach, reach)), "edge")
        total = wide[:, reach : reach + width] * taps[0]
        for i in range(1, reach + 1):
            left, right = (
                wide[:, reach - i : reach - i + width],
                wide[:, reach + i : reach + i + width],
            )
            total += (left + right) * taps[i]
        out[y0:y1] = total

    for_rows(len(v), work)
    return out


def _by_rows(v: Pixels, change: Callable[[Pixels], Pixels]) -> Pixels:
    out: Pixels = np.empty_like(v)

    def work(y0: int, y1: int) -> None:
        out[y0:y1] = change(v[y0:y1])

    for_rows(len(v), work)
    return out
