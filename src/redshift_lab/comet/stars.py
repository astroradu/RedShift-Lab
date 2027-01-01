import itertools

import numpy as np

from redshift_lab.comet import kernels
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.measure.scan import (
    LIFT,
    find_peaks,
    find_stars,
    level_of,
    measure_noise,
)
from redshift_lab.registration.common import backwards
from redshift_lab.registration.files import Area
from redshift_lab.registration.kernels import add_resampled
from redshift_lab.registration.transform import Points
from redshift_lab.stacking.combine import Combined
from redshift_lab.stacking.scale import Light

_BLOCK = 8
_STEP = 16
_FAINTEST = 1.5
_REACH = 12.0


def star_layer(made: Combined, fwhm: float) -> Pixels:
    stack, seen = made.pixels, made.covered > 0
    median, deviation = level_of(stack[seen][None])
    grey = np.where(seen, stack - np.float32(median - LIFT * deviation), np.float32(0))
    noise, layers = measure_noise(grey)
    stars = find_stars(grey, find_peaks(layers, noise))
    behind = _behind(grey, max(int(_BLOCK * fwhm), 16))
    layer: Pixels = grey - behind
    layer[~seen] = 0
    mask = np.zeros(stack.shape, np.uint8)
    size = np.sqrt(stars[:, 2] * stars[:, 3])
    reach = np.minimum(size * (1.5 + np.sqrt(np.log2(1 + stars[:, 5] / 10))), _REACH * fwhm) + 2
    kernels.grow(layer, _FAINTEST * noise, stars[:, :2], reach, mask)
    layer[mask == 0] = 0
    layer /= np.float32(made.signal)
    return layer


def _behind(image: Pixels, side: int) -> Pixels:
    height, width = image.shape
    rows, columns = max(round(height / side), 1), max(round(width / side), 1)
    ys, xs = np.linspace(0, height, rows + 1).astype(int), np.linspace(0, width, columns + 1).astype(int)
    levels = np.array(
        [[np.median(image[y0:y1, x0:x1]) for x0, x1 in itertools.pairwise(xs)] for y0, y1 in itertools.pairwise(ys)],
        np.float32,
    )
    across = np.arange(width) + 0.5
    middles = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    wide = np.stack([np.interp(across, middles[0], row) for row in levels]).astype(np.float32)
    out = np.empty_like(image)

    def fill(y0: int, y1: int) -> None:
        for y in range(y0, y1):
            at = np.interp(y + 0.5, middles[1], np.arange(rows))
            low = min(int(at), rows - 1)
            high = min(low + 1, rows - 1)
            out[y] = wide[low] * (1 - (at - low)) + wide[high] * (at - low)

    for_rows(height, fill)
    return out


def comet_layer(made: Combined) -> Pixels:
    out: Pixels = np.where(made.covered > 0, (made.pixels - np.float32(made.sky)) / np.float32(made.signal), 0)
    return out


def add_layer(light: Light, layer: Pixels, share: int) -> None:
    height, width = light.pixels.shape
    back = backwards(light.transform, layer.shape[1], layer.shape[0])
    corners = _corners(width, height)
    grid = back(corners.reshape(-1, 2)).reshape(corners.shape)

    def add(y0: int, y1: int) -> None:
        add_resampled(layer, grid, _STEP, share * light.signal, 0.0, light.pixels, y0, y1)

    for_rows(height, add)


def blurred(comet: Pixels, lights: list[Light], moved: list[Light], weights: list[float], area: Area) -> Pixels:
    total, sum_ = np.zeros_like(comet), np.zeros_like(comet)
    height, width = comet.shape
    corners = _corners(width, height) + np.array([area.x, area.y])
    for light, on_comet, weight in zip(lights, moved, weights, strict=True):
        (x, y), (mx, my) = light.transform.middle, on_comet.transform.middle
        here, mask = np.zeros_like(comet), np.zeros_like(comet)
        away = _corners(width, height) - np.array([x - mx, y - my])
        on_light = light.transform(corners.reshape(-1, 2)).reshape(corners.shape)
        whole = np.ones_like(light.pixels)

        def add(
            y0: int, y1: int, here: Pixels = here, mask: Pixels = mask, away: Points = away,
            on_light: Points = on_light, whole: Pixels = whole, weight: float = weight,
        ) -> None:
            add_resampled(comet, away, _STEP, 1.0, 0.0, here, y0, y1)
            add_resampled(whole, on_light, _STEP, weight, 0.0, mask, y0, y1)
            total[y0:y1] += here[y0:y1] * mask[y0:y1]
            sum_[y0:y1] += mask[y0:y1]

        for_rows(height, add)
    out: Pixels = np.divide(total, sum_, out=np.zeros_like(total), where=sum_ > 0)
    return out


def _corners(width: int, height: int) -> Points:
    x, y = _STEP * np.arange(width // _STEP + 2.0), _STEP * np.arange(height // _STEP + 2.0)
    return np.stack(np.meshgrid(x, y), axis=-1)
