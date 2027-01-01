from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.correction import kernels
from redshift_lab.correction.kernels import BOX
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.integration.plan import night_of
from redshift_lab.integration.results import CalibratedLight
from redshift_lab.jobs import Job
from redshift_lab.registration.common import backwards
from redshift_lab.stacking.light import open_light
from redshift_lab.stacking.scale import Numbers, sky_of

_OF_MEDIAN = 1.2533


class Maps(NamedTuple):
    pixels: NDArray[np.float32]
    to: NDArray[np.float32]
    back: NDArray[np.float32]
    sizes: list[tuple[int, int]]
    size: tuple[int, int]
    level: Numbers
    noise: Numbers
    night: NDArray[np.int64]
    pointing: NDArray[np.int64]


def middles(width: int, height: int) -> NDArray[np.float64]:
    x, y = BOX * (np.arange(width // BOX) + 0.5), BOX * (np.arange(height // BOX) + 0.5)
    return np.stack(np.meshgrid(x, y), axis=-1)


def box_medians(pixels: Pixels) -> NDArray[np.float32]:
    out = np.empty((pixels.shape[0] // BOX, pixels.shape[1] // BOX), np.float32)
    for_rows(len(out), lambda y0, y1: kernels.box_medians(pixels, BOX, out, y0, y1), least=4)
    return out


def warp(image: NDArray[np.float32], places: NDArray[np.float32]) -> NDArray[np.float32]:
    out = np.empty(places.shape[:2], np.float32)
    kernels.warp(image, places, BOX, out, 0, len(out))
    return out


def smooth(image: NDArray[Any], side: int) -> NDArray[np.float64]:
    def total(values: NDArray[Any]) -> NDArray[np.float64]:
        for axis in (0, 1):
            wide = [(0, 0), (0, 0)]
            wide[axis] = (side // 2 + 1, side // 2)
            sums = np.cumsum(np.pad(values, wide), axis=axis)
            size = values.shape[axis]
            values = sums.take(range(side, side + size), axis) - sums.take(range(size), axis)
        return values

    seen = np.isfinite(image)
    out: NDArray[np.float64] = total(np.where(seen, image, 0.0)) / np.maximum(
        total(seen.astype(float)), 1e-9
    )
    return out


def make_maps(lights: list[CalibratedLight], job: Job, colour: int | None = None) -> Maps:
    first = lights[0].registration
    assert first and first.size
    size = first.size
    on_reference = middles(*size)

    def one(light: CalibratedLight) -> tuple[Any, ...]:
        registration = light.registration
        assert registration and registration.transform and light.quality
        quality = light.quality.of(colour)
        assert quality.signal and quality.noise
        pixels = open_light(Path(light.frame.path), check=False, colours=False, colour=colour)
        transform, own = registration.transform, (pixels.shape[1], pixels.shape[0])
        to = transform(on_reference.reshape(-1, 2)).reshape(on_reference.shape)
        here = middles(*own)
        back = backwards(transform, *size)(here.reshape(-1, 2)).reshape(here.shape)
        level = sky_of(pixels, transform, quality.area) / quality.signal
        noise = quality.noise / quality.signal * _OF_MEDIAN / BOX
        return box_medians(pixels) / np.float32(quality.signal), to, back, own, level, noise

    found = []
    for _, made in job.each(one, lights):
        found.append(made)
        job.progress(len(found) / len(lights))
    pixels, to, back, sizes, level, noise = zip(*found, strict=True)
    nights = [night_of(i.frame.taken).toordinal() if i.frame.taken else 0 for i in lights]
    flipped = [_is_flipped(places) for places in to]
    return Maps(
        _together(pixels), np.array(to, np.float32), _together(back), list(sizes), size,
        np.array(level), np.array(noise), np.array(nights),
        np.array([2 * n + f for n, f in zip(nights, flipped, strict=True)]),
    )


def _is_flipped(to: NDArray[Any]) -> bool:
    return bool(to[0, -1, 0] < to[0, 0, 0])


def _together(images: Any) -> NDArray[np.float32]:
    shape = tuple(max(i.shape[a] for i in images) for a in (0, 1))
    out = np.full((len(images), *shape, *images[0].shape[2:]), np.nan, np.float32)
    for mine, image in zip(out, images, strict=True):
        mine[: image.shape[0], : image.shape[1]] = image
    return out


def mean_of(over: NDArray[np.float32], maps: Maps, weights: Numbers) -> NDArray[np.float32]:
    cube = np.empty((len(over), *maps.to.shape[1:3]), np.float32)

    def move(a: int, b: int) -> None:
        for i in range(a, b):
            cube[i] = warp(over[i], maps.to[i])

    for_rows(len(over), move, least=1)
    out = np.empty(cube.shape[1:], np.float32)
    for_rows(len(out), lambda a, b: kernels.clipped_mean(cube, weights, out, a, b), least=8)
    return out
