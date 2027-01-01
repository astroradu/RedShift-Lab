from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.correction.files import Applied
from redshift_lab.registration.files import Area
from redshift_lab.registration.transform import Transform

type Weighting = Literal["optimal", "equal"]
type Numbers = NDArray[np.float64]

_EVERY = 3
_LEAST_LIGHTS = 5
_SURE = 5


class Light(NamedTuple):
    pixels: NDArray[np.float32]
    transform: Transform
    sky: float
    signal: float
    noise: float
    gain: float
    fwhm: float
    correction: Applied | None = None
    weight: float | None = None


def sky_of(pixels: NDArray[np.float32], transform: Transform, area: Area) -> float:
    x = area.x + np.arange(0.5, area.width, _EVERY)
    y = area.y + np.arange(0.5, area.height, _EVERY)
    places = transform(np.stack([i.ravel() for i in np.meshgrid(x, y)], 1))
    column, row = np.floor(places).astype(int).T
    inside = (column >= 0) & (row >= 0) & (column < pixels.shape[1]) & (row < pixels.shape[0])
    return float(np.nanmedian(pixels[row[inside], column[inside]]))


def camera_gain(skies: Any, noises: Any) -> Numbers:
    level, variance = np.asarray(skies, np.float64), np.asarray(noises, np.float64) ** 2
    most: Numbers = variance / np.maximum(level, 1e-9)
    if len(level) < _LEAST_LIGHTS:
        return most
    off = level - level.mean()
    if not (off**2).sum():
        return most
    slope = (off * variance).sum() / (off**2).sum()
    left = variance - variance.mean() - slope * off
    error = np.sqrt((left**2).sum() / (len(level) - 2) / (off**2).sum())
    return np.minimum(most, slope) if slope > _SURE * error else most


def weights_of(lights: list[Light], weighting: Weighting) -> Numbers:
    if weighting == "equal":
        return np.ones(len(lights))
    return np.array(
        [(i.signal / i.noise) ** 2 / i.fwhm if i.weight is None else i.weight for i in lights]
    )
