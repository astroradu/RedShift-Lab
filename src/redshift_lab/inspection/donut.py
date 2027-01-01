import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from redshift_lab.imaging.image import Image, Pixels, halve
from redshift_lab.inspection import kernels
from redshift_lab.measure.scan import level_of

_SMALLEST = 8
_LARGEST_SIDE = 1500
_LIMIT = 5.0
_LEVEL = 0.5
_FILLED = 0.75
_SECTORS = 24


class Donut(BaseModel):
    x: float
    y: float
    radius: float
    hole_x: float
    hole_y: float
    hole_radius: float
    sectors: list[float]


def find_donut(image: Image) -> Donut:
    grey = image.grey()
    shrunk = 1
    while max(grey.shape) > _LARGEST_SIDE:
        grey = halve(grey[None])[0]
        shrunk *= 2
    sky, deviation = level_of(grey)
    on = grey > sky + _LIMIT * deviation
    labels = np.zeros(on.shape, np.int32)
    count = kernels.label(on, labels)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    low = np.full((count + 1, 2), max(on.shape))
    high = np.zeros((count + 1, 2), int)
    for axis, places in enumerate((ys, xs)):
        np.minimum.at(low[:, axis], ids, places)
        np.maximum.at(high[:, axis], ids, places)

    middle = np.array(on.shape) / 2
    best, nearest = None, np.inf
    for i in np.flatnonzero(sizes >= np.pi * _SMALLEST**2 / 2):
        if i == 0 or (low[i] < 2).any() or (high[i] >= np.array(on.shape) - 2).any():
            continue
        away = float(np.hypot(*((low[i] + high[i]) / 2 - middle)))
        if away < nearest and (found := _measure(grey, sky, low[i], high[i], shrunk)):
            best, nearest = found, away
    if best is None:
        raise ValueError(
            "No defocused star was found. It has to be a ring with a dark hole, away from the edge and from other stars."
        )
    return best


def _measure(
    grey: Pixels, sky: float, low: NDArray[np.int_], high: NDArray[np.int_], shrunk: int
) -> Donut | None:
    y0, x0 = low - 2
    box = grey[y0 : high[0] + 3, x0 : high[1] + 3] - sky
    lit = box > _LEVEL * float(np.median(box[box > 0.25 * np.percentile(box, 95)]))
    dark = np.zeros(lit.shape, np.int32)
    count = kernels.label(~lit, dark)
    inside = [i for i in range(1, count + 1) if i != dark[0, 0]]
    if not inside:
        return None
    hole = dark == max(inside, key=lambda i: int((dark == i).sum()))
    disk = dark != dark[0, 0]
    radius, hole_radius = (float(np.sqrt(part.sum() / np.pi)) for part in (disk, hole))
    if radius < _SMALLEST or hole_radius < 2:
        return None
    ys, xs = np.nonzero(disk)
    y, x = float(ys.mean()), float(xs.mean())
    if (np.hypot(ys - y, xs - x) <= radius).mean() < _FILLED:
        return None
    hole_y, hole_x = (float(places.mean()) for places in np.nonzero(hole))

    ring = disk & ~hole
    ys, xs = np.nonzero(ring)
    turn = np.arctan2(y - ys, xs - x) % (2 * np.pi)
    sector = np.minimum((turn / (2 * np.pi) * _SECTORS).astype(int), _SECTORS - 1)
    light = np.bincount(sector, box[ring], _SECTORS) / np.maximum(np.bincount(sector, minlength=_SECTORS), 1)
    return Donut(
        x=(x + x0 + 0.5) * shrunk,
        y=(y + y0 + 0.5) * shrunk,
        radius=radius * shrunk,
        hole_x=(hole_x + x0 + 0.5) * shrunk,
        hole_y=(hole_y + y0 + 0.5) * shrunk,
        hole_radius=hole_radius * shrunk,
        sectors=(light / light.max()).round(3).tolist(),
    )
