import csv
import gzip
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

_FILE = Path(__file__).with_name("star_names.csv.gz")
_MAX_NAMES = 1500
_RADIUS = 15.0
_MAG_TOLERANCE = 2.0
_MIN_SIGMA = 20.0


class NameList(NamedTuple):
    sky: NDArray[np.float64]
    mag: NDArray[np.float64]
    names: list[str]


class SolvedStars(NamedTuple):
    xy: NDArray[np.float64]
    mag: NDArray[np.float64]


class NamedStar(NamedTuple):
    x: float
    y: float
    name: str


@cache
def name_list() -> NameList:
    with gzip.open(_FILE, "rt", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    numbers = np.array([row[:3] for row in rows], np.float64)
    return NameList(numbers[:, :2], numbers[:, 2], [row[3] for row in rows])


def name_stars(
    pixels: NDArray[np.float32],
    solved: SolvedStars,
    centre: tuple[float, float],
    field_radius: float,
    scale: float,
    to_pixel: Callable[[float, float], tuple[float, float]],
) -> list[NamedStar]:
    listed = name_list()
    height, width = pixels.shape
    radius = max(_RADIUS / scale, 2.0)
    found: list[NamedStar] = []
    used: set[tuple[int, int]] = set()
    for i in np.flatnonzero(_distance(listed.sky, centre) < field_radius):
        x, y = to_pixel(*listed.sky[i].tolist())
        if not (0 <= x < width and 0 <= y < height):
            continue
        spot = _solved_star(solved, x, y, float(listed.mag[i]), radius) or _light(pixels, x, y, radius)
        if spot is None or (key := (round(spot[0]), round(spot[1]))) in used:
            continue
        used.add(key)
        found.append(NamedStar(*spot, listed.names[i]))
        if len(found) == _MAX_NAMES:
            break
    return found


def _distance(sky: NDArray[np.float64], centre: tuple[float, float]) -> NDArray[Any]:
    ra, dec = np.radians(sky.T)
    ra0, dec0 = np.radians(centre)
    h = np.sin((dec - dec0) / 2) ** 2 + np.cos(dec) * np.cos(dec0) * np.sin((ra - ra0) / 2) ** 2
    return np.asarray(np.degrees(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))))


def _solved_star(
    solved: SolvedStars, x: float, y: float, mag: float, radius: float
) -> tuple[float, float] | None:
    distance = np.hypot(solved.xy[:, 0] - x, solved.xy[:, 1] - y)
    distance[np.abs(solved.mag - mag) > _MAG_TOLERANCE] = np.inf
    if not distance.size or distance[best := int(distance.argmin())] > radius:
        return None
    return float(solved.xy[best, 0]), float(solved.xy[best, 1])


def _light(pixels: NDArray[np.float32], x: float, y: float, radius: float) -> tuple[float, float] | None:
    half = int(np.ceil(radius)) + 4
    x0, y0 = max(0, round(x) - half), max(0, round(y) - half)
    area = pixels[y0 : round(y) + half + 1, x0 : round(x) + half + 1]
    ys, xs = np.mgrid[y0 : y0 + area.shape[0], x0 : x0 + area.shape[1]]
    background = float(np.percentile(area, 25))
    noise = 1.4826 * float(np.median(np.abs(area - np.median(area))))
    near = np.where(np.hypot(xs - x, ys - y) <= radius, area, background) - background
    peak = float(near.max())
    if peak <= max(_MIN_SIGMA * noise, 0.0):
        return None
    weight = np.where(near > peak / 2, near, 0)
    total = float(weight.sum())
    return float((weight * xs).sum()) / total, float((weight * ys).sum()) / total
