from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

from redshift_lab.background import kernels
from redshift_lab.background.placing import in_blocks, lit, placed
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows

type Missing = NDArray[np.bool_] | None

SIZES = (12, 16, 24, 32, 48, 64, 96, 128)
ACROSS = 40
_ROOM = 2
_ALWAYS = 16
_ENOUGH = 1.25
_SURE = 0.05
_TRIPLES = 900
_QUIET = 0.35
_AWAY = 8.0
_CLOSE = 0.04
_CROWD = 3
_FEWEST = 24
_CHOICES = 4
_ROOMY = 0.5
_NONE = np.zeros((0, 0), bool)


class Samples(NamedTuple):
    corners: NDArray[np.int64]
    size: int
    spacing: float
    across: int
    levels: NDArray[np.float64]
    rough: NDArray[np.float64]
    noise: NDArray[np.float64]

    def only(self, some: NDArray[np.bool_]) -> Self:
        return self._replace(corners=self.corners[some], levels=self.levels[some], rough=self.rough[some])

    @property
    def middles(self) -> NDArray[np.float64]:
        return np.asarray(self.corners + self.size / 2, np.float64)


def looked_at(plane: Pixels, missing: Missing, corners: NDArray[np.int64], size: int) -> NDArray[np.float64]:
    out = np.empty((len(corners), 2))
    gone = _NONE if missing is None else missing
    for_rows(len(corners), lambda n0, n1: kernels.sky_levels(plane, gone, corners, size, out, n0, n1), 16)
    return out


def best_size(pixels: Pixels, missing: Missing, deviation: float) -> int:
    _, height, width = pixels.shape
    largest = max(max(height, width) / ACROSS / _ROOM, _ALWAYS)
    sizes = [size for size in SIZES if 8 * size <= min(height, width) and size <= largest] or [SIZES[0]]
    noise = np.array([np.mean([_noise(plane, missing, size) for plane in pixels]) for size in sizes])
    return sizes[int(np.argmax(noise <= max(_ENOUGH * noise.min(), _SURE * deviation)))]


def across_for(image_side: int, size: int) -> int:
    return max(min(ACROSS, int(image_side / (_ROOM * size))), 1)


def _noise(plane: Pixels, missing: Missing, size: int) -> float:
    height, width = plane.shape
    down = max(int((_TRIPLES * (height - size) / max(width - 3 * size, 1)) ** 0.5), 1)
    y = np.linspace(0, height - size, down).astype(np.int64)
    x = np.linspace(0, max(width - 3 * size, 0), max(_TRIPLES // down, 1)).astype(np.int64)
    first = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    three = (first[:, None] + np.array([[0, 0], [size, 0], [2 * size, 0]])).reshape(-1, 2)
    level = looked_at(plane, missing, three, size)[:, 0].reshape(-1, 3)
    bend = np.abs(level[:, 0] - 2 * level[:, 1] + level[:, 2])
    bend = bend[np.isfinite(bend)]
    if not len(bend):
        raise ValueError("The image is too small, or too much of it is missing")
    return max(float(np.quantile(bend, _QUIET)) / 0.454 / 6**0.5, 1e-12)


def sampled(pixels: Pixels, missing: Missing, size: int, across: int, free: bool = False, stars: Missing = None) -> tuple[Samples, bool]:
    _, height, width = pixels.shape
    spacing = max(max(width, height) / across, size)
    columns, rows = max(int(width / spacing), 1), max(int(height / spacing), 1)
    wide, high = (max(cells, min(cells * 4, side // size)) for cells, side in ((columns, width), (rows, height)))
    xs, ys = (np.linspace(0, side - size, n).round().astype(np.int64) for side, n in ((width, wide), (height, high)))
    corners = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    found = np.stack([looked_at(plane, missing, corners, size) for plane in pixels], 1)
    levels, spread = found[..., 0], found[..., 1]
    surest = 1.2533 * np.nanmedian(spread, 0) / size
    noise = np.maximum([_noise(plane, missing, size) for plane in pixels], surest)
    rough = _roughness(levels.reshape(high, wide, -1), noise).ravel()

    def looked(places: NDArray[np.int64]) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        seen = np.stack([looked_at(plane, missing, places, size) for plane in pixels], 1)
        i, j = (np.rint(at / max(side - size, 1) * (n - 1)).astype(np.int64) for at, side, n in zip(places.T, (width, height), (wide, high), strict=True))
        return seen[..., 0], (seen[..., 1] / np.nanmedian(spread, 0)).mean(1), rough[j * wide + i]

    if free:
        light = lit(pixels[0] if len(pixels) == 1 else pixels.mean(0), levels.mean(1).reshape(high, wide), xs + size / 2, ys + size / 2)
        closed = [in_blocks(mask) for mask in (missing, stars) if mask is not None]
        places, clear = placed(light, np.logical_or.reduce(closed) if closed else None, size, spacing)
        own, _, around = looked(places)
        there = np.isfinite(own).all(1)
        samples = Samples(places[there], size, spacing, max(columns, rows), own[there], around[there], noise)
        return samples, clear >= _ROOMY * max(len(places), 1) and len(places) >= _ROOMY * columns * rows
    beside, down = (_choices(cells, side, size) for cells, side in ((columns, width), (rows, height)))
    places = np.stack(np.broadcast_arrays(beside[None, :, None, :], down[:, None, :, None]), -1).reshape(columns * rows, -1, 2)
    own, busy, around = looked(places.reshape(-1, 2))
    busy = np.where(np.isfinite(own).all(1), busy, np.inf)
    there = np.isfinite(busy).reshape(len(places), -1).any(1)
    if stars is not None:
        hit = np.empty(len(busy), bool)
        for_rows(len(busy), lambda n0, n1: kernels.touches(stars, places.reshape(-1, 2), size, hit, n0, n1), 16)
        busy[hit] = np.inf
    choice = busy.reshape(len(places), -1)
    chosen = np.arange(len(places)) * choice.shape[1] + choice.argmin(1)
    chosen = chosen[np.isfinite(busy[chosen])]
    samples = Samples(places.reshape(-1, 2)[chosen], size, spacing, max(columns, rows), own[chosen], around[chosen], noise)
    return samples, stars is None or len(chosen) >= _ROOMY * int(there.sum())


def _choices(cells: int, side: int, size: int) -> NDArray[np.int64]:
    cell = side / cells
    out: NDArray[np.int64] = np.rint(np.arange(cells)[:, None] * cell + np.linspace(0, cell - size, _CHOICES)).astype(np.int64)
    return out


def too_near(samples: Samples, sky: NDArray[np.bool_], objects: NDArray[np.bool_], share: float) -> NDArray[np.bool_]:
    middles = samples.middles
    left_out = middles[objects]
    crowd = (np.hypot(*(left_out[:, None] - left_out[None]).transpose(2, 0, 1)) < 2 * samples.spacing).sum(1)
    nebula = left_out[crowd > _CROWD]
    chosen = np.flatnonzero(sky)
    places = middles[chosen]
    good = np.ones(len(places))
    if len(nebula):
        away = np.hypot(*(places[:, None] - nebula[None]).transpose(2, 0, 1)).min(1)
        good = np.clip((away / (_AWAY * samples.spacing)) ** 2, _CLOSE, 1)
    room = good * np.ptp(middles)
    out = sky.copy()
    for _ in range(min(max(round(share * len(places)), _FEWEST), len(places))):
        n = int(np.argmax(room))
        out[chosen[n]] = False
        room = np.minimum(room, good * np.hypot(*(places - places[n]).T))
        room[n] = -1
    return out


def _roughness(levels: Any, noise: Any) -> Any:
    padded = np.pad(levels, ((1, 1), (1, 1), (0, 0)), "reflect", reflect_type="odd")
    middle = padded[1:-1, 1:-1]
    bends = [
        middle - (padded[1 - j : padded.shape[0] - 1 - j, 1 - i : padded.shape[1] - 1 - i] + padded[1 + j : padded.shape[0] - 1 + j, 1 + i : padded.shape[1] - 1 + i]) / 2
        for j, i in ((0, 1), (1, 0), (1, 1), (1, -1))
    ]
    square = np.nan_to_num(np.mean([(bend / noise) ** 2 for bend in bends], 0) / 1.5, nan=1.0).max(-1)
    wide = np.pad(square, 1, "edge")
    return np.sqrt(sum(wide[1 + j : wide.shape[0] - 1 + j, 1 + i : wide.shape[1] - 1 + i] for j in (-1, 0, 1) for i in (-1, 0, 1)) / 9)
