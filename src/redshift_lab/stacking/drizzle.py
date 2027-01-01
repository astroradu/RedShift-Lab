from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.registration.transform import Points
from redshift_lab.stacking import kernels
from redshift_lab.stacking.scale import Light, Numbers

type Scale = Literal[1, 2]

VERSION = "1.0"
DROP: dict[Scale, float] = {1: 0.5, 2: 0.5}
GAP = 0.2


class Drizzled(NamedTuple):
    scale: Scale
    pixels: Pixels
    covered: NDArray[np.uint16]
    filled: float


class Kept(NamedTuple):
    grids: list[Points]
    corrections: list[NDArray[np.float64] | None]
    step: int
    limit: float
    weights: Numbers
    rejected: NDArray[np.uint8]
    trails: dict[int, NDArray[np.uint8]]
    all_: NDArray[np.bool_]
    faintest: Pixels
    pixels: Pixels
    covered: NDArray[np.uint16]
    sky: float
    signal: float


def drizzle(lights: list[Light], kept: Kept, scale: Scale, job: Job) -> Drizzled:
    height, width = (side * scale for side in kept.pixels.shape)
    sums = np.zeros((height, width, 3), np.float32)
    no_trail = np.zeros((kept.pixels.shape[0] // 2, kept.pixels.shape[1] // 2), np.uint8)
    none = np.zeros((1, 1, 3))
    for i, light in enumerate(lights):
        job.check()
        grid, trail = kept.corrections[i], kept.trails.get(i, no_trail)

        def lay(
            y0: int, y1: int, i: int = i, light: Light = light, grid: Any = grid, trail: Any = trail
        ) -> None:
            kernels.drop(
                light.pixels, kept.grids[i], kept.step, scale, DROP[scale], light.sky, light.signal,
                none if grid is None else grid, grid is not None, float(kept.weights[i]),
                kept.limit, kept.faintest, kept.rejected[i], trail, kept.all_, sums, y0, y1,
            )

        for_rows(height, lay)
        job.progress((i + 1) / len(lights))

    normal, covered = kept.pixels, kept.covered
    if scale == 2:
        normal = np.empty((height, width), np.float32)
        for_rows(height, lambda a, b: kernels.enlarge_twice(kept.pixels, covered, normal, a, b))
        covered = covered.repeat(2, axis=0).repeat(2, axis=1)
    pixels = np.empty((height, width), np.float32)

    def finish(y0: int, y1: int) -> int:
        total, weight, even = np.moveaxis(sums[y0:y1], 2, 0)
        seen = covered[y0:y1] > 0
        gap = seen & ((weight <= 0) | (weight < GAP * even))
        average = total / np.where(weight > 0, weight, 1)
        found = average * np.float32(kept.signal) + np.float32(kept.sky)
        pixels[y0:y1] = np.where(gap, normal[y0:y1], np.where(seen, found, 0))
        return int(gap.sum())

    filled = sum(for_rows(height, finish))
    return Drizzled(scale, pixels, covered, filled / max(int((covered > 0).sum()), 1))
