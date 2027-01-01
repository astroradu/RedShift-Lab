from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.measure.scan import gaps

FIT = "linear_fit"


class Line(NamedTuple):
    offset: float
    scale: float


def missing_in(planes: list[Pixels]) -> NDArray[np.bool_] | None:
    parts = [gaps(plane == 0) for plane in planes if not plane.all()]
    out: NDArray[np.bool_] | None = np.logical_or.reduce(parts) if parts else None
    return out if out is not None and out.any() else None


def apply_lines(image: Image, lines: list[Line]) -> Image:
    return image.adjusted(on_lines(image.levels[0], lines), balanced=True)


def on_lines(pixels: Pixels, lines: list[Line]) -> Pixels:
    missing = missing_in(list(pixels))
    out: Pixels = np.empty_like(pixels)

    def work(y0: int, y1: int) -> None:
        for plane, to, line in zip(pixels, out, lines, strict=True):
            to[y0:y1] = np.float32(line.offset) + np.float32(line.scale) * plane[y0:y1]
        if missing is not None:
            out[:, y0:y1][:, missing[y0:y1]] = 0

    for_rows(pixels.shape[1], work)
    return out
