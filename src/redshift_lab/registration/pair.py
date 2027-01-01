from typing import NamedTuple

import numpy as np

from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.readers import Header, Raw
from redshift_lab.integration.defects import is_mosaic, spacing
from redshift_lab.jobs import Job
from redshift_lab.registration.align import Fit, Stars, align
from redshift_lab.registration.files import Area
from redshift_lab.registration.stars import stars_of
from redshift_lab.registration.transform import Points, Transform
from redshift_lab.stacking import kernels
from redshift_lab.stacking.combine import STEP, grid_of


class Named(NamedTuple):
    name: str
    image: Image
    headers: tuple[Header, ...] = ()


def align_images(moving: Named, target: Named, job: Job) -> Fit:
    found = []
    for i, one in enumerate((target, moving)):
        job.check()
        job.log(f"Finding the stars of {one.name}")
        stars = stars_in(one)
        job.log(f"{stars.total} stars, FWHM {stars.fwhm:.2f} px")
        job.progress((i + 1) / 2)
        found.append(stars)
    job.check()
    job.log("Matching the stars")
    fit = align(*found)
    job.log(f"{fit.pairs} stars match, {fit.error:.2f} px off")
    return fit


def move(image: Image, transform: Transform, width: int, height: int) -> Image:
    out = moved(image, transform, width, height)

    def finish(y0: int, y1: int) -> None:
        part = out[:, y0:y1]
        np.nan_to_num(part, copy=False, nan=0.0)
        np.clip(part, -1, 1, out=part)

    for_rows(height, finish)
    return image.with_pixels(out)


def moved(image: Image, transform: Transform, width: int, height: int) -> Pixels:
    middle = np.array([[width, height]]) / 2
    across, down = transform(middle + np.eye(2)) - transform(middle)
    scale = abs(across[0] * down[1] - across[1] * down[0]) ** 0.5
    level = int(np.clip(np.log2(max(scale, 1)) + 0.1, 0, len(image.levels) - 1))
    planes = image.levels[level]
    grid = grid_of(transform, Area(x=0, y=0, width=width, height=height)) / 2**level
    out: Pixels = np.empty((len(planes), height, width), np.float32)
    for plane, to in zip(planes, out, strict=True):
        resample(plane, grid, to)
    return out


def resample(plane: Pixels, grid: Points, out: Pixels) -> None:
    def work(y0: int, y1: int) -> None:
        part = out[y0:y1]
        kernels.resample(plane, grid, STEP, y0, 1, np.inf, part, np.empty_like(part), 0, y1 - y0)

    for_rows(len(out), work)


def stars_in(one: Named) -> Stars:
    raw = Raw(one.image.levels[0], (0.0, 1.0), headers=one.headers)
    if spacing(raw) == 2 or is_mosaic(raw.planes):
        raise ValueError(f"{one.name} is a raw frame of a colour camera, which can't be aligned")
    try:
        return stars_of(raw)
    except ValueError as err:
        raise ValueError(f"{one.name}: {err}") from err
