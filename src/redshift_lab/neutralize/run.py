from typing import NamedTuple

import numpy as np

from redshift_lab.combine.fit import Sky, noise_of, shared_sky
from redshift_lab.combine.line import Line, missing_in
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.previews import Area, Previews
from redshift_lab.imaging.store import OpenImage
from redshift_lab.jobs import Job
from redshift_lab.neutralize.settings import Neutralize


class Measured(NamedTuple):
    sky: Sky
    deviation: float


def measure(entry: OpenImage, job: Job) -> Measured:
    planes = list(entry.image.levels[0])
    if len(planes) != 3:
        raise ValueError("This needs a colour image. Combine the channels first.")
    job.log("Finding the sky that all channels share")
    missing = missing_in(planes)
    if missing is None:
        missing = np.zeros(planes[0].shape, bool)
    return Measured(shared_sky(planes, missing, None), min(map(noise_of, planes)))


def removed(image: Image, measured: Measured, settings: Neutralize, job: Job, area: Area | None = None) -> Pixels:
    levels = np.array(measured.sky.levels)
    job.log("Sky: " + ", ".join(f"{name} {level:.6f}" for name, level in zip("RGB", levels, strict=True)))
    x, y, width, height = area or (0, 0, *image.levels[0].shape[:0:-1])
    out: Pixels = np.empty((3, height, width), np.float32)
    out[:] = (levels - levels.mean()).astype(np.float32)[:, None, None]
    missing = missing_in(list(image.levels[0]))
    if missing is not None:
        out[:, missing[y : y + height, x : x + width]] = 0
    return out


def lines(measured: Measured, _: Neutralize) -> list[Line]:
    levels = np.array(measured.sky.levels)
    return [Line(float(offset), 1.0) for offset in levels.mean() - levels]


previews: Previews[Neutralize, Measured] = Previews(measure, removed, made=Image.balanced)
