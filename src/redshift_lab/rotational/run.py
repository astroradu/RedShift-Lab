from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.rcastro.run import measure as measure_noise
from redshift_lab.rotational.kernels import differences
from redshift_lab.rotational.settings import Rotational

_SAMPLES = 1_000_000


class Measured(NamedTuple):
    sky: Pixels
    missing: NDArray[np.bool_] | None
    deviation: float


def measure(image: Image, job: Job) -> Measured:
    found = measure_noise(image, job)
    step = max(1, int((image.levels[0][0].size / _SAMPLES) ** 0.5))
    sample = image.levels[0][:, ::step, ::step]
    seen: Any = sample if found.missing is None else sample[:, ~found.missing[::step, ::step]]
    sky = np.median(seen.reshape(len(sample), -1), axis=1) if seen.size else np.zeros(len(sample))
    return Measured(sky.astype(np.float32), found.missing, found.deviation)


def removed(image: Image, measured: Measured, s: Rotational, job: Job, area: Area | None = None) -> Pixels:
    job.log(f"Turning by {s.rotation:g}° to both sides of {s.x:.1f}, {s.y:.1f}, and outwards by {s.radial:g} px")
    pixels = image.levels[0]
    height, width = pixels.shape[1:]
    if s.x > width or s.y > height:
        raise ValueError("The centre is outside this image. Click the nucleus again.")
    x, y, w, h = area or (0, 0, width, height)
    missing = np.empty((0, 0), np.bool_) if measured.missing is None else measured.missing
    angle = np.radians(s.rotation)
    cos, sin = float(np.cos(angle)), float(np.sin(angle))
    out: Pixels = np.empty((len(pixels), h, w), np.float32)
    done = 0

    def work(a: int, b: int) -> None:
        nonlocal done
        job.check()
        differences(pixels, missing, s.x, s.y, cos, sin, s.radial, x, y, out, a, b)
        part = pixels[:, y + a : y + b, x : x + w]
        out[:, a:b] = (part - measured.sky[:, None, None] - out[:, a:b]) * np.float32(s.amount)
        if missing.size:
            out[:, a:b][:, missing[y + a : y + b, x : x + w]] = 0
        done += b - a
        job.progress(done / h)

    for_rows(h, work)
    return out
