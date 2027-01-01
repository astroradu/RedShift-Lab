from typing import Any

import numpy as np

from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.morphology.kernels import brightest
from redshift_lab.morphology.settings import Morphology
from redshift_lab.rcastro.run import Measured


def removed(image: Image, _: Measured, s: Morphology, job: Job, area: Area | None = None) -> Pixels:
    job.log(f"{s.mode.capitalize()}, {s.size} px {s.shape}, {s.iterations}×")
    pixels = image.levels[0]
    height, width = pixels.shape[1:]
    x, y, w, h = area or (0, 0, width, height)
    margin = s.size // 2 * s.iterations
    top, left = max(y - margin, 0), max(x - margin, 0)
    part = pixels[:, top : y + h + margin, left : x + w + margin]
    out: Pixels = np.empty((len(pixels), h, w), np.float32)
    for c, plane in enumerate(part):
        done = changed(plane, s, job)
        job.progress((c + 1) / len(part))
        rows, columns = slice(y - top, y - top + h), slice(x - left, x - left + w)
        out[c] = (plane[rows, columns] - done[rows, columns]) * np.float32(s.amount)
    return out


def changed(plane: Pixels, s: Morphology, job: Job) -> Pixels:
    sign = -1.0 if s.mode == "erosion" else 1.0
    for _ in range(s.iterations):
        for reaches in passes(s):
            job.check()
            out: Pixels = np.empty(plane.shape, np.float32)

            def work(a: int, b: int, v: Pixels = plane, r: Any = reaches, o: Pixels = out) -> None:
                brightest(v, r, sign, o, a, b)

            for_rows(len(plane), work)
            plane = out
    return plane


def passes(s: Morphology) -> list[Any]:
    r = s.size // 2
    if s.shape == "square":
        return [np.array([r]), np.zeros(s.size, np.int64)]
    down = np.arange(-r, r + 1)
    if s.shape == "star":
        return [r - np.abs(down)]
    return [np.sqrt((r + 0.25) ** 2 - down**2).astype(np.int64)]
