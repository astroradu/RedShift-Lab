from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine.fit import Channel, fit, noise_of
from redshift_lab.combine.line import missing_in
from redshift_lab.combine.settings import Extraction
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.starcolour.bands import recorded_at

type Numbers = NDArray[np.float64]

_LINES = {"HO": (("Ha", 656.3), ("OIII", 500.7)), "SO": (("SII", 671.6), ("OIII", 500.7))}
_SHOWN_IN = (0, 1)


class Part(NamedTuple):
    name: str
    pixels: Pixels
    history: list[str]


def leak_of(lines: str) -> Numbers:
    leak = np.stack([recorded_at(nm) for _, nm in _LINES[lines]], axis=1)
    out: Numbers = leak / leak[_SHOWN_IN, (0, 1)]
    return out


def unmixing(leak: Numbers, noise: Numbers) -> Numbers:
    out: Numbers = np.linalg.pinv(leak / noise[:, None]) / noise
    return out


def extract(image: Image, wanted: Extraction, job: Job) -> list[Part]:
    if wanted.mode == "dual":
        return _lines(image, wanted.lines, job)
    pixels = image.levels[0]
    return [
        Part(c.upper(), pixels["rgb".index(c)][None].copy(), [f"Channel {c.upper()}"])
        for c in wanted.channels
    ]


def _lines(image: Image, lines: str, job: Job) -> list[Part]:
    pixels = image.levels[0]
    channels = [Channel(name, image, i) for i, name in enumerate(("red", "green", "blue"))]
    skies = np.array(fit(channels, "sky", job).skies)
    job.check()
    table = unmixing(leak_of(lines), np.array([noise_of(plane) for plane in pixels]))
    offsets = skies[list(_SHOWN_IN)] - table @ skies
    missing = missing_in(list(pixels))
    out: Pixels = np.empty((2, *pixels.shape[1:]), np.float32)

    def work(y0: int, y1: int) -> None:
        for to, row, offset in zip(out, table.astype(np.float32), offsets, strict=True):
            to[y0:y1] = np.float32(offset) + sum(
                factor * plane[y0:y1] for factor, plane in zip(row, pixels, strict=True)
            )
        if missing is not None:
            out[:, y0:y1][:, missing[y0:y1]] = 0

    for_rows(out.shape[1], work)
    parts = []
    for (name, _), plane, row, offset in zip(_LINES[lines], out, table, offsets, strict=True):
        how = " ".join(f"{factor:+.4f} {c}" for factor, c in zip(row, "RGB", strict=True))
        parts.append(Part(name, plane[None].copy(), [f"{name} = {how} {offset:+.6f} (experimental)"]))
    return parts
