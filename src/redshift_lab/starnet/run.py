from typing import NamedTuple

import numpy as np

from redshift_lab.combine.narrowband import mtf
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.rcastro import run as rcastro
from redshift_lab.starnet import tool
from redshift_lab.starnet.settings import Starnet

_AROUND = 64
_LEAST = 512


class Curve(NamedTuple):
    black: float
    white: float
    midtones: float


class Measured(NamedTuple):
    curves: tuple[Curve, ...]
    seen: rcastro.Measured

    @property
    def deviation(self) -> float:
        return self.seen.deviation


def measure(image: Image, job: Job) -> Measured:
    seen = rcastro.measure(image, job)
    channels = image.shape[0]
    if not image.linear:
        return Measured((Curve(seen.low, seen.high, 0.5),) * channels, seen)
    curves = []
    for i in range(channels):
        black, midtones = image.stretch[i % len(image.stretch)]
        curves.append(Curve(black, seen.high, midtones * (1 - black) / (seen.high - black)))
    return Measured(tuple(curves), seen)


def removed(image: Image, measured: Measured, settings: Starnet, job: Job, area: Area | None = None) -> Pixels:
    _, height, width = image.shape
    x, y, w, h = area or Area(0, 0, width, height)
    least = _LEAST // 2 if settings.upsample else _LEAST
    rows, columns = _around(y, h, height, least), _around(x, w, width, least)
    pixels = image.levels[0][:, rows, columns]
    out = np.empty_like(pixels)
    for channel, (black, white, midtones) in enumerate(measured.curves):
        share = np.clip((pixels[channel] - np.float32(black)) / np.float32(white - black), 0, 1)
        out[channel] = mtf(midtones, share)
    missing = [max(least - size, 0) for size in out.shape[1:]]
    padded = np.pad(out, ((0, 0), (0, missing[0]), (0, missing[1])), "symmetric") if any(missing) else out
    after = tool.process(padded, settings.upsample, job)[:, : out.shape[1], : out.shape[2]]
    for channel, (black, white, midtones) in enumerate(measured.curves):
        before = pixels[channel]
        without = mtf(1 - midtones, np.clip(after[channel], 0, 1)) * np.float32(white - black) + np.float32(black)
        out[channel] = np.where(before > black, before - without, 0)
    if measured.seen.missing is not None:
        out[:, measured.seen.missing[rows, columns]] = 0
    top, left = y - rows.start, x - columns.start
    inside: Pixels = out[:, top : top + h, left : left + w]
    return inside


def _around(start: int, size: int, whole: int, least: int) -> slice:
    more = max(_AROUND, (least - size + 1) // 2)
    first, last = max(start - more, 0), min(start + size + more, whole)
    first = max(min(first, last - least), 0)
    return slice(first, min(max(last, first + least), whole))
