import numpy as np

from redshift_lab.convolution.settings import Convolution
from redshift_lab.denoise.transforms import Waves, irfft2, quick, rfft2
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.rcastro.run import Measured

_FALL = float(np.log(100))


def removed(image: Image, measured: Measured, s: Convolution, job: Job, area: Area | None = None) -> Pixels:
    job.log(f"Blurring over {s.deviation:g} px")
    pixels = image.levels[0]
    height, width = pixels.shape[1:]
    x, y, w, h = area or (0, 0, width, height)
    weights = filter_of(s)
    r = len(weights) // 2
    top, left = max(y - r, 0), max(x - r, 0)
    part = np.s_[top : y + h + r, left : x + w + r]
    inside = np.s_[y - top : y - top + h, x - left : x - left + w]
    shape = pixels[0][part].shape
    size = (quick(shape[0] + 2 * r), quick(shape[1] + 2 * r))
    waves = _waves(weights, size)

    def blurred(plane: Pixels) -> Pixels:
        job.check()
        out: Pixels = irfft2(rfft2(_mirrored(plane, r, size)) * waves, size)[r : r + shape[0], r : r + shape[1]]
        return out[inside]

    missing = None if measured.missing is None else measured.missing[part]
    there = None if missing is None else np.maximum(blurred((~missing).astype(np.float32)), np.float32(1e-3))
    out: Pixels = np.empty((len(pixels), h, w), np.float32)
    for c, plane in enumerate(pixels):
        v = plane[part]
        if missing is None or there is None:
            out[c] = v[inside] - blurred(v)
        else:
            out[c] = v[inside] - blurred(np.where(missing, np.float32(0), v)) / there
            out[c][missing[inside]] = 0
        job.progress((c + 1) / len(pixels))
    return out


def filter_of(s: Convolution) -> Pixels:
    reach = max(round(s.deviation * (s.shape * _FALL) ** (1 / s.shape)), 1)
    cos, sin = np.cos(np.radians(s.rotation)), np.sin(np.radians(s.rotation))
    long, short = s.deviation**-2, (s.deviation * s.aspect) ** -2
    xx, yy = long * cos**2 + short * sin**2, long * sin**2 + short * cos**2
    xy = 2 * (short - long) * sin * cos
    y, x = np.ogrid[-reach : reach + 1, -reach : reach + 1]
    squared = np.maximum(xx * x**2 + xy * x * y + yy * y**2, 0)
    weights = np.exp(-np.minimum(squared ** (s.shape / 2) / s.shape, 700))
    found: Pixels = (weights / weights.sum()).astype(np.float32)
    return found


def _waves(weights: Pixels, size: tuple[int, int]) -> Waves:
    wide: Pixels = np.zeros(size, np.float32)
    wide[: len(weights), : len(weights)] = weights
    r = len(weights) // 2
    return rfft2(np.roll(wide, (-r, -r), (0, 1)))


def _mirrored(plane: Pixels, r: int, size: tuple[int, int]) -> Pixels:
    sides = [(r, to - n - r) for n, to in zip(plane.shape, size, strict=True)]
    out: Pixels = np.pad(plane, sides, mode="symmetric")
    return out
