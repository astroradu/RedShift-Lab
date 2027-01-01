import numpy as np
from numpy.typing import NDArray

from redshift_lab.adjust import maths
from redshift_lab.adjust.settings import (
    ColorizeStep,
    CurvesStep,
    GhsStep,
    GreenMagentaStep,
    HistogramStep,
    Levels,
    LightStep,
    SelectiveStep,
    Step,
)
from redshift_lab.adjust.surroundings import level_of, rows_of, surroundings
from redshift_lab.imaging.image import Image, Pixels, blend
from redshift_lab.imaging.parallel import for_rows

BINS = 65536
_SAMPLES = 4_000_000


def adjust(
    image: Image,
    step: Step,
    weights: Pixels | None = None,
) -> Image:
    if isinstance(step, ColorizeStep):
        return _colorize(image, step, weights)
    pixels = image.levels[0]
    _, height, width = pixels.shape
    out: Pixels = np.empty_like(pixels)
    maps = surroundings(image) if isinstance(step, LightStep) and step.settings.light_on else None

    def work(y0: int, y1: int) -> None:
        c = np.clip(pixels[:, y0:y1], 0, 1)
        match step:
            case CurvesStep():
                done = maths.curves(c, step.settings)
            case HistogramStep():
                done = maths.histogram(c, step.settings)
            case GhsStep():
                done = maths.ghs(c, step.settings)
            case LightStep():
                base = c[0]
                if maps is not None:
                    a, b = rows_of(maps, level_of(image), y0, y1, width)
                    base = np.clip(a * c.mean(axis=0) + b, 0, 1)
                done = maths.light(c, base, step.settings)
            case GreenMagentaStep():
                done = maths.green_magenta(c, step.settings)
            case SelectiveStep():
                done = maths.selective_color(c, step.settings)
        out[:, y0:y1] = blend(pixels[:, y0:y1], done, weights, y0)

    for_rows(height, work, least=16)
    return image.adjusted(out)


def look_of(image: Image) -> Levels:
    shadows, midtones = image.stretch[0]
    return Levels(shadows=shadows, midtones=midtones, highlights=1)


def _colorize(image: Image, step: ColorizeStep, weights: Pixels | None) -> Image:
    channels, height, width = image.shape
    if channels != 1:
        raise ValueError("Colorize only works on mono images, and this one has colours")
    look = None
    if image.linear:
        look = step.look or look_of(image)
    out: Pixels = np.empty((3, height, width), np.float32)

    def work(y0: int, y1: int) -> None:
        grey = np.clip(image.levels[0][0, y0:y1], 0, 1)
        if look:
            grey = maths.levels(grey, look)
        out[:, y0:y1] = blend(np.stack([grey] * 3), maths.colorize(grey, step.settings), weights, y0)

    for_rows(height, work, least=16)
    return image.finished(out)


def histogram(image: Image) -> NDArray[np.uint32]:
    pixels = image.levels[0]
    step = max(1, int((pixels[0].size / _SAMPLES) ** 0.5))
    sample = pixels[:, ::step, ::step]

    def count(y0: int, y1: int) -> NDArray[np.uint32]:
        part = np.clip(sample[:, y0:y1], 0, 1)
        bins = np.minimum(part * BINS, BINS - 1).astype(np.intp)
        return np.stack([np.bincount(b.ravel(), minlength=BINS) for b in bins]).astype(np.uint32)

    return np.sum(for_rows(sample.shape[1], count, least=256), axis=0, dtype=np.uint32)
