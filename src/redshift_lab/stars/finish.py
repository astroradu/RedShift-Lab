import numpy as np

from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.masking.make import blur
from redshift_lab.rcastro.run import Measured
from redshift_lab.stars.settings import Finish

_STRONGEST = 4.0
_SMALLEST = 0.45
_KNEE = 0.6


def removed(image: Image, measured: Measured, settings: Finish, job: Job, area: Area | None = None) -> Pixels:
    pixels = image.levels[0]
    out = finished(pixels, settings, job)
    if measured.missing is not None:
        out[:, measured.missing] = 0
    gone: Pixels = pixels - out
    x, y, w, h = area or (0, 0, *pixels.shape[:0:-1])
    return gone[:, y : y + h, x : x + w]


def finished(pixels: Pixels, settings: Finish, job: Job) -> Pixels:
    job.log("Shaping the light of the stars")
    out: Pixels = np.empty_like(pixels)

    def work(y0: int, y1: int) -> None:
        part = np.maximum(pixels[:, y0:y1], 0)
        top = part.max(0)
        factor = shaped(top, settings) / np.maximum(top, 1e-9)
        out[:, y0:y1] = _coloured(part * factor, settings.colour)

    for_rows(pixels.shape[1], work)
    job.progress(0.4)
    job.check()
    if settings.glow:
        job.log("Adding a soft glow")
        soft = np.stack([blur(plane, settings.radius) for plane in out])
        job.check()
        amount = np.float32(settings.glow)
        out += amount * soft * np.maximum(1 - out.max(0) / np.float32(settings.cap), 0)
    job.progress(1)
    return out


def shaped(v: Pixels, settings: Finish) -> Pixels:
    if settings.stretch:
        strength = np.float32(10 ** (settings.stretch * _STRONGEST))
        v = np.arcsinh(v * strength) / np.arcsinh(strength)
    if settings.reduction:
        middle = np.float32(0.5 + _SMALLEST * settings.reduction)
        inside = np.clip(v, 0, 1)
        v = (middle - 1) * inside / ((2 * middle - 1) * inside - middle) + np.maximum(v - 1, 0)
    knee, room = np.float32(_KNEE * settings.cap), np.float32((1 - _KNEE) * settings.cap)
    out: Pixels = np.where(v > knee, knee + room * np.tanh((v - knee) / room), v)
    return out


def _coloured(part: Pixels, amount: float) -> Pixels:
    if amount == 1:
        return part
    top = part.max(0)
    out: Pixels = np.maximum(top - np.float32(amount) * (top - part), 0)
    return out
