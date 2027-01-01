import numpy as np

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.readers import Raw
from redshift_lab.integration.defects import is_mosaic, spacing
from redshift_lab.integration.masters import to_range
from redshift_lab.measure import kernels
from redshift_lab.measure.psf import fit_profiles
from redshift_lab.measure.scan import (
    LIFT,
    MIN_STARS,
    find_peaks,
    find_stars,
    gaps,
    level_of,
    measure_noise,
    noise_to_detect,
)
from redshift_lab.registration.align import Stars

_MOST = 3000
_FLOOR = (
    0.02
)
_PER_SNR = 0.6
_CLEAR = 20.0


def grey_of(raw: Raw) -> tuple[Pixels, float]:
    pixels = to_range(raw)
    if len(pixels) > 1:
        mean: Pixels = pixels.mean(axis=0, dtype=np.float32)
        return mean, 0
    if spacing(raw) == 2 or is_mosaic(pixels):
        p = np.pad(pixels[0], ((0, 1), (0, 1)), mode="reflect")
        out: Pixels = (p[:-1, :-1] + p[1:, :-1] + p[:-1, 1:] + p[1:, 1:]) / 4
        return out, 0.5
    plane: Pixels = pixels[0]
    return plane, 0


def noise_of_grey(grey: Pixels, shift: float, noise: float) -> float:
    if not shift:
        return noise
    apart, _ = measure_noise(np.ascontiguousarray(grey[::2, ::2]))
    return noise_to_detect(2 * apart, ((0.25, 0.25), (0.25, 0.25)), 1)


class TooFewStarsError(ValueError):
    pass


def stars_of(raw: Raw) -> Stars:
    grey, shift = grey_of(raw)
    median, deviation = level_of(grey)
    if not deviation:
        raise ValueError("The image is blank")
    missing = None if grey.all() else gaps(grey == 0)
    grey = np.ascontiguousarray(grey - np.float32(median - LIFT * deviation))
    if missing is not None:
        grey[missing] = 0
    noise, layers = measure_noise(grey)
    found = find_stars(grey, find_peaks(layers, noise_of_grey(grey, shift, noise)))
    total = len(found)
    found = found[np.argsort(-found[:, 5])][:_MOST]
    rows = fit_profiles(grey, found)[0] if len(found) else np.empty((0, kernels.PSF_FIELDS))
    rows = rows[np.argsort(-rows[:, 8])]
    if len(rows) < MIN_STARS:
        raise TooFewStarsError(f"Too few stars: {len(rows)}")
    major, minor, snr = rows[:, 4], rows[:, 5], rows[:, 9]
    clear = (snr > _CLEAR) & (rows[:, 11] == 0)
    clear = clear if clear.any() else np.ones(len(rows), bool)
    height, width = grey.shape
    return Stars(
        places=rows[:, :2] + shift,
        error=np.hypot(_FLOOR, _PER_SNR * np.sqrt(major * minor) / snr),
        fwhm=float(np.median(np.sqrt(major * minor)[clear])),
        eccentricity=float(np.median(np.sqrt(1 - (minor / major) ** 2)[clear])),
        total=total,
        width=width,
        height=height,
    )
