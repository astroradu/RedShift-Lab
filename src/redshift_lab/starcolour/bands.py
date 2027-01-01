import numpy as np
from numpy.typing import NDArray

from redshift_lab.starcolour.settings import StarColour

type Numbers = NDArray[np.float64]

SPECTRUM = np.arange(400, 801, 10.0)
_GRID = np.arange(400, 801, 1.0)

_MONO = {
    400: 0.72, 420: 0.80, 440: 0.87, 460: 0.91, 480: 0.94, 500: 0.98, 530: 1.0, 550: 0.98, 575: 1.0, 600: 0.96,
    625: 0.955, 640: 0.92, 650: 0.87, 665: 0.83, 675: 0.82, 690: 0.77, 700: 0.71, 720: 0.65, 750: 0.605, 800: 0.49,
}
_COLOUR = (
    {
        400: 0.10, 420: 0.05, 450: 0.025, 480: 0.025, 500: 0.03, 510: 0.045, 525: 0.065, 540: 0.05, 555: 0.035,
        563: 0.05, 570: 0.14, 575: 0.28, 580: 0.46, 585: 0.65, 590: 0.80, 595: 0.91, 600: 0.965, 605: 0.98,
        630: 0.98, 645: 0.94, 655: 0.89, 670: 0.82, 680: 0.78, 690: 0.725, 700: 0.70, 701: 0,
    },
    {
        400: 0.08, 420: 0.05, 430: 0.04, 450: 0.05, 460: 0.09, 465: 0.15, 470: 0.25, 480: 0.53, 487: 0.70,
        500: 0.92, 510: 0.97, 530: 1.0, 550: 0.95, 570: 0.885, 580: 0.81, 590: 0.71, 600: 0.58, 610: 0.43,
        620: 0.32, 630: 0.25, 640: 0.20, 650: 0.175, 660: 0.165, 670: 0.18, 680: 0.215, 690: 0.25, 700: 0.295, 701: 0,
    },
    {
        400: 0.44, 420: 0.60, 440: 0.74, 450: 0.785, 462: 0.805, 470: 0.79, 480: 0.74, 490: 0.64, 500: 0.51,
        510: 0.38, 520: 0.27, 530: 0.19, 540: 0.135, 550: 0.09, 563: 0.05, 580: 0.03, 600: 0.02, 620: 0.02,
        640: 0.03, 650: 0.045, 670: 0.065, 700: 0.07, 701: 0,
    },
)

_WHITES = {
    "spiral": (
        0.698, 0.777, 0.794, 0.741, 0.845, 0.958, 0.995, 1.003, 1.014, 0.961, 0.944, 0.924, 0.883, 0.976,
        0.994, 1.0, 1.007, 1.022, 1.035, 1.0, 1.024, 1.006, 0.956, 0.954, 0.961, 0.952, 0.933, 0.923,
        0.906, 0.909, 0.914, 0.861, 0.834, 0.868, 0.904, 0.939, 0.926, 0.844, 0.844, 0.827, 0.843,
    ),
    "sun": (
        0.92, 0.848, 0.98, 1.064, 1.089, 1.064, 1.082, 1.009, 1.023, 1.027, 0.971, 0.999, 0.999, 1.0,
        0.982, 0.983, 0.984, 0.95, 0.944, 0.924, 0.903, 0.891, 0.875, 0.853, 0.811, 0.82, 0.799, 0.777,
        0.753, 0.743, 0.718, 0.711, 0.687, 0.678, 0.664, 0.643, 0.634, 0.623, 0.608, 0.60, 0.59,
    ),
}


def responses(settings: StarColour) -> Numbers:
    if settings.filters == "narrowband":
        return np.stack([_window(line.centre - line.width / 2, line.centre + line.width / 2) for line in settings.lines])
    if settings.camera == "colour":
        curves = [_curve(points) for points in _COLOUR]
    else:
        curves = [_curve(_MONO) * _window(*band) for band in settings.bands]
    return np.stack(curves) * _GRID


def recorded_at(nm: float) -> Numbers:
    return np.array([np.interp(nm, list(points), list(points.values())) for points in _COLOUR])


def recorded(spectra: Numbers, response: Numbers) -> Numbers:
    fine = np.stack([np.interp(_GRID, SPECTRUM, spectrum) for spectrum in np.atleast_2d(spectra)])
    out: Numbers = fine @ response.T
    return out


def white(settings: StarColour) -> Numbers:
    if settings.filters == "narrowband":
        return np.ones(3)
    return natural_white(settings.white, responses(settings))


def natural_white(name: str, response: Numbers) -> Numbers:
    out: Numbers = recorded(np.array(_WHITES[name]), response)[0]
    return out


def _curve(points: dict[int, float]) -> Numbers:
    out: Numbers = np.interp(_GRID, list(points), list(points.values()))
    return out


def _window(low: float, high: float) -> Numbers:
    out: Numbers = np.clip(np.minimum(_GRID + 0.5, high) - np.maximum(_GRID - 0.5, low), 0, 1)
    return out
