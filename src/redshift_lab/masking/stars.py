from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.masking import kernels
from redshift_lab.masking.settings import Stars as Settings
from redshift_lab.measure import scan

type Rows = NDArray[np.float64]

_CANDIDATE = 4.0
_SURE, _FAINTEST = 14.0, 4.0
_NARROWEST, _WIDEST, _WIDEST_BRIGHT = 0.45, 2.2, 5.0
_ROUNDNESS = 0.35
_WHITE = 0.9
_WHITE_AREA = 5
_STEEP = 1.25
_WINGS = 2.5
_GLOW = 1.5
_FLATTEST = 0.6
_LEAST = 1.0


class Found(NamedTuple):
    stars: Rows
    fwhm: float


def find(image: Image) -> Found:
    grey, _ = scan.off_zero(image.grey())
    noise, detect, layers = scan.noise_of(image, grey)
    peaks = _peaks(layers, detect)
    clear = scan.find_stars(grey, scan.find_peaks(layers, detect))
    if not len(clear):
        return Found(np.empty((0, 6)), 0.0)
    fwhm = float(np.median(np.sqrt(clear[:, 2] * clear[:, 3])))
    round_ = float(np.median(clear[:, 3] / clear[:, 2]))
    white = float(grey.max())

    first = _starlike(_fitted(grey, peaks, fwhm, white), fwhm, round_, white)
    rest = grey.copy()
    stars = _measured(rest, first, _white_stars(grey, white), noise, fwhm)
    _, layers = scan.measure_noise(rest)
    more = _fitted(rest, _peaks(layers, detect), fwhm, white)
    more = _apart(_starlike(more, fwhm, round_, white), stars, fwhm)
    stars = np.concatenate([stars, _measured(rest, more, np.empty((0, 3)), noise, fwhm)])
    return Found(stars, fwhm)


def least_significance(settings: Settings) -> float:
    return float(_SURE * (_FAINTEST / _SURE) ** settings.sensitivity)


def draw(found: Found, settings: Settings, shape: tuple[int, int]) -> tuple[Pixels, int]:
    stars = found.stars[found.stars[:, 5] >= least_significance(settings)]
    radius = np.maximum(stars[:, 2], _LEAST * found.fwhm) * settings.size
    ratio = np.where(stars[:, 2] > 4 * found.fwhm, 1, np.maximum(stars[:, 3], _FLATTEST))
    shapes = np.column_stack([stars[:, :2], radius, radius * ratio, stars[:, 4]])
    out: Pixels = np.zeros(shape, np.float32)
    for_rows(shape[0], lambda y0, y1: kernels.draw(out, shapes, settings.softness, y0, y1))
    return out, len(stars)


def _peaks(layers: scan._Layers, noise: float) -> NDArray[np.int32]:
    return scan.find_peaks(layers, noise * _CANDIDATE / scan._PEAK_SIGMAS)


def _fitted(grey: Pixels, peaks: NDArray[np.int32], fwhm: float, white: float) -> Rows:
    stars = scan._fit(grey, peaks, fwhm, scan._box(fwhm))
    size = np.sqrt(stars[:, 2] * stars[:, 3])
    for scale in (2.0, 4.0):
        wide = np.flatnonzero((stars[:, 7] > 0.5 * white) & (size > 0.65 * scale * fwhm))
        stars[wide] = scan._fit(grey, peaks[wide], scale * fwhm, scan._box(scale * fwhm))
    return stars


def _starlike(stars: Rows, fwhm: float, round_: float, white: float) -> Rows:
    size = np.sqrt(stars[:, 2] * stars[:, 3])
    widest = np.where(stars[:, 7] > 0.5 * white, _WIDEST_BRIGHT, _WIDEST) * fwhm
    ratio = np.divide(stars[:, 3], stars[:, 2], out=np.zeros(len(stars)), where=stars[:, 2] > 0)
    good = (size > _NARROWEST * fwhm) & (size < widest) & (ratio > _ROUNDNESS * round_)
    return scan._without_repeats(stars[good & (stars[:, 5] > _FAINTEST)], fwhm)


def _white_stars(grey: Pixels, white: float) -> Rows:
    areas: Rows = kernels.white_areas(grey, _WHITE * white, _WHITE_AREA)
    areas[:, 2] = np.sqrt(areas[:, 2] / np.pi)
    return areas


def _measured(rest: Pixels, fitted: Rows, white: Rows, noise: float, fwhm: float) -> Rows:
    top = float(rest.max()) - float(np.median(rest[::7, ::7]))
    reached, profiles = _reached(rest, white, noise, _furthest(top, white[:, 2], noise, fwhm))
    steep = reached[:, 2] <= _STEEP * white[:, 2] + 1.5 * fwhm
    white, ends = white[steep], reached[steep]
    kernels.take_away(rest, white, ends, profiles[steep])
    fitted = _outside(fitted, white)
    start = np.column_stack([fitted[:, :2], np.zeros(len(fitted))])
    reached, profiles = _reached(rest, start, noise, _furthest(fitted[:, 4], 0, noise, fwhm))
    kernels.take_away(rest, start, reached, profiles)
    ones = np.ones(len(white))
    return np.concatenate(
        [
            np.column_stack([white[:, :2], ends[:, 0], ones, 0 * ones, np.inf * ones]),
            np.column_stack(
                [
                    start[:, :2],
                    reached[:, 0],
                    fitted[:, 3] / fitted[:, 2],
                    fitted[:, 8],
                    fitted[:, 5],
                ]
            ),
        ]
    )


def _furthest(light: Any, radius: Any, noise: float, fwhm: float) -> Rows:
    unit = fwhm / 2 / (2 ** (1 / _WINGS) - 1) ** 0.5
    middle = light * (1 + (radius / unit) ** 2) ** _WINGS
    seen = np.maximum(middle / (0.4 * noise), 1) ** (1 / _WINGS)
    out: Rows = np.minimum(_GLOW * unit * np.sqrt(seen - 1) + fwhm, kernels.LARGEST)
    return out


def _reached(rest: Pixels, start: Rows, noise: float, most: Rows) -> tuple[Rows, Pixels]:
    out = np.zeros((len(start), 3))
    profiles: Pixels = np.zeros((len(start), int(most.max(initial=0)) + 3), np.float32)
    for_rows(
        len(start), lambda a, b: kernels.reach(rest, start, noise, most, profiles, out, a, b), 8
    )
    return out, profiles


def _outside(stars: Rows, white: Rows) -> Rows:
    keep = np.ones(len(stars), bool)
    for x, y, r in white:
        keep &= (stars[:, 0] - x) ** 2 + (stars[:, 1] - y) ** 2 > (r + 2) ** 2
    return stars[keep]


def _apart(stars: Rows, known: Rows, fwhm: float) -> Rows:
    order = np.argsort(known[:, 0])
    xs = known[order, 0]
    keep = np.ones(len(stars), bool)
    near = 0.8 * fwhm
    for i, (x, y) in enumerate(stars[:, :2]):
        close = order[np.searchsorted(xs, x - near) : np.searchsorted(xs, x + near)]
        keep[i] = not np.any((known[close, 0] - x) ** 2 + (known[close, 1] - y) ** 2 < near**2)
    return stars[keep]
