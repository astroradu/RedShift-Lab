import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from redshift_lab.imaging.image import Image, Pixels, to_unit
from redshift_lab.imaging.mosaic import interpolate, pattern_of
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.redshift import Project
from redshift_lab.inspection import kernels
from redshift_lab.inspection.surface import fit
from redshift_lab.jobs import Job
from redshift_lab.measure.psf import fit_profiles
from redshift_lab.measure.scan import (
    CLEAR,
    find_peaks,
    find_stars,
    level_of,
    noise_of,
    off_zero,
)

LEAST_STARS = 30
_LEAST_IN_QUARTER = 3
_MOST = 3000
_SHOWN = 800
_CELLS = 48
_RADIANS = 206.264806


class Inspected(BaseModel):
    width: int
    height: int
    scale: float | None
    pixel_size: float | None
    altitude: float | None
    stars: int
    fwhm: float | None
    elongation: float | None
    hfd: float | None
    background: float
    noise: float | None
    size: list[float] | None = None
    size_errors: list[float] | None = None
    shape: list[float] | None = None
    coma: list[list[float]] | None = None
    coma_errors: list[list[float]] | None = None
    light: list[float] | None = None
    spots: list[list[float]] = []


def inspect(image: Image, project: Project, job: Job) -> Inspected:
    grey = _without_hot_pixels(image, project)
    height, width = grey.shape
    half = np.hypot(width, height) / 2
    scale, pixel_size = _scale_of(project)
    seen = grey[::7, ::7]
    seen = seen[seen != 0]
    out = Inspected(
        width=width,
        height=height,
        scale=scale,
        pixel_size=pixel_size,
        altitude=_number(project, "OBJCTALT", "CENTALT", "ALTITUDE"),
        stars=0,
        fwhm=None,
        elongation=None,
        hfd=None,
        background=float(np.median(seen)) if seen.size else 0.0,
        noise=None,
        light=_light(grey, half),
    )
    job.check()
    lifted, _ = off_zero(grey)
    try:
        out.noise, detect, layers = noise_of(image, lifted)
    except ValueError:
        return out
    found = find_stars(lifted, find_peaks(layers, detect))
    job.check()
    if not len(found):
        return out
    rows, _ = fit_profiles(lifted, found[np.argsort(-found[:, 6])], _MOST)
    rows = rows[(rows[:, 9] > CLEAR) & (rows[:, 11] == 0)]
    rows = rows[np.argsort(-rows[:, 9])]
    out.stars = len(rows)
    if not len(rows):
        return out

    x, y, major, minor = rows[:, 0], rows[:, 1], rows[:, 4], rows[:, 5]
    fwhm, elongation = np.sqrt(major * minor), 1 - minor / major
    spread = np.empty((len(rows), 3))
    stars = np.stack([x, y, fwhm, rows[:, 2]], axis=1)
    for_rows(len(rows), lambda n0, n1: kernels.light_of(lifted, stars, spread, n0, n1))
    whole = np.isfinite(spread[:, 0])
    out.fwhm, out.elongation = float(np.median(fwhm)), float(np.median(elongation))
    out.hfd = float(np.median(spread[whole, 0])) if whole.any() else None
    angle = -np.degrees(rows[:, 6])
    out.spots = np.stack([x, y, fwhm, elongation, angle], axis=1)[:_SHOWN].round(3).tolist()

    u, v = (x - width / 2) / half, (y - height / 2) / half
    if _covers(u, v):
        out.size, out.size_errors = fit(u, v, fwhm, 2)
        out.shape = fit(u, v, elongation, 2).terms
    if _covers(u[whole], v[whole]):
        both = [fit(u[whole], v[whole], spread[whole, i], 1) for i in (1, 2)]
        out.coma, out.coma_errors = [s.terms for s in both], [s.errors for s in both]
    return out


def _without_hot_pixels(image: Image, project: Project) -> Pixels:
    pattern = pattern_of(project.raw)
    if pattern is None:
        return _cooled(image.grey()) if image.shape[0] == 1 else image.grey()
    if project.instructions:
        return image.grey()
    pixels = interpolate(_cooled(to_unit(project.raw, clip=False)[0]), pattern)
    return np.ascontiguousarray(pixels.mean(axis=0, dtype=np.float32))


def _cooled(pixels: Pixels) -> Pixels:
    levels = np.array([[level_of(pixels[y::2, x::2]) for x in (0, 1)] for y in (0, 1)])
    out = np.empty_like(pixels)
    for_rows(len(pixels), lambda y0, y1: kernels.cool(pixels, levels[..., 0], levels[..., 1], out, y0, y1))
    return out


def _covers(u: NDArray[np.float64], v: NDArray[np.float64]) -> bool:
    quarters = np.bincount((u > 0) + 2 * (v > 0), minlength=4)
    return len(u) >= LEAST_STARS and int(quarters.min()) >= _LEAST_IN_QUARTER


def _light(grey: Pixels, half: float) -> list[float] | None:
    height, width = grey.shape
    side = max(max(height, width) // _CELLS, 8)
    if min(height, width) < 6 * side:
        return None
    step = max(side // 32, 1)
    places = []
    for y in range(0, height - side + 1, side):
        for x in range(0, width - side + 1, side):
            cell = grey[y : y + side : step, x : x + side : step]
            cell = cell[cell != 0]
            if cell.size > side * side / step**2 / 2:
                places.append((x + side / 2, y + side / 2, float(np.median(cell))))
    if len(places) < 60:
        return None
    x, y, level = np.array(places).T
    middle = float(np.median(level))
    if middle <= 0:
        return None
    return fit((x - width / 2) / half, (y - height / 2) / half, level / middle, 4).terms


def _scale_of(project: Project) -> tuple[float | None, float | None]:
    pixel = _number(project, "XPIXSZ", "PIXSIZE1") or None
    if any(step.get("type") in ("scale", "upsample", "downsample") for step in project.instructions):
        pixel = None
    if project.solution:
        a, b, c, d = project.solution["wcs"]["matrix"]
        return float(abs(a * d - b * c) ** 0.5) * 3600, pixel
    focal = _number(project, "FOCALLEN")
    return (_RADIANS * pixel / focal if pixel and focal else None), pixel


def _number(project: Project, *names: str) -> float | None:
    values = {name: value for name, value, _ in project.raw.headers}
    for name in names:
        try:
            return float(str(values[name]))
        except (KeyError, ValueError):
            pass
    return None
