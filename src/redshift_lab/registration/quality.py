from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.mosaic import (
    COLOURS,
    cells,
    interpolate,
    pattern_of,
    spread_of,
)
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.redshift import read_redshift, update_metadata
from redshift_lab.integration.masters import to_range
from redshift_lab.integration.results import CalibratedLight, calibrated_in
from redshift_lab.jobs import Job
from redshift_lab.measure.scan import (
    CLEAR,
    LIFT,
    MIN_STARS,
    find_peaks,
    find_stars,
    level_of,
    measure_noise,
    noise_to_detect,
    robust_mean,
)
from redshift_lab.registration.common import backwards, common_area, coverage
from redshift_lab.registration.files import Area, Quality, Registration, Sources
from redshift_lab.registration.match import nearest_pairs
from redshift_lab.registration.stars import grey_of, noise_of_grey
from redshift_lab.registration.transform import Points, Transform

_LEAST_AREA = 0.05
_LEAST_STARS = 50
_NAMED = 3
_TO_BLAME = 0.8
_CELL = 8
_MATCH = 0.8
_COMPARED = 1500
_TOO_BRIGHT = 20
_LEAST_COMPARED = 10
_DEVIATIONS = 2.5


class _Found(NamedTuple):
    quality: Quality
    places: Points
    flux: NDArray[np.float64]
    colours: "tuple[_Found, ...]" = ()


class _Light(NamedTuple):
    path: Path
    name: str
    filter: str | None
    transform: Transform
    width: int
    height: int


def is_current(lights: list[CalibratedLight]) -> bool:
    areas = {
        (i.quality.area.model_dump_json(), i.registration.reference) if i.quality else None
        for i in lights
        if i.registration and i.registration.transform
    }
    known = all(
        i.quality.problem or i.quality.colours or not i.frame.pattern for i in lights if i.quality
    )
    known = known and all(i.registration.fits(i.frame.pattern) for i in lights if i.registration)
    return len(areas) == 1 and None not in areas and known


def measure_lights(folder: Path, job: Job, sources: Sources = None) -> int:
    lights, size = comparable(calibrated_in(folder, sources=sources))
    if not lights:
        raise ValueError("No light is registered")
    area = common_area([(i.transform, i.width, i.height) for i in lights], *size)
    if area is None or area.width * area.height < _LEAST_AREA * size[0] * size[1]:
        raise ValueError(
            f"The lights share too little of the sky to compare them. {_least_covering(lights, size)}".strip()
        )
    job.log(f"All {len(lights)} lights share {area.width} × {area.height} px")

    found: list[_Found] = []
    for light, one in job.each(lambda light: _measure(light, area, size), lights):
        found.append(one)
        job.log(f"{light.name}: {_summary(one.quality)}")
        job.progress(0.95 * len(found) / len(lights))
    if max(i.quality.stars or 0 for i in found) < _LEAST_STARS:
        raise ValueError(
            f"The part that all lights share shows too few stars. {_least_covering(lights, size)}".strip()
        )
    for name in {i.filter for i in lights}:
        same = [(a, b) for a, b in zip(lights, found, strict=True) if a.filter == name]
        _compare_brightness(same, size)
        coloured = [(a, b) for a, b in same if b.colours]
        for c in range(COLOURS if coloured else 0):
            _compare_brightness([(a, b.colours[c]) for a, b in coloured], size)
    for one in found:
        _keep_colours(one)
    for light, one in zip(lights, found, strict=True):
        update_metadata(light.path, light.path, quality=one.quality.model_dump(), correction=None)
    job.progress(1)
    return sum(i.quality.problem is None for i in found)


def clearly_worse(lights: list[CalibratedLight]) -> list[CalibratedLight]:
    known = [
        (i, i.quality.fwhm, i.quality.signal / i.quality.noise)
        for i in lights
        if i.quality
        and not i.quality.problem
        and i.quality.stars
        and i.quality.fwhm
        and i.quality.noise
        and i.quality.signal
        and i.quality.eccentricity is not None
    ]
    if not known:
        return []
    worse = np.zeros(len(known), bool)
    for badness in (np.array([k[1] for k in known]), -np.array([k[2] for k in known])):
        above = badness - np.median(badness)
        reach = _DEVIATIONS * 1.4826 * np.median(np.abs(above))
        if reach:
            worse |= above > reach
    return [k[0] for k, bad in zip(known, worse, strict=True) if bad]


def comparable(lights: list[CalibratedLight]) -> tuple[list[_Light], tuple[int, int]]:
    entries: list[tuple[CalibratedLight, Registration]] = [
        (i, i.registration)
        for i in lights
        if i.registration and i.registration.transform and not i.frame.error
    ]
    if len({entry.reference for _, entry in entries}) > 1:
        raise ValueError("The lights were registered to different ones. Register them again.")
    if not all(entry.fits(light.frame.pattern) for light, entry in entries):
        raise ValueError(
            "An older version registered these colour lights less precisely. Register them again."
        )
    found = [
        _Light(
            Path(light.frame.path),
            light.frame.name,
            light.frame.filter,
            entry.transform,
            light.frame.width or 0,
            light.frame.height or 0,
        )
        for light, entry in entries
        if entry.transform
    ]
    size = entries[0][1].size if entries else None
    return found, size or (0, 0)


def _least_covering(lights: list[_Light], size: tuple[int, int]) -> str:
    share = {i.name: float(coverage(i.transform, i.width, i.height, *size).mean()) for i in lights}
    low = [name for name in share if share[name] < _TO_BLAME * max(share.values())]
    names = sorted(low, key=lambda name: share[name])[:_NAMED]
    named = ", ".join(f"{name} ({share[name]:.0%})" for name in names)
    return f"Lights that overlap least: {named}" if named else ""


def _measure(light: _Light, area: Area, size: tuple[int, int]) -> _Found:
    try:
        raw = read_redshift(light.path).raw
        grey = numbers_of(raw, light, area, size)
        if not pattern_of(raw):
            return grey
        colours = tuple(numbers_of(raw, light, area, size, c) for c in range(COLOURS))
        return grey._replace(colours=colours)
    except Exception as err:
        problem = Quality(area=area, problem=str(err) or type(err).__name__)
        return _Found(problem, np.empty((0, 2)), np.empty(0))


def numbers_of(
    raw: Raw, light: _Light, area: Area, size: tuple[int, int], colour: int | None = None
) -> _Found:
    pattern = pattern_of(raw) if colour is not None else None
    if pattern:
        mosaic = to_range(raw)[0]
        whole, shift = interpolate(mosaic, pattern, colour), 0.0
    else:
        whole, shift = grey_of(raw)
    part, mask = _inside(whole.shape, light, area, size)
    grey = _lifted(whole[part], mask)
    noise, layers = measure_noise(grey)
    if pattern and colour is not None:
        y, x = cells(pattern, colour)[0]
        own = np.s_[y::2, x::2]
        noise, _ = measure_noise(_lifted(mosaic[part][own], mask[own]))
        peaks = find_peaks(layers, noise_to_detect(noise, *spread_of(colour)))
    else:
        peaks = find_peaks(layers, noise_of_grey(grey, shift, noise))
    stars = find_stars(grey, peaks)
    corner = np.array([part[1].start, part[0].start]) + shift
    clear = stars[stars[:, 5] > CLEAR]
    quality = Quality(area=area, stars=len(stars), noise=noise)
    if len(clear) < MIN_STARS:
        quality.problem = f"Too few stars: {len(clear)}"
    else:
        major, minor = clear[:, 2], clear[:, 3]
        quality.fwhm = robust_mean(np.sqrt(major * minor))
        quality.eccentricity = robust_mean(np.sqrt(1 - (minor / major) ** 2))
    return _Found(quality, clear[:, :2] + corner, clear[:, 6])


def _keep_colours(found: _Found) -> None:
    grey = found.quality
    if not found.colours:
        return
    grey.colours = [i.quality for i in found.colours]
    for one in grey.colours:
        if one.problem or not one.signal:
            one.problem, one.signal, one.fwhm = None, grey.signal, one.fwhm or grey.fwhm


def _inside(
    shape: tuple[int, ...], light: _Light, area: Area, size: tuple[int, int]
) -> tuple[tuple[slice, slice], NDArray[np.bool_]]:
    height, width = shape
    x, y = np.arange(_CELL / 2, width, _CELL), np.arange(_CELL / 2, height, _CELL)
    places = np.stack([i.ravel() for i in np.meshgrid(x, y)], 1)
    on_reference = backwards(light.transform, *size)(places)
    first = np.array([area.x, area.y])
    last = first + np.array([area.width, area.height])
    inside = ((on_reference >= first) & (on_reference <= last)).all(axis=1)
    inside = inside.reshape(len(y), len(x))
    rows, columns = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
    if not len(rows):
        raise ValueError("The light doesn't cover the shared area")
    part = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    top, left = int(rows[0]) * _CELL, int(columns[0]) * _CELL
    cut = (
        slice(top, min((int(rows[-1]) + 1) * _CELL, height)),
        slice(left, min((int(columns[-1]) + 1) * _CELL, width)),
    )
    mask = inside[part].repeat(_CELL, 0).repeat(_CELL, 1)
    return cut, mask[: cut[0].stop - top, : cut[1].stop - left]


def _lifted(cut: Pixels, mask: NDArray[np.bool_]) -> Pixels:
    median, deviation = level_of(cut)
    if not deviation:
        raise ValueError("The image is blank")
    lifted = np.where(mask, cut - np.float32(median - LIFT * deviation), np.float32(0))
    out: Pixels = np.ascontiguousarray(lifted)
    return out


def _compare_brightness(lights: list[tuple[_Light, _Found]], size: tuple[int, int]) -> None:
    base, most = max(lights, key=lambda i: len(i[1].places))
    order = to_compare(most.flux)
    places = backwards(base.transform, *size)(most.places[order])
    for light, found in lights:
        if found.quality.problem:
            continue
        signal = brightness(light.transform(places), most.flux[order], found.places, found.flux)
        if signal is None:
            found.quality.problem = "Too few stars to compare its brightness"
            continue
        found.quality.signal = signal


def to_compare(flux: NDArray[np.float64]) -> NDArray[np.intp]:
    order = np.argsort(-flux)
    return order[min(_TOO_BRIGHT, len(order) // 10) : _COMPARED]


def brightness(
    places: Points, flux: NDArray[np.float64], own: Points, own_flux: NDArray[np.float64]
) -> float | None:
    mine, theirs = nearest_pairs(places, own, _MATCH)
    if len(mine) < _LEAST_COMPARED:
        return None
    return float(np.median(own_flux[theirs] / flux[mine]))


def _summary(quality: Quality) -> str:
    if quality.problem:
        return quality.problem
    return (
        f"{quality.stars} stars, FWHM {quality.fwhm:.2f} px, eccentricity "
        f"{quality.eccentricity:.2f}, noise {quality.noise:.3e}"
    )
