from threading import Lock
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine.line import missing_in
from redshift_lab.denoise.noise import Level, Missing, Spectrum, local_median
from redshift_lab.imaging.image import Image, Pixels, halve
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.masking.make import blur
from redshift_lab.measure.scan import noise_of, off_zero
from redshift_lab.registration.align import Stars, align
from redshift_lab.registration.pair import Named, stars_in
from redshift_lab.registration.transform import Transform
from redshift_lab.sharpen import shape, trail
from redshift_lab.sharpen.deconvolve import (
    CELL,
    EDGE,
    LEAST,
    below_white,
    detail_of,
    filled_in,
    noise_in,
)
from redshift_lab.sharpen.gate import Numbers
from redshift_lab.sharpen.settings import Deconvolve
from redshift_lab.sharpen.split import deviation_of, filled, smooth_step, split
from redshift_lab.sharpen.trail import Course, Star, Trail, course_of

_CLIPPED = 0.8
_HALVES = 2
_COHERENT = 1.5
_MOST = 2.5
_GRAIN = 2.0
_BELIEVED = 1.7
_TOO_FAR = "The stars are trailed too far to be found by themselves. Choose a good frame"
_BLOCK = 32
_KNOWN_FROM, _KNOWN_TO = 1.5, 5.0


class Trailed(NamedTuple):
    trail: Trail
    stars: Numbers
    tables: Pixels
    goal: Pixels


class Measured:
    def __init__(self, image: Image, job: Job) -> None:
        pixels = image.levels[0]
        if min(pixels.shape[1:]) < LEAST:
            raise ValueError(f"The image must be at least {LEAST} px wide and high")
        job.log("Measuring the noise")
        self.missing: Missing = missing_in(list(pixels))
        self.levels: tuple[Level, ...]
        self.spectra: Spectrum
        self.levels, self.spectra = noise_in(pixels, self.missing)
        self._lock = Lock()
        self._known: tuple[Image | None, tuple[Trailed, ...]] | None = None

    @property
    def deviation(self) -> float:
        return min(self.noise(c) for c in range(len(self.levels)))

    def noise(self, channel: int) -> float:
        return float((self.levels[channel].variance * self.spectra[channel].mean()) ** 0.5)

    def trailed(self, image: Image, reference: Named | None, job: Job) -> tuple[Trailed, ...]:
        with self._lock:
            key = reference.image if reference else None
            if self._known is None or self._known[0] is not key:
                self._known = key, _trailed(self, image, reference, job)
            return self._known[1]

    @property
    def course(self) -> Course | None:
        known = self._known
        return course_of(np.mean([t.trail.middle for t in known[1]], axis=0)) if known else None


def removed(
    image: Image, measured: Measured, reference: Named | None, settings: Deconvolve, job: Job, area: Area | None = None
) -> Pixels:
    with job.within(0, 0.4 if area is None else 0):
        channels = measured.trailed(image, reference, job)
    pixels = image.levels[0]
    _, height, width = pixels.shape
    x, y, w, h = area or (0, 0, width, height)
    left, top = x // CELL * CELL, y // CELL * CELL
    right, bottom = min(-(-(x + w) // CELL) * CELL, width), min(-(-(y + h) // CELL) * CELL, height)
    x0, y0 = max(left - EDGE, 0), max(top - EDGE, 0)
    x1, y1 = min(right + EDGE, width), min(bottom + EDGE, height)
    part = np.s_[y0:y1, x0:x1]
    before, missing = pixels[(slice(None), *part)], None if measured.missing is None else measured.missing[part]
    after = np.empty_like(before)
    job.log("Moving the light back")
    for c, plane in enumerate(before):
        job.check()
        with job.within(0.4 + 0.6 * c / len(before), 0.4 + 0.6 * (c + 1) / len(before)):
            after[c] = _still(filled_in(plane, missing), measured, c, channels[c], settings, missing, (x0, y0), job)
    out = before - below_white(before, after, float(pixels.max()))
    if missing is not None:
        out[:, missing] = 0
    result: Pixels = np.ascontiguousarray(out[:, y - y0 : y - y0 + h, x - x0 : x - x0 + w], np.float32)
    return result


def _still(
    plane: Pixels, measured: Measured, channel: int, known: Trailed, settings: Deconvolve,
    missing: Missing, corner: tuple[int, int], job: Job,
) -> Pixels:
    level, spectrum, noise = measured.levels[channel], measured.spectra[channel], measured.noise(channel)
    nodes, shares = known.trail.nodes_at(known.stars)
    stars = known.stars - np.array([*corner, 0])
    one = np.zeros_like(nodes), np.tile([1.0, 0, 0, 0], (len(stars), 1))
    trailed = trail.painted(stars, nodes, shares, known.tables, plane.shape)
    deviation = deviation_of(plane, level, float(spectrum.mean()))
    parts = split(plane, trailed, trailed / deviation, deviation, missing, level.sky, float(plane.max()))
    job.progress(0.2)
    sky = parts.sky
    if settings.structure:
        still = known.trail.goal
        detail = detail_of(
            level.even(sky), lambda x, y, *a: _inverse(known, still, settings.structure, x, y, *a),
            spectrum, settings.caution, corner, job, soft=True,
        )
        sky = level.back(level.even(sky) + detail * (1 - parts.covered))
    if not settings.trails:
        only: Pixels = plane + (sky - parts.sky)
        return only
    round_ = trail.painted(stars, *one, known.goal, plane.shape)
    rest = parts.light - trailed
    kept = np.clip((round_ + np.float32(noise)) / (trailed + np.float32(noise)), 0, 1)
    grain = np.clip(rest - blur(rest, _COHERENT), -_GRAIN * deviation, _GRAIN * deviation)
    calm = np.maximum(kept, np.minimum(np.float32(noise) / deviation, 1))
    amount = np.float32(settings.trails)
    out: Pixels = sky + parts.light + amount * (round_ - trailed + kept * (rest - grain) + calm * grain - rest)
    return out


def _inverse(
    known: Trailed, goal: Star, amount: float, x: float, y: float, size: int, noise: Pixels, structure: Pixels
) -> tuple[Pixels, NDArray[np.complex64]]:
    nodes, shares = known.trail.nodes_at(np.array([[x, y]]))
    table = np.tensordot(shares[0], known.tables[nodes[0], 0, 0], axes=1)
    now, then = _waves(table, size), _waves(known.goal[0, 0, 0], size)
    then = amount * then + (1 - amount) * now
    left = np.abs(now) ** 2
    change = then * now.conj() * structure / (structure * left + noise)
    change *= np.minimum(1, _MOST / np.maximum(np.abs(change), 1e-9))
    change -= 1
    return left.astype(np.float32), change.astype(np.complex64)


def _waves(table: Numbers, size: int) -> NDArray[np.complex128]:
    reach = min(len(table) // 2, size // 2 - 1)
    middle = len(table) // 2
    part = table[middle - reach : middle + reach + 1, middle - reach : middle + reach + 1]
    square = np.zeros((size, size))
    square[: len(part), : len(part)] = part / part.sum()
    return np.fft.rfft2(np.roll(square, (-reach, -reach), (0, 1)))


def _trailed(measured: Measured, image: Image, reference: Named | None, job: Job) -> tuple[Trailed, ...]:
    job.log("Finding the stars")
    grey = image.grey()
    mine = _found(Named("The image", image))
    major = mine.fwhm / (1 - mine.eccentricity**2) ** 0.25
    minor = mine.fwhm**2 / major
    job.log(f"{mine.total} stars, {major:.1f} by {minor:.1f} px")
    job.progress(0.15)
    places = _stars_of(image)
    if reference:
        job.log(f"Aligning {reference.name}")
        try:
            fit = align(_found(reference), mine)
        except ValueError as err:
            raise ValueError(f"{reference.name} can't be aligned to this image: {err}") from err
        job.log(f"{fit.pairs} stars match, {fit.error:.2f} px off")
        theirs = _stars_of(reference.image)
        covered = _covered(fit.transform, reference.image, grey.shape)
        moved = fit.transform(theirs[:, :2])
        height, width = grey.shape
        inside = (moved > 0).all(1) & (moved[:, 0] < width) & (moved[:, 1] < height)
        cells = (places[:, :2] / _BLOCK).astype(int)
        outside = ~covered[cells[:, 1].clip(0, covered.shape[0] - 1), cells[:, 0].clip(0, covered.shape[1] - 1)]
        near = _ratio(places, moved, theirs[:, 2])
        shared = np.column_stack([moved, theirs[:, 2] * near])[inside]
        places = np.concatenate([shared, places[outside]])
    if len(places) < trail.LEAST:
        raise ValueError("There are too few clear stars to know how the image is trailed" if reference else _TOO_FAR)
    job.progress(0.4)
    job.log(f"Measuring the trail with {len(places)} stars")
    out = []
    pixels, missing = image.levels[0], measured.missing
    for c, plane in enumerate(pixels):
        job.check()
        out.append(_measured(filled_in(plane, missing), missing, places, measured, c, (major, minor), job))
        job.progress(0.4 + 0.6 * (c + 1) / len(pixels))
    course = course_of(np.mean([t.trail.middle for t in out], axis=0))
    if not reference and course.length > _BELIEVED * major:
        raise ValueError(_TOO_FAR)
    job.log(f"Trailed by {course.length:.1f} px at {course.angle:.0f}°. Round stars will be {out[0].trail.goal.width:.1f} px wide")
    return tuple(out)


def _measured(
    plane: Pixels, missing: Missing, places: Numbers, measured: Measured, channel: int, look: tuple[float, float], job: Job
) -> Trailed:
    level, noise = measured.levels[channel], measured.noise(channel)
    usable = (plane < _CLIPPED * plane.max()).astype(np.float32)
    if missing is not None:
        usable[missing] = 0
    behind = local_median(plane, max(10, int(2 * look[0])))
    deviation = deviation_of(plane, level, float(measured.spectra[channel].mean()))
    found = trail.trail_of(plane, behind, usable, places, noise, look, job)
    tables = found.tables()
    stars = places
    for _ in range(2):
        weight = usable / (deviation**2 + (np.float32(0.03) * np.maximum(plane - behind, 0)) ** 2)
        light, error = trail.lights(plane - behind, weight, stars, found, tables, job)
        light = light * smooth_step((light / np.maximum(error, 1e-30) - _KNOWN_FROM) / (_KNOWN_TO - _KNOWN_FROM))
        stars = np.column_stack([places[:, :2], light])
        model = trail.painted(stars, *found.nodes_at(stars), tables, plane.shape)
        clear = 1 - smooth_step((model / deviation - 0.5) / 2)
        behind = filled(local_median(plane - model), clear**4)
    return Trailed(found, stars[stars[:, 2] > 0], tables, found.goal_table())


def _found(one: Named) -> Stars:
    first: ValueError | None = None
    image = one.image
    for halved in range(_HALVES + 1):
        try:
            found = stars_in(one._replace(image=image))
            scale = 2.0**halved
            return found._replace(
                places=found.places * scale, error=found.error * scale, fwhm=found.fwhm * scale,
                width=one.image.shape[2], height=one.image.shape[1],
            )
        except ValueError as err:
            first = first or err
            image = image.with_pixels(halve(image.levels[0]))
    assert first
    raise first


def _stars_of(image: Image) -> Numbers:
    planes = image.grey()
    for halved in range(_HALVES + 1):
        grey, _ = off_zero(planes)
        _, detect, layers = noise_of(image.with_pixels(planes[None]), grey)
        rows, _ = shape.find(grey, layers, detect)
        if len(rows):
            light = rows[:, 4] * rows[:, 2] * rows[:, 3]
            return np.column_stack([rows[:, :2] * 2.0**halved, light])
        planes = halve(planes[None])[0]
    return np.empty((0, 3))


def _covered(transform: Transform, reference: Image, size: tuple[int, ...]) -> NDArray[np.bool_]:
    _, height, width = reference.shape
    seen = reference.levels[0].any(0)
    y, x = np.mgrid[_BLOCK // 4 : height : _BLOCK // 2, _BLOCK // 4 : width : _BLOCK // 2]
    there = seen[y, x]
    at = (transform(np.column_stack([x[there], y[there]]) + 0.5) / _BLOCK).astype(int)
    out = np.zeros((-(-size[0] // _BLOCK), -(-size[1] // _BLOCK)), bool)
    at = at[(at >= 0).all(1) & (at[:, 0] < out.shape[1]) & (at[:, 1] < out.shape[0])]
    out[at[:, 1], at[:, 0]] = True
    return out


def _ratio(mine: Numbers, moved: Numbers, light: Numbers) -> float:
    if not len(mine):
        return 1.0
    brightest = min(len(mine), len(moved), 200)
    return float(np.median(np.sort(mine[:, 2])[-brightest:]) / max(float(np.median(np.sort(light)[-brightest:])), 1e-30))
