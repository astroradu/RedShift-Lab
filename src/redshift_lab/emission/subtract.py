from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine import kernels as light
from redshift_lab.combine.fit import Numbers, growth, noise_of, sky_levels, slope
from redshift_lab.combine.line import missing_in
from redshift_lab.emission import kernels, shape
from redshift_lab.hdr.kernels import highest
from redshift_lab.imaging.image import Pixels, halve
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.masking.make import blur
from redshift_lab.registration.align import Stars
from redshift_lab.sharpen.split import filled, smooth_step

LEAST_STARS = 12
_RADIUS = 1.5
_CLEAR = 15.0
_CLIPPED = 0.7
_BROKEN = 0.03
_WIDEST = 60
_STEEP = 0.85


class Measured(NamedTuple):
    narrow: Pixels
    alike: Pixels | None
    broads: list[Pixels]
    sky: float
    noise: float
    scales: list[float]
    stars: int
    error: float
    places: Numbers
    radii: Numbers
    burned: Pixels
    missing: NDArray[np.bool_] | None
    matched: bool


def measure(planes: list[Pixels], stars: list[Stars | None], match_stars: bool, job: Job) -> Measured:
    narrow, *broads = planes
    missing = missing_in(planes)
    gone = np.zeros(narrow.shape, bool) if missing is None else missing
    places = _places(stars)
    widths = [s.fwhm for s in stars if s] or [3.0]
    radius = max(_RADIUS * max(widths), 2.0)
    tops = [_top(p) for p in planes]
    good, flux = _light(planes, gone, places, radius, tops)
    alike, matched = None, False
    if match_stars and good.sum() >= shape.LEAST and all(stars):
        known = [s.fwhm for s in stars if s]
        goal = int(np.argmax(known))
        sames = list(planes)
        for i, plane in enumerate(planes):
            job.check()
            if i == goal:
                continue
            job.log("Matching the shape of the stars")
            taps = shape.matching(plane, planes[goal], places[good], flux[[i, goal]][:, good], known[goal])
            if taps is not None:
                sames[i], matched = shape.apply(plane, taps), True
            job.progress(0.5 * (i + 1) / len(planes))
        broads = sames[1:]
        alike = sames[0] if sames[0] is not narrow else None
        good, flux = _light([sames[0], *broads], gone, places, radius, tops, blurred=not matched)
    job.check()
    skies = sky_levels([narrow, *broads], gone, None)
    scales, count, error = _scales(alike if alike is not None else narrow, broads, skies, flux[:, good], job)
    above = [((b - np.float32(sky)) * np.float32(s)).astype(np.float32) for b, sky, s in zip(broads, skies[1:], scales, strict=True)]
    above = [_calm(a, noise_of(a)) for a in above]
    noise = noise_of(narrow - sum(above))
    job.progress(0.8)
    whole: Pixels = np.add.reduce(above) if above else np.zeros_like(narrow)
    radii: Numbers = np.zeros(len(places))
    for_rows(len(places), lambda a, b: kernels.discs(whole, places, noise / _BROKEN, _WIDEST, radii, a, b))
    radii = np.where(radii > 0, radii + 1, 0)
    job.progress(1)
    return Measured(narrow, alike, above, skies[0], noise, scales, count, error, places, radii, _burned(planes, tops, skies, max(widths)), missing, matched)


def _places(stars: list[Stars | None]) -> Numbers:
    found = next((s for s in stars[1:] if s), None)
    return found.places if found else np.empty((0, 2))


def _burned(planes: list[Pixels], tops: list[float], skies: list[float], fwhm: float) -> Pixels:
    clipped: Pixels = np.zeros_like(planes[0])
    steps = int(np.ceil(_RADIUS * fwhm))
    for plane, top, sky in zip(planes, tops, skies, strict=True):
        bright = 0.95 * top
        kernels.mark_stars(plane, bright, sky + _STEEP * (bright - sky), steps, clipped)
    out: Pixels = np.empty_like(clipped)
    for_rows(len(out), lambda a, b: highest(clipped, int(np.ceil(1.5 * fwhm)), out, a, b))
    return blur(out, 1.0)


def _top(plane: Pixels) -> float:
    return min(float(plane.max()), 1.0)


def _light(planes: list[Pixels], gone: NDArray[np.bool_], places: Numbers, radius: float, tops: list[float], blurred: bool = True) -> tuple[NDArray[np.bool_], Numbers]:
    if not len(places):
        return np.zeros(0, bool), np.empty((len(planes), 0))
    rows = np.empty((len(planes), len(places), light.STAR))
    for plane, out in zip(planes, rows, strict=True):
        for_rows(len(places), lambda a, b, p=plane, o=out: light.photometry(p, gone, places, radius, o, a, b))
    flux, wide, noise, peak = np.moveaxis(rows, 2, 0)
    good = np.isfinite(flux).all(axis=0) & (noise > 0).all(axis=0)
    good &= (peak < _CLIPPED * np.array(tops)[:, None]).all(axis=0)
    good[good] = (flux[:, good] / noise[:, good]).min(axis=0) > _CLEAR
    if blurred and good.sum() >= LEAST_STARS:
        flux = flux * growth(flux[:, good], wide[:, good], noise[:, good])[:, None]
    return good, flux


def _scales(narrow: Pixels, broads: list[Pixels], skies: list[float], flux: Numbers, job: Job) -> tuple[list[float], int, float]:
    count = flux.shape[1]
    if count < LEAST_STARS:
        job.log(f"Only {count} stars can be compared. The scale comes from where the line is faintest.")
        found = [_faintest(narrow - np.float32(skies[0]), b - np.float32(s)) for b, s in zip(broads, skies[1:], strict=True)]
        return [f / len(found) for f in found], 0, 0.1
    y = flux[0]
    singles = [slope(b / np.median(b), y / np.median(y)) * float(np.median(y) / np.median(b)) for b in flux[1:]]
    scales = singles
    if len(broads) == 2:
        scales = _both(y, flux[1:], singles)
    model = np.array(scales) @ flux[1:]
    apart = np.abs(y / np.maximum(model, 1e-12) - 1)
    error = 1.25 * 1.48 * float(np.median(apart)) / count**0.5
    job.log(f"Compared {count} stars, the scale is known to {error:.1%}")
    return [float(s) for s in scales], count, error


def _both(y: Numbers, x: Numbers, singles: list[float]) -> list[float]:
    trust = np.ones(len(y))
    found = np.array(singles) / 2
    for _ in range(15):
        w = trust / y**2
        a, b = (x * w) @ x.T, (x * w) @ y
        found = np.linalg.solve(a + 1e-9 * np.trace(a) * np.eye(2), b)
        if found.min() < 0:
            keep = int(np.argmax(found))
            return [singles[i] if i == keep else 0.0 for i in range(2)]
        off = np.abs(found @ x / y - 1)
        trust = 1 / np.maximum(off / (1.5 * max(float(np.median(off)), 1e-6)), 1)
    return [float(f) for f in found]


def _faintest(narrow: Pixels, broad: Pixels) -> float:
    y, x = narrow[None], broad[None]
    for _ in range(2):
        y, x = halve(y), halve(x)
    noise = noise_of(x)
    use = (x > 30 * noise) & (x < 0.5 * float(x.max())) & (y > 30 * noise_of(y))
    if use.sum() < 200:
        raise ValueError("Too few stars, and too little light besides them, to measure the continuum")
    return float(np.percentile(y[use] / x[use], 3))


def _calm(above: Pixels, noise: float) -> Pixels:
    smooth = blur(above, 2.0)
    detail = above - smooth
    share = smooth_step((blur(np.abs(detail), 1.0) / np.float32(noise) - 1.0) / 1.0)
    out: Pixels = smooth + detail * share
    return out


def line_of(m: Measured, strength: float, clean: float) -> Pixels:
    narrow, whole = m.narrow, np.add.reduce(m.broads)
    if m.alike is not None:
        near: Pixels = np.zeros_like(narrow)
        for_rows(len(near), lambda a, b: kernels.paint(m.places, 1.5 * m.radii, near, a, b))
        narrow = narrow + near * (m.alike - narrow)
    out: Pixels = narrow - np.float32(strength) * whole
    if clean > 0:
        out = _cleaned(out, m, clean)
    lift = np.float32(max(5 * m.noise - m.sky, 0))
    out += lift
    if m.missing is not None:
        out[m.missing] = 0
    return out


def _cleaned(out: Pixels, m: Measured, clean: float) -> Pixels:
    covered: Pixels = np.zeros_like(out)
    for_rows(len(out), lambda a, b: kernels.paint(m.places, m.radii, covered, a, b))
    np.maximum(covered, m.burned, out=covered)
    if m.missing is not None:
        covered[m.missing] = 1
    around = filled(out, 1 - covered)
    left: Numbers = np.zeros(len(m.places))
    for_rows(len(left), lambda a, b: kernels.leftover(out, around, m.places, m.radii, left, a, b))
    broken = left > 1.3 * m.noise
    radii = np.where(broken, m.radii, 0)
    covered[:] = m.burned
    for_rows(len(out), lambda a, b: kernels.paint(m.places, radii, covered, a, b))
    grain = np.random.default_rng(1).standard_normal(out.shape, np.float32) * np.float32(m.noise)
    result: Pixels = out + covered * np.float32(clean) * (around + grain - out)
    return result
