from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine import fit
from redshift_lab.combine.line import Line
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.previews import Area
from redshift_lab.imaging.store import OpenImage
from redshift_lab.jobs import Job
from redshift_lab.registration.match import nearest_pairs
from redshift_lab.starcolour import bands, gaia, sky
from redshift_lab.starcolour.green import calmed
from redshift_lab.starcolour.settings import StarColour
from redshift_lab.stars import model
from redshift_lab.stars.model import Colours, painted_hues, recoloured

type Numbers = NDArray[np.float64]

LEAST_STARS = 12
_LEAST_SPECTRA = 30
_SURE = 0.05
_ODD = 1.0
_UNKNOWN = (0.03, 0.12)
_ALIKE = 0.6
_HOTTEST = -0.6
_COOL = (0.7, 2.0)
_NATURAL = StarColour.model_construct(filters="broadband", camera="mono", bands=((590, 690), (490, 580), (420, 510)))


class Measured(NamedTuple):
    stars: Colours
    known: NDArray[np.bool_]
    gaia: Numbers
    colours: Numbers
    spectra: Numbers
    skies: Numbers

    @property
    def deviation(self) -> float:
        return self.stars.deviation


class Fit(NamedTuple):
    gains: Numbers
    stars: int
    error: float
    colours: Numbers
    off: Numbers


def measure(entry: OpenImage, job: Job) -> Measured:
    image = entry.image
    if image.shape[0] != 3:
        raise ValueError("This needs a colour image. Combine the channels first.")
    solution = entry.project.solution
    if not solution:
        raise ValueError("Solve this image first, so that its stars can be found in Gaia's catalogue.")
    with job.within(0, 0.5):
        stars = model.measure(image, job)
    wcs, corner = solution["wcs"], entry.corner
    _, height, width = image.shape
    field = gaia.around(*sky.field_of(wcs, corner, width, height), int(1.5 * len(stars.places)), job)
    if len(field.spectra) < _LEAST_SPECTRA:
        raise ValueError("Gaia has too few spectra of this part of the sky")
    job.check()
    job.log("Finding Gaia's stars in the image")
    known, colour = _matched(stars, field.stars, wcs, corner, (image.year or field.epoch) - field.epoch)
    job.log(f"{int(known.sum())} of {len(known)} stars are in Gaia's catalogue")
    missing = stars.missing if stars.missing is not None else np.zeros((height, width), bool)
    skies = fit.sky_levels(list(image.levels[0]), missing, 1 / stars.gains)
    job.progress(1)
    return Measured(stars, known, colour, field.colours, field.spectra, np.array(skies))


def _matched(
    stars: Colours, catalogue: Numbers, wcs: dict[str, Any], corner: tuple[int, int], years: float
) -> tuple[NDArray[np.bool_], Numbers]:
    ra, dec = sky.moved(catalogue, years)
    places = sky.to_image(wcs, ra, dec) - np.array(corner)
    inside = np.isfinite(places).all(1)
    places, catalogue = places[inside], catalogue[inside]
    light = stars.fluxes.mean(1)
    top = np.argsort(-light)[:300]
    bright = np.argsort(catalogue[:, 4])[:600]
    reach = max(stars.width, 2.0)
    mine, theirs = nearest_pairs(stars.places[top], places[bright], 2 * reach)
    if len(mine) >= LEAST_STARS:
        places = places + np.median(stars.places[top][mine] - places[bright][theirs], axis=0)
    mine, theirs = nearest_pairs(stars.places, places, reach)
    known, colour = np.zeros(len(light), bool), np.zeros(len(light))
    if not len(mine):
        return known, colour
    apart = -2.5 * np.log10(np.maximum(light[mine], 1e-12)) - catalogue[theirs, 4]
    clear = (stars.error[mine] < _SURE) & ~stars.clipped[mine]
    odd = np.abs(apart - np.median(apart[clear] if clear.any() else apart)) > _ODD
    fine = ~odd | stars.clipped[mine]
    known[mine[fine]] = True
    colour[mine[fine]] = catalogue[theirs[fine], 5]
    return known, colour


def expected(colours: Numbers, spectra: Numbers, response: Numbers, wanted: Numbers) -> Numbers:
    light = bands.recorded(spectra, response)
    good = (light > 0).all(1)
    colours, logs = colours[good], np.log(light[good])
    logs -= logs.mean(1, keepdims=True)
    order = np.argsort(colours)
    groups = np.array_split(order, min(max(len(order) // 12, 3), 24))
    at = np.array([np.median(colours[g]) for g in groups])
    values = np.stack([np.median(logs[g], axis=0) for g in groups])
    out: Numbers = np.stack([np.interp(wanted, at, v) for v in values.T], 1)
    near = at < at[0] + _ALIKE
    if near.sum() > 1:
        slope = np.polyfit(at[near], values[near], 1)[0]
        out += np.minimum(np.maximum(wanted, _HOTTEST) - at[0], 0)[:, None] * slope
    return out


def fitted(measured: Measured, settings: StarColour) -> Fit:
    stars = measured.stars
    use = measured.known & ~stars.clipped & (stars.error < _SURE) & (stars.fluxes > 0).all(1)
    colours, spectra = measured.colours, measured.spectra
    if settings.filters == "narrowband":
        use &= (measured.gaia > _COOL[0]) & (measured.gaia < _COOL[1])
        smooth = (colours > _COOL[0]) & (colours < _COOL[1])
        colours, spectra = colours[smooth], spectra[smooth]
    if use.sum() < LEAST_STARS or len(colours) < LEAST_STARS:
        raise ValueError(f"Only {int(use.sum())} stars can be compared with Gaia, and {LEAST_STARS} are needed")
    should = expected(colours, spectra, bands.responses(settings), measured.gaia[use])
    shown = np.log(stars.fluxes[use])
    apart = should - (shown - shown.mean(1, keepdims=True))
    if settings.filters == "narrowband":
        middle = np.median(apart, axis=0)
        off = apart - middle
    else:
        middle, off = _at(measured.gaia[use], apart, _colour_of_white(measured, settings))
    error = 1.2533 * 1.4826 * np.median(np.abs(off), axis=0).max() / use.sum() ** 0.5
    gains = np.exp(middle) / bands.white(settings)
    return Fit(gains / gains.mean(), int(use.sum()), float(error), measured.gaia[use], middle - apart)


def _colour_of_white(measured: Measured, settings: StarColour) -> float:
    white = np.log(bands.white(settings))
    low, high = (float(v) for v in np.percentile(measured.colours, [2, 98]))
    tried = np.linspace(low, high, 200)
    looks = expected(measured.colours, measured.spectra, bands.responses(settings), tried)
    return float(tried[np.argmin(np.square(looks - (white - white.mean())).sum(1))])


def _at(colours: Numbers, apart: Numbers, wanted: float) -> tuple[Numbers, Numbers]:
    wanted = float(np.clip(wanted, *np.percentile(colours, [5, 95])))
    terms = np.stack([np.ones_like(colours), colours - wanted], 1)
    line = np.stack([np.median(apart, axis=0), np.zeros(3)])
    for _ in range(20):
        off = apart - terms @ line
        typical = max(1.4826 * float(np.median(np.abs(off))), 1e-6)
        weights = 1 / (1 + (np.square(off).sum(1) / (2 * typical) ** 2))
        heavy = terms * weights[:, None]
        line = np.linalg.solve(heavy.T @ terms + np.diag([0, 1e-9]), heavy.T @ apart)
    return line[0], apart - terms @ line


def _balance(measured: Measured, settings: StarColour, found: Fit) -> tuple[Numbers, Numbers]:
    skies = measured.skies * found.gains
    return (skies.mean() - skies if settings.neutral else np.zeros(3)), found.gains


def lines(measured: Measured, settings: StarColour) -> list[Line]:
    found = _balance(measured, settings, fitted(measured, settings))
    return [Line(float(offset), float(gain)) for offset, gain in zip(*found, strict=True)]


def removed(image: Image, measured: Measured, settings: StarColour, job: Job, area: Area | None = None) -> Pixels:
    pixels, stars = image.levels[0], measured.stars
    found = fitted(measured, settings)
    listed = ", ".join(f"{name} {gain:.3f}" for name, gain in zip("RGB", found.gains, strict=True))
    job.log(f"Compared {found.stars} stars with Gaia: {listed}, known to {found.error:.1%}")
    offsets, gains = _balance(measured, settings, found)
    out = _lines(pixels, offsets, gains)
    job.check()
    job.progress(0.3)
    if settings.tint and measured.known.any():
        job.log("Giving stars without a colour the one Gaia measured")
        hues, weights = _tints(measured, settings)
        hue, share = painted_hues(stars, hues, weights)
        weight = np.float32(settings.tint) * stars.covered * share
        out = recoloured(out, _lines(stars.behind, offsets, gains), hue, weight, np.ones(3))
    job.check()
    job.progress(0.6)
    if settings.green:
        job.log("Taking out green and magenta noise")
        out = calmed(out, stars.missing, settings.green)
    gone: Pixels = pixels - out
    if stars.missing is not None:
        gone[:, stars.missing] = 0
    job.progress(1)
    x, y, w, h = area or (0, 0, *pixels.shape[:0:-1])
    return gone[:, y : y + h, x : x + w]


def _tints(measured: Measured, settings: StarColour) -> tuple[Numbers, Numbers]:
    natural = _NATURAL if settings.filters == "narrowband" else settings
    response = bands.responses(natural)
    logs = expected(measured.colours, measured.spectra, response, measured.gaia)
    hues = np.exp(logs) / bands.natural_white(settings.white, response)
    hues /= hues.mean(1, keepdims=True)
    if settings.every or settings.filters == "narrowband":
        return hues, measured.known.astype(np.float64)
    low, high = _UNKNOWN
    unknown = np.where(measured.stars.clipped, 1, np.clip((measured.stars.error - low) / (high - low), 0, 1))
    return hues, unknown * measured.known


def _lines(planes: Pixels, offsets: Numbers, gains: Numbers) -> Pixels:
    out: Pixels = np.empty_like(planes)

    def work(y0: int, y1: int) -> None:
        for plane, to, offset, gain in zip(planes, out, offsets, gains, strict=True):
            to[y0:y1] = plane[y0:y1] * np.float32(gain) + np.float32(offset)

    for_rows(planes.shape[1], work)
    return out
