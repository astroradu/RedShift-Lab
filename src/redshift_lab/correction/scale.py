from typing import Any

import numpy as np
from numpy.typing import NDArray

from redshift_lab.correction.surface import Surface, even, terms
from redshift_lab.imaging.redshift import read_redshift
from redshift_lab.integration.results import CalibratedLight
from redshift_lab.jobs import Job
from redshift_lab.registration.common import backwards
from redshift_lab.registration.files import Area
from redshift_lab.registration.match import nearest_pairs
from redshift_lab.registration.quality import comparable, numbers_of
from redshift_lab.registration.transform import Points
from redshift_lab.stacking.scale import Numbers

LEAST = 50
_HIGHEST = 3
_COMPARED = 3000
_TOO_BRIGHT = 20
_MATCH = 0.8
_SEEN = 0.6
_FOLDS = 8
_AS_GOOD = 1.003
_CLIP = 3.5


def star_scales(
    lights: list[CalibratedLight], job: Job, colour: int | None = None
) -> tuple[list[Surface], int]:
    found, size = comparable(lights)
    whole = Area(x=0, y=0, width=size[0], height=size[1])
    stars = []
    def one_of(light: Any) -> Any:
        return numbers_of(read_redshift(light.path).raw, light, whole, size, colour)

    for _, one in job.each(one_of, found):
        stars.append(one)
        job.progress(len(stars) / len(lights))
    most = max(range(len(stars)), key=lambda i: len(stars[i].places))
    order = np.argsort(-stars[most].flux)
    order = order[min(_TOO_BRIGHT, len(order) // 10) : _COMPARED]
    if not len(order):
        return [even() for _ in lights], 0
    places = backwards(found[most].transform, *size)(stars[most].places[order])
    ratios = np.full((len(lights), len(places)), np.nan)
    for i, (light, one) in enumerate(zip(found, stars, strict=True)):
        quality = lights[i].quality
        signal = quality.of(colour).signal if quality else None
        assert signal
        mine, theirs = nearest_pairs(light.transform(places), one.places, _MATCH)
        ratios[i, mine] = np.log(one.flux[theirs] / signal)
    often = np.isfinite(ratios).sum(axis=0) >= max(_SEEN * len(lights), 1)
    ratios, places = ratios[:, often], places[often]
    if not len(places):
        return [even() for _ in lights], 0
    ratios -= np.nanmedian(ratios, axis=0)
    out = []
    for light, own in zip(found, ratios, strict=True):
        there = np.isfinite(own)
        on_light = light.transform(places[there])
        out.append(fit_scale(on_light, own[there], light.width, light.height))
    return out, int(np.isfinite(ratios).sum(axis=1).min())


def fit_scale(places: Points, ratios: Numbers, width: int, height: int) -> Surface:
    if len(ratios) < LEAST:
        return even(float(np.median(ratios)) if len(ratios) else 0.0)
    rows = terms(places, _HIGHEST, width, height)
    for _ in range(3):
        off = ratios - rows @ _factors(rows, ratios)
        off -= np.median(off)
        good = np.abs(off) <= _CLIP * 1.4826 * np.median(np.abs(off))
        rows, ratios, places = rows[good], ratios[good], places[good]
    fold = np.random.default_rng(0).permutation(len(ratios)) % _FOLDS
    missed = []
    for order in range(_HIGHEST + 1):
        some = terms(places, order, width, height)
        total = 0.0
        for n in range(_FOLDS):
            factors = _factors(some[fold != n], ratios[fold != n])
            total += float(((ratios[fold == n] - some[fold == n] @ factors) ** 2).sum())
        missed.append(total)
    order = next(i for i, m in enumerate(missed) if m <= _AS_GOOD * min(missed))
    factors = _factors(terms(places, order, width, height), ratios)
    return Surface(order=order, factors=factors.tolist())


def _factors(rows: NDArray[Any], values: Numbers) -> Numbers:
    out: Numbers = np.linalg.lstsq(rows, values)[0]
    return out
