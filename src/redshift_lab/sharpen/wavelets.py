from typing import NamedTuple

import numpy as np

from redshift_lab.combine.line import missing_in
from redshift_lab.denoise.noise import Level, Missing, Spectrum
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.masking.make import _smoothed
from redshift_lab.sharpen import gate
from redshift_lab.sharpen.deconvolve import LEAST, filled_in, noise_in, stars_in
from redshift_lab.sharpen.gate import Numbers
from redshift_lab.sharpen.settings import LAYERS, Wavelets
from redshift_lab.sharpen.shape import Plane
from redshift_lab.sharpen.split import deviation_of, model_in, split

_MARGIN = 192
_STRONG = 0.98


class Aware(NamedTuple):
    levels: tuple[Level, ...]
    spectra: Spectrum
    spectrum: Spectrum
    strong: Numbers
    stars: tuple[Plane, ...]
    noise: tuple[float, ...]


class Measured(NamedTuple):
    missing: Missing
    deviation: float
    aware: Aware | None


def measure(image: Image, job: Job, unstretched: Image | None = None) -> Measured:
    pixels = image.levels[0]
    if min(pixels.shape[1:]) < LEAST:
        raise ValueError(f"The image must be at least {LEAST} px wide and high")
    missing = missing_in(list(pixels))
    job.log("Measuring the noise")
    try:
        levels, spectra = noise_in(pixels, missing)
    except ValueError as err:
        job.log(f"{err}: every structure counts as real")
        return Measured(missing, 1e-6, None)
    job.progress(0.4)
    bright = _bright(pixels, levels, missing)
    _, (spectrum,) = (levels, spectra) if len(pixels) == 1 else noise_in(bright[None], missing)
    if len(pixels) > 1:
        spectrum = spectrum * Level.of(bright, missing).variance
    job.progress(0.6)
    job.log("Measuring the stars")
    noises = _deviations(levels, spectra)
    source = unstretched or image
    if source is not image:
        try:
            noises = _deviations(*noise_in(source.levels[0], missing_in(list(source.levels[0]))))
        except ValueError:
            source = image
    try:
        stars = stars_in(source, job)
    except ValueError:
        stars = None
    if stars is None:
        job.log("Too few clear stars to know their shape: only what stands out sharply is left as it is")
        stars, noises = (), ()
    job.progress(0.9)
    aware = Aware(levels, spectra, spectrum, np.ones(LAYERS), stars, noises)
    height, width = bright.shape
    job.log(f"{max((len(plane.stars) for plane in stars), default=0)} stars stay as they are")
    sky, _ = _split(pixels, aware, missing, (0, 0, width, height))
    layers, _ = gate.layers_of(_mean(sky, levels), LAYERS, _smoothed)
    by_noise, by_structure = _expected(spectrum)
    real = gate.evidence(layers, by_noise, by_structure, _smoothed)
    strong = np.array([np.quantile(r[::5, ::5], _STRONG) for r in real])
    job.progress(1)
    return Measured(missing, min(_deviations(levels, spectra)), aware._replace(strong=np.maximum(strong, by_noise)))


def _deviations(levels: tuple[Level, ...], spectra: Spectrum) -> tuple[float, ...]:
    return tuple(float((i.variance * s.mean()) ** 0.5) for i, s in zip(levels, spectra, strict=True))


def removed(image: Image, measured: Measured, settings: Wavelets, job: Job, area: Area | None = None) -> Pixels:
    pixels = image.levels[0]
    _, height, width = pixels.shape
    x, y, w, h = area or (0, 0, width, height)
    x0, y0 = max(x - _MARGIN, 0), max(y - _MARGIN, 0)
    part = np.s_[y0 : y + h + _MARGIN, x0 : x + w + _MARGIN]
    before = pixels[(slice(None), *part)]
    missing = None if measured.missing is None else measured.missing[part]
    planes = np.stack([filled_in(plane, missing) for plane in before])
    gains = np.array(settings.gains)
    if settings.aware and measured.aware:
        out = _aware(planes, measured.aware, missing, (x0, y0, planes.shape[2], planes.shape[1]), gains, settings.caution, job)
    else:
        out = np.stack([-_boosted(plane, gains, None) for plane in planes])
    if missing is not None:
        out[:, missing] = 0
    job.progress(1)
    result: Pixels = np.ascontiguousarray(out[:, y - y0 : y - y0 + h, x - x0 : x - x0 + w])
    return result


def _aware(
    planes: Pixels, aware: Aware, missing: Missing, place: tuple[int, int, int, int], gains: Numbers, caution: float, job: Job
) -> Pixels:
    sky, covered = _split(planes, aware, missing, place)
    job.progress(0.3)
    layers, _ = gate.layers_of(_mean(sky, aware.levels), LAYERS, _smoothed)
    by_noise, by_structure = _expected(aware.spectrum)
    real = gate.evidence(layers, by_noise, by_structure, _smoothed)
    job.check()
    job.progress(0.5)
    shares: list[Pixels] = []
    floor = gate.floor_of(caution)
    for j, gain in enumerate(gains):
        share = gate.share(real[j], by_noise[j], floor) ** np.float32(1 + 2 * caution)
        if gain < 0:
            shares.append(1 - share)
        else:
            strength = np.maximum(real[j], 0) / np.float32(aware.strong[j])
            shares.append((share / np.sqrt(1 + strength)).astype(np.float32))
    out = np.empty_like(planes)
    for c, (plane, level) in enumerate(zip(sky, aware.levels, strict=True)):
        job.check()
        even = level.even(plane)
        out[c] = plane - level.back(even + _boosted(even, gains, shares) * (1 - covered))
        job.progress(0.5 + 0.5 * (c + 1) / len(planes))
    return out


def _boosted(plane: Pixels, gains: Numbers, shares: list[Pixels] | None) -> Pixels:
    out = np.zeros_like(plane)
    last = int(np.flatnonzero(gains)[-1]) + 1 if gains.any() else 0
    for j, layer in enumerate(gate.layers_of(plane, last, _smoothed)[0]):
        if gains[j]:
            out += np.float32(gains[j]) * (layer if shares is None else layer * shares[j])
    return out


def _split(planes: Pixels, aware: Aware, missing: Missing, place: tuple[int, int, int, int]) -> tuple[Pixels, Pixels]:
    height, width = planes.shape[1:]
    zones: Pixels = np.zeros((height, width), np.float32)
    for stars, noise in zip(aware.stars, aware.noise, strict=True):
        zones = np.maximum(zones, model_in(stars, place, noise) / np.float32(noise))
    sky = np.empty_like(planes)
    covered: Pixels = np.zeros((height, width), np.float32)
    for c, (plane, level, spectrum) in enumerate(zip(planes, aware.levels, aware.spectra, strict=True)):
        deviation = deviation_of(plane, level, float(spectrum.mean()))
        parts = split(plane, None, zones, deviation, missing, level.sky, float(plane.max()))
        sky[c] = parts.sky
        covered = np.maximum(covered, parts.covered)
    return sky, covered


def _mean(planes: Pixels, levels: tuple[Level, ...]) -> Pixels:
    out: Pixels = np.mean([level.even(plane) for level, plane in zip(levels, planes, strict=True)], axis=0)
    return out


def _bright(planes: Pixels, levels: tuple[Level, ...], missing: Missing) -> Pixels:
    return _mean(np.stack([filled_in(plane, missing) for plane in planes]), levels)


def _expected(spectrum: Spectrum) -> tuple[Numbers, Numbers]:
    size = 512
    seen = gate.filters((size, size), LAYERS)
    noise, structure = gate.powers((size, size), spectrum)
    return gate.in_layers(noise, seen, size), gate.in_layers(structure, seen, size)
