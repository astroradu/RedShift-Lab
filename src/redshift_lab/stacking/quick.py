from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryFile
from threading import Lock
from typing import IO, Any, NamedTuple

import numpy as np

from redshift_lab.combine.line import missing_in
from redshift_lab.combine.lrgb import QUICK_STACK, joined
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.mosaic import spread_of
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.store import OpenImage, read_file
from redshift_lab.jobs import Job
from redshift_lab.measure.scan import (
    CLEAR,
    MIN_STARS,
    find_peaks,
    find_stars,
    measure_noise,
    noise_to_detect,
    off_zero,
    robust_mean,
)
from redshift_lab.registration.files import Area
from redshift_lab.registration.quality import brightness, to_compare
from redshift_lab.registration.transform import Points, identity
from redshift_lab.stacking.combine import VERSION, Settings, combine
from redshift_lab.stacking.scale import Light, Numbers, Weighting, weights_of

_PAD = 4
_EVERY = 3
_USUAL_FWHM = 3.0
_USUAL_NOISE = 1e-3
_TIMES = ("EXPTIME", "EXPOSURE")


class _Plane(NamedTuple):
    start: int
    noise: float | None
    fwhm: float | None
    places: Points
    flux: Numbers


class _Source(NamedTuple):
    name: str
    raw: Raw
    linear: bool
    size: tuple[int, int]
    planes: list[_Plane]


def stack(
    entries: Sequence[OpenImage], files: Sequence[Path], weights: Weighting, rejection: bool, job: Job,
    gpu: bool = False,
) -> Raw:
    lock = Lock()
    with TemporaryFile() as f:
        def load(item: OpenImage | Path) -> _Source:
            if isinstance(item, OpenImage):
                return _source(item.name, item.project.raw, item.image, f, lock)
            try:
                project, image = read_file(item)
            except Exception as err:
                raise ValueError(f"{item.name}: {err}") from err
            return _source(item.stem, project.raw, image, f, lock)

        items: list[OpenImage | Path] = [*entries, *files]
        sources: list[_Source] = []
        job.part(0, 0.4)
        for _, source in job.each(load, items):
            if sources and source.size != sources[0].size:
                (h, w), (height, width) = source.size, sources[0].size
                raise ValueError(
                    f"{source.name} is {w} × {h} px, but {sources[0].name} is {width} × {height} px"
                )
            sources.append(source)
            job.progress(len(sources) / len(items))
        f.flush()
        return _stack(sources, f, weights, rejection, job, gpu)


def _source(name: str, raw: Raw, image: Image, f: IO[bytes], lock: Lock) -> _Source:
    planes = []
    for c, plane in enumerate(image.levels[0]):
        noise, fwhm, places, flux = _measure(plane, c if image.filled else None)
        missing = missing_in([plane])
        if missing is not None:
            plane = np.where(missing, np.float32(np.nan), plane)
        padded = np.pad(plane, _PAD, mode="edge")
        with lock:
            start = f.seek(0, 2)
            f.write(padded.data)
        planes.append(_Plane(start, noise, fwhm, places, flux))
    _, height, width = image.shape
    empty = raw._replace(planes=np.empty((0, 0, 0), np.float32))
    return _Source(name, empty, image.linear, (height, width), planes)


def _measure(plane: Pixels, filled: int | None) -> tuple[float | None, float | None, Points, Numbers]:
    none = np.empty((0, 2)), np.empty(0)
    grey, _ = off_zero(np.ascontiguousarray(plane))
    try:
        noise, layers = measure_noise(grey)
        detect = noise
        if filled is not None:
            spread, share = spread_of(filled)
            noise, _ = measure_noise(np.ascontiguousarray(grey[::3, ::3]))
            noise /= float(share * np.sum(np.square(spread))) ** 0.5
            detect = noise_to_detect(noise, spread, share)
    except ValueError:
        return None, None, *none
    stars = find_stars(grey, find_peaks(layers, detect))
    clear = stars[stars[:, 5] > CLEAR]
    if len(clear) < MIN_STARS:
        return noise, None, *none
    return noise, robust_mean(np.sqrt(clear[:, 2] * clear[:, 3])), clear[:, :2], clear[:, 6]


def _stack(sources: list[_Source], f: IO[bytes], weights: Weighting, rejection: bool, job: Job, gpu: bool) -> Raw:
    height, width = sources[0].size
    count = max(len(s.planes) for s in sources)
    channels = []
    for c in range(count):
        planes = [s.planes[min(c, len(s.planes) - 1)] for s in sources]
        channels.append(_lights(planes, height, width, f))
    signals = [_signals([s.planes[min(c, len(s.planes) - 1)] for s in sources]) for c in range(count)]
    if any(s is None for s in signals):
        job.log("Only the skies are matched: too few stars at the same places in all images")
    else:
        channels = [
            [i._replace(signal=s) for i, s in zip(lights, found or [], strict=True)]
            for lights, found in zip(channels, signals, strict=True)
        ]
    each = np.array([weights_of(lights, "optimal") for lights in channels])
    shared = (each / each.sum(axis=1, keepdims=True)).mean(axis=0)
    history = [
        f"Quick stack of {len(sources)} images, weights {weights}, "
        f"rejection {f'{VERSION} normal' if rejection else 'off'}"
    ]
    used = shared if weights == "optimal" else np.full(len(sources), 1 / len(sources))
    history += [f"{s.name}: weight {w:.4f}" for s, w in zip(sources, used, strict=True)]
    for line in history:
        job.log(line)

    out: Pixels = np.empty((count, height, width), np.float32)
    lost = []
    for c, lights in enumerate(channels):
        lights = [i._replace(weight=float(w)) for i, w in zip(lights, shared, strict=True)]
        with job.within(0.4 + 0.6 * c / count, 0.4 + 0.6 * (c + 1) / count):
            if rejection:
                area = Area(x=_PAD, y=_PAD, width=width, height=height)
                result = combine(lights, area, Settings(weights=weights), job, gpu=gpu)
                out[c] = result.pixels
                lost += result.rejected
            else:
                _average(lights, used, out[c], job)
    if rejection:
        job.log(f"Rejected {np.mean(lost):.2%} of the pixels")
    raws = [_without_times(s.raw) for s in sources]
    raw = joined(out, raws, all(s.linear for s in sources), history, False)
    return raw._replace(headers=(*raw.headers, QUICK_STACK, *_total(sources)))


def _lights(planes: list[_Plane], height: int, width: int, f: IO[bytes]) -> list[Light]:
    shape = height + 2 * _PAD, width + 2 * _PAD
    pixels: list[Pixels] = [np.memmap(f, np.float32, "r", p.start, shape) for p in planes]
    inside = np.s_[_PAD:-_PAD:_EVERY, _PAD:-_PAD:_EVERY]
    samples = np.stack([p[inside] for p in pixels])
    common = np.isfinite(samples).all(axis=0)
    skies = [
        float(np.median(s[common])) if common.any() else float(np.nanmedian(s)) if np.isfinite(s).any() else 0.0
        for s in samples
    ]
    noises = _known([p.noise for p in planes], _USUAL_NOISE)
    widths = _known([p.fwhm for p in planes], _USUAL_FWHM)
    transform = identity(*shape[::-1])
    return [
        Light(p, transform, sky, 1.0, noise, noise**2 / max(sky, noise), fwhm)
        for p, sky, noise, fwhm in zip(pixels, skies, noises, widths, strict=True)
    ]


def _known(values: list[float | None], usual: float) -> list[float]:
    known = [v for v in values if v]
    typical = float(np.median(known)) if known else usual
    return [v or typical for v in values]


def _signals(planes: list[_Plane]) -> list[float] | None:
    most = max(planes, key=lambda p: len(p.places))
    order = to_compare(most.flux)
    found = [brightness(most.places[order], most.flux[order], p.places, p.flux) for p in planes]
    signals = [s for s in found if s]
    return signals if len(signals) == len(planes) else None


def _average(lights: list[Light], weights: Numbers, out: Pixels, job: Job) -> None:
    height, width = out.shape
    best = lights[int(np.argmax(weights_of(lights, "optimal")))]
    total, weight = np.zeros((height, width)), np.zeros((height, width))
    for n, (light, w) in enumerate(zip(lights, weights.tolist(), strict=True)):
        job.check()

        def add(y0: int, y1: int, light: Light = light, w: float = w) -> None:
            part = light.pixels[y0 + _PAD : y1 + _PAD, _PAD:-_PAD]
            there = np.isfinite(part)
            total[y0:y1] += np.where(there, (part - light.sky) * (w / light.signal), 0)
            weight[y0:y1] += w * there

        for_rows(height, add)
        job.progress((n + 1) / len(lights))
    covered = weight > 0
    mean = total / np.where(covered, weight, 1) * best.signal + best.sky
    out[:] = np.where(covered, mean, 0)


def _time_of(raw: Raw) -> float | None:
    value: Any = next((v for name, v, _ in raw.headers if name in _TIMES), None)
    return float(value) if isinstance(value, int | float) else None


def _without_times(raw: Raw) -> Raw:
    return raw._replace(headers=tuple(h for h in raw.headers if h[0] not in (*_TIMES, "NCOMBINE")))


def _total(sources: list[_Source]) -> list[tuple[str, Any, str]]:
    times = [t for s in sources if (t := _time_of(s.raw)) is not None]
    exposure = [("EXPTIME", sum(times), "")] if len(times) == len(sources) else []
    return [("NCOMBINE", len(sources), ""), *exposure]
