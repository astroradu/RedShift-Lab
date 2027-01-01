from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine.fit import Numbers, noise_of, sky_levels, slope
from redshift_lab.combine.line import missing_in
from redshift_lab.hdr import kernels
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job

_SAMPLES = 1_500_000
_BINS = 60
_LEAST = 12
_BENT = 0.04
_FADE = (0.6, 0.85)
_AROUND = 2
_ROUNDS = 3
_SAFE = 0.9
_CURVED = 0.2


class Exposure(NamedTuple):
    skies: Numbers
    scales: Numbers
    clips: Numbers
    quality: float


class Merged(NamedTuple):
    order: list[int]
    exposures: list[Exposure]


def measure(images: list[Pixels], job: Job) -> Merged:
    if any(i.shape != images[0].shape for i in images):
        raise ValueError("The exposures must have the same size and the same channels")
    channels = images[0].shape[0]
    missing = missing_in([plane for i in images for plane in i])
    if missing is None:
        missing = np.zeros(images[0].shape[1:], bool)
    skies = np.array([sky_levels([i[c] for i in images], missing, None) for c in range(channels)]).T
    job.progress(0.3)
    step = max(1, int((images[0][0].size / _SAMPLES) ** 0.5))
    kept = ~missing[::step, ::step].ravel()
    parts = [np.stack([p[::step, ::step].ravel()[kept] for p in i]).astype(np.float64) for i in images]
    noises = np.array([[noise_of(p) for p in i] for i in images])
    lights = [np.median(np.sort((p - s[:, None]).mean(axis=0))[-len(p[0]) // 20 :]) for p, s in zip(parts, skies, strict=True)]
    order = [int(i) for i in np.argsort(lights)]
    exposures: list[Exposure] = []
    for at, i in enumerate(order):
        job.check()
        scales, clips = np.ones(channels), np.empty(channels)
        for c in range(channels):
            if at == 0:
                clips[c] = np.inf
                continue
            before = exposures[-1]
            j = order[at - 1]
            onto, clip = _compare(parts[i][c], parts[j][c], skies[i, c], skies[j, c], noises[i, c], noises[j, c], before.clips[c])
            scales[c], clips[c] = onto * before.scales[c], clip
        quality = float(np.mean(1 / (scales * noises[i]) ** 2))
        exposures.append(Exposure(skies[i], scales, clips, quality))
        job.progress(0.3 + 0.7 * (at + 1) / len(order))
    return Merged(order, exposures)


def _compare(long: Numbers, short: Numbers, sky: float, short_sky: float, noise: float, short_noise: float, short_clip: float) -> tuple[float, float]:
    y, x = long - sky, short - short_sky
    top = float(np.percentile(y, 99.999))
    limit = 0.5 * top
    use = (y > 10 * noise) & (short < 0.8 * short_clip)
    factor = 1.0
    for _ in range(_ROUNDS):
        inside = use & (y < _SAFE * limit)
        if inside.sum() < 200:
            raise ValueError("The exposures have too little light in common to compare them")
        u, v = y[inside] / noise, x[inside] / short_noise
        factor = slope(u, v, np.hypot(u, v)) * short_noise / noise
        limit = _bend(y, x / factor, use, top)
    ratio = x / (factor * np.maximum(y, noise))
    faint, bright = (use & (y > a * top) & (y < b * top) for a, b in ((0.05, 0.2), (0.4, 0.6)))
    if min(faint.sum(), bright.sum()) >= 50 and abs(np.median(ratio[faint]) / np.median(ratio[bright]) - 1) > _CURVED:
        raise ValueError("The exposures don't follow each other. Use linear images, before any stretch.")
    return factor, sky + limit


def _bend(y: Numbers, wanted: Numbers, use: NDArray[np.bool_], top: float) -> float:
    low = top * 0.02
    edges = np.geomspace(low, max(float(wanted[use].max()), 1.01 * low), _BINS + 1)
    place = np.digitize(wanted, edges) - 1
    limit = np.inf
    for k in range(_BINS - 1, -1, -1):
        inside = use & (place == k)
        if inside.sum() < _LEAST:
            continue
        if float(np.median(y[inside] / wanted[inside])) >= 1 - _BENT:
            break
        limit = float(edges[k])
    return min(limit, top) if np.isfinite(limit) else 1.02 * float(y.max())


def merge(images: list[Pixels], m: Merged, job: Job) -> Pixels:
    first = m.exposures[0]
    total: Pixels = np.zeros_like(images[0])
    weight: Pixels = np.zeros(images[0].shape[1:], np.float32)
    best = max(e.quality for e in m.exposures)
    for at, (i, e) in enumerate(zip(m.order, m.exposures, strict=True)):
        job.check()
        pixels = images[i]
        share = _unclipped(pixels, e) if at else None
        w0 = np.float32(e.quality / best)

        def add(a: int, b: int, pixels: Pixels = pixels, e: Exposure = e, share: Pixels | None = share, w0: np.float32 = w0) -> None:
            part = pixels[:, a:b]
            there = (part != 0).any(axis=0)
            w = there * (w0 * share[a:b] if share is not None else max(w0, np.float32(1e-6)))
            for c in range(len(part)):
                total[c, a:b] += w * (part[c] - np.float32(e.skies[c])) * np.float32(e.scales[c])
            weight[a:b] += w

        for_rows(len(weight), add)
        job.progress((at + 1) / len(m.order))

    def finish(a: int, b: int) -> None:
        w = weight[a:b]
        there = w > 0
        for c in range(len(total)):
            total[c, a:b] = np.where(there, total[c, a:b] / np.where(there, w, 1) + np.float32(first.skies[c]), 0)

    for_rows(len(weight), finish)
    return total


def _unclipped(pixels: Pixels, e: Exposure) -> Pixels:
    height, width = pixels.shape[1:]
    level: Pixels = np.empty((height, width), np.float32)

    def near(a: int, b: int) -> None:
        above = [(p[a:b] - np.float32(s)) / np.float32(c - s) for p, s, c in zip(pixels, e.skies, e.clips, strict=True)]
        np.max(above, axis=0, out=level[a:b])

    for_rows(height, near)
    top: Pixels = np.empty_like(level)
    for_rows(height, lambda a, b: kernels.highest(level, _AROUND, top, a, b))
    low, high = _FADE

    def fade(a: int, b: int) -> None:
        t = np.clip((np.float32(high) - top[a:b]) / np.float32(high - low), 0, 1)
        top[a:b] = t * t * (3 - 2 * t)

    for_rows(height, fade)
    return top
