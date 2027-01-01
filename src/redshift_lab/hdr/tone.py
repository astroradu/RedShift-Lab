from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from redshift_lab.combine.fit import noise_of, sky_levels
from redshift_lab.combine.line import missing_in
from redshift_lab.hdr import kernels
from redshift_lab.hdr.settings import Tone
from redshift_lab.imaging.image import Pixels, halve
from redshift_lab.imaging.parallel import for_rows

REACH = 0.7
_SMALLEST = 4
_SOFT = 6.0
_RAISE = 0.6
_ENDS = (10, 99.98)
_MEASURED = 700
_KNEE = 0.85
_COLOUR = 0.7
_MOST = 24


def local(light: Pixels, large: float, detail: float, noise: Callable[[float], float], check: Callable[[], None]) -> Pixels:
    guides = [light]
    while min(guides[-1].shape) > _SMALLEST:
        guides.append(_reduced(guides[-1]))
    out = [np.zeros_like(g) for g in guides[:-1]]
    low, high = float(light.min()), float(light.max())
    count = min(max(int(np.ceil((high - low) / REACH)) + 1, 2), _MOST)
    step = max((high - low) / (count - 1), 1e-6)
    seen = np.empty_like(light)
    for k in range(count):
        check()
        middle = low + k * step
        for_rows(len(light), lambda a, b, m=middle: kernels.remap(light, m, REACH, detail, large, 2 * noise(m), seen, a, b))
        fine = seen
        for guide, to in zip(guides, out, strict=False):
            small = _reduced(fine)
            for_rows(len(to), lambda a, b, f=fine, s=small, g=guide, t=to, k=k: kernels.add_share(f, s, g, low, step, k, count - 1, t, a, b))
            fine = small
    result = np.empty_like(guides[-1])
    kernels.remap(guides[-1], float(np.median(guides[-1])), REACH, 1.0, large, 0.0, result, 0, len(result))
    for fine in reversed(out):
        for_rows(len(fine), lambda a, b, s=result, f=fine: kernels.add_enlarged(s, f, a, b))
        result = fine
    return result


def _reduced(src: Pixels) -> Pixels:
    out: Pixels = np.empty(((src.shape[0] + 1) // 2, (src.shape[1] + 1) // 2), np.float32)
    for_rows(len(out), lambda a, b: kernels.reduce(src, out, a, b))
    return out


class Levels(NamedTuple):
    skies: list[float]
    noise: float


def levels_of(pixels: Pixels) -> Levels:
    missing = missing_in(list(pixels))
    if missing is None:
        missing = np.zeros(pixels.shape[1:], bool)
    skies = sky_levels(list(pixels), missing, None)
    return Levels(skies, noise_of(pixels.mean(axis=0, dtype=np.float32)))


def finish(pixels: Pixels, levels: Levels, tone: Tone, noise: float, check: Callable[[], None]) -> Pixels:
    height, width = pixels.shape[1:]
    skies = np.array(levels.skies, np.float32)[:, None, None]
    unit = np.float32(_SOFT * levels.noise * 4.0**-tone.faint)
    light: Pixels = np.empty((height, width), np.float32)

    def read(a: int, b: int) -> None:
        light[a:b] = np.arcsinh(np.maximum((pixels[:, a:b] - skies).mean(axis=0), -unit) / unit)

    for_rows(height, read)
    check()
    noise /= float(unit)
    done = local(light, 1 - tone.compression, 1 - _RAISE * tone.detail, lambda e: noise / float(np.cosh(e)), check)
    seen = pixels.any(axis=0)
    small, there = done[None], seen
    while max(small.shape) > _MEASURED:
        small, there = halve(small), there[::2, ::2]
    sample = small[0][there]
    if not sample.size:
        return np.zeros_like(pixels)
    low, high = (float(v) for v in np.percentile(sample, _ENDS))
    span = np.float32(max(high - low, 1e-6))
    sky, middle = np.float32(tone.background), np.float32(0.5 * 2.0 ** (-1.5 * tone.brightness))
    out: Pixels = np.empty_like(pixels)

    def write(a: int, b: int) -> None:
        v = (done[a:b] - np.float32(low)) / span
        v = np.where(v > _KNEE, 1 - (1 - _KNEE) * np.exp(-(v - _KNEE) / (1 - _KNEE)), v).astype(np.float32)
        v = np.where(v > 0, (middle - 1) * v / ((2 * middle - 1) * v - middle), v)
        d = np.clip(sky + (1 - sky) * v, 0, 1)
        if len(pixels) == 1:
            out[0, a:b] = d
        else:
            above = pixels[:, a:b] - skies
            grey = above.mean(axis=0)
            colour = (above - grey) / (np.maximum(grey, 0) + unit)
            colour *= np.float32(_COLOUR * tone.saturation) * d
            most, least = colour.max(axis=0), -colour.min(axis=0)
            room = np.minimum((1 - d) / np.maximum(most, 1e-9), d / np.maximum(least, 1e-9))
            out[:, a:b] = d + colour * np.minimum(room, 1)
        out[:, a:b][:, ~seen[a:b]] = 0

    for_rows(height, write)
    return out
