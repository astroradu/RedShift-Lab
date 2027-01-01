from collections.abc import Callable

import numpy as np

from redshift_lab.denoise.noise import SIZE, Spectrum
from redshift_lab.denoise.transforms import dct2, idct2
from redshift_lab.imaging.image import Pixels

SCALES = 4
_SMALLEST = 40
_CUT = 0.3
_SOFT = 0.35

type Filter = Callable[[Pixels, Spectrum, int], Pixels]


def on_scales(planes: Pixels, spectra: Spectrum, work: Filter) -> Pixels:
    waves = np.stack([dct2(plane) for plane in planes])
    shapes, powers = [planes.shape[1:]], [spectra]
    while len(shapes) < SCALES and min(shapes[-1]) >= 2 * _SMALLEST:
        shapes.append(((shapes[-1][0] + 1) // 2, (shapes[-1][1] + 1) // 2))
        powers.append(np.stack([_coarser(power) for power in powers[-1]]))
    result: Pixels | None = None
    for scale in range(len(shapes) - 1, -1, -1):
        height, width = shapes[scale]
        noisy = np.stack([idct2(w[:height, :width]) for w in waves]) if scale else planes
        found = work(noisy, powers[scale], scale)
        if result is not None:
            share = _share(result.shape[1:])
            for plane, coarse in zip(found, result, strict=True):
                own = dct2(plane)
                part = own[: len(coarse), : coarse.shape[1]]
                part += share * (dct2(coarse) - part)
                plane[:] = idct2(own)
        result = found
    assert result is not None
    return result


def _share(shape: tuple[int, ...]) -> Pixels:
    f = np.hypot(np.arange(shape[0])[:, None] / shape[0], np.arange(shape[1]) / shape[1]) / _CUT
    out: Pixels = (0.5 + 0.5 * np.cos(np.pi * np.clip((f - 1 + _SOFT) / _SOFT, 0, 1))).astype(np.float32)
    return out


def _coarser(power: Spectrum) -> Spectrum:
    return at_frequencies(power, np.fft.fftfreq(SIZE) / 2, np.fft.fftfreq(SIZE) / 2)


def at_frequencies(power: Spectrum, fy: Spectrum, fx: Spectrum) -> Spectrum:
    y, x = fy * SIZE, fx * SIZE
    j, i = np.floor(y).astype(int), np.floor(x).astype(int)
    v, u = (y - j)[:, None], x - i
    at = [[power[np.ix_((j + a) % SIZE, (i + b) % SIZE)] for b in (0, 1)] for a in (0, 1)]
    out: Spectrum = (at[0][0] * (1 - u) + at[0][1] * u) * (1 - v) + (at[1][0] * (1 - u) + at[1][1] * u) * v
    return out
