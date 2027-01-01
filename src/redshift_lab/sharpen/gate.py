from typing import Any

import numpy as np
from numpy.typing import NDArray

from redshift_lab.denoise.noise import Spectrum
from redshift_lab.denoise.pyramid import at_frequencies
from redshift_lab.imaging.image import Pixels
from redshift_lab.measure import kernels

type Numbers = NDArray[np.float64]

SLOPE = -3.0
_NEXT = 2.0


def smoothed(v: Pixels, gap: int) -> Pixels:
    out: Pixels = np.empty_like(v)
    kernels.smooth(v, out, gap, 0, len(v))
    return out


def layers_of(v: Pixels, count: int, smooth: Any = smoothed) -> tuple[list[Pixels], Pixels]:
    out = []
    for j in range(count):
        softer = smooth(v, 2**j)
        out.append(v - softer)
        v = softer
    return out, v


def filters(shape: tuple[int, int], count: int) -> Pixels:
    fy, fx = np.fft.fftfreq(shape[0]), np.fft.rfftfreq(shape[1])
    left, out = np.ones((len(fy), len(fx))), []
    for j in range(count):
        y, x = ((6 + 8 * np.cos(2 * np.pi * f * 2**j) + 2 * np.cos(4 * np.pi * f * 2**j)) / 16 for f in (fy, fx))
        softer = left * np.outer(y, x)
        out.append(left - softer)
        left = softer
    return np.array(out, np.float32)


def powers(shape: tuple[int, int], spectrum: Spectrum) -> tuple[Pixels, Pixels]:
    fy, fx = np.fft.fftfreq(shape[0]), np.fft.rfftfreq(shape[1])
    noise = np.maximum(at_frequencies(spectrum, fy, fx), 1e-9)
    structure = (np.hypot(fy[:, None], fx) + 0.01) ** SLOPE
    return noise.astype(np.float32), structure.astype(np.float32)


def in_layers(power: Pixels, seen: Pixels, width: int) -> Numbers:
    twice = np.full(power.shape[1], 2.0)
    twice[0] = 1
    if width % 2 == 0:
        twice[-1] = 1
    total = np.einsum("lyx,yx,x->l", np.square(seen), power, twice)
    return np.asarray(total / (power.shape[0] * width), np.float64)


def evidence(layers: list[Pixels], noise: Numbers, structure: Numbers, smooth: Any = smoothed) -> list[Pixels]:
    count = len(layers)
    found = []
    for j, layer in enumerate(layers):
        around = smooth(smooth(layer * layer, 2**j), 2**j)
        found.append((around - np.float32(noise[j])) / np.float32(structure[j]))
    trust = (structure / noise) ** 2 * 4.0 ** np.arange(count)
    out: list[Pixels] = []
    for j in range(count):
        weights = trust * np.exp(-_NEXT * np.abs(np.arange(count) - j))
        weights = (weights / weights.sum() * structure[j]).astype(np.float32)
        real: Pixels = np.zeros_like(layers[0])
        for w, f in zip(weights, found, strict=True):
            real += w * f
        out.append(real)
    return out


def floor_of(caution: float) -> float:
    return 1.2 * caution**2


def share(real: Pixels, noise: float, floor: float) -> Pixels:
    sure = np.maximum(real - np.float32(floor * noise), 0)
    out: Pixels = sure / (sure + np.float32(noise))
    return out
