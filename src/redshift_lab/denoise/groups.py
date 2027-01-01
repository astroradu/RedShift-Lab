from functools import cache
from typing import Any, NamedTuple

import numpy as np

from redshift_lab.denoise import kernels
from redshift_lab.denoise.groups_gpu import filter_on
from redshift_lab.denoise.kernels import NEAR, PATCH
from redshift_lab.denoise.noise import SIZE, Spectrum
from redshift_lab.gpu.device import Card
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job

REACH = 19
_STEP = 3
_STRIP = 16
_FIRST, _SECOND = 16, 32
_LIMIT = 2.7
_FAR_FIRST, _FAR_SECOND = 5.0, 0.6

assert _STRIP * _STEP >= 2 * REACH + PATCH - _STEP


class _Tables(NamedTuple):
    waves: Pixels
    haar: Pixels
    window: Pixels


@cache
def _tables() -> _Tables:
    k, i = np.mgrid[:PATCH, :PATCH]
    waves = np.cos(np.pi * (2 * i + 1) * k / 2 / PATCH) * (2 / PATCH) ** 0.5
    waves[0] /= 2**0.5
    powers = _SECOND.bit_length()
    haar = np.zeros((powers, _SECOND, _SECOND), np.float32)
    one = np.ones((1, 1))
    for power in range(powers):
        haar[power, : len(one), : len(one)] = one
        one = np.vstack([np.kron(one, [1, 1]), np.kron(np.eye(len(one)), [1, -1])]) / 2**0.5
    window = np.outer(np.kaiser(PATCH, 2.0), np.kaiser(PATCH, 2.0))
    return _Tables(waves.astype(np.float32), haar, window.astype(np.float32))


def _shared(spectrum: Spectrum) -> Pixels:
    waves = _tables().waves.astype(np.float64)
    out: Pixels = np.empty((2 * NEAR + 1, 2 * NEAR + 1, PATCH * PATCH), np.float32)
    at = np.arange(-NEAR, NEAR + 1) % SIZE
    for v in range(PATCH):
        for u in range(PATCH):
            seen = np.abs(np.fft.fft2(np.outer(waves[v], waves[u]), (SIZE, SIZE))) ** 2
            out[:, :, v * PATCH + u] = np.fft.ifft2(spectrum * seen).real[np.ix_(at, at)]
    return out


def filtered(noisy: Pixels, spectra: Spectrum, boost: float, job: Job, card: Card | None = None) -> Pixels:
    first = first_pass(noisy, spectra, job, 0.45, card)
    return _pass(noisy, first, spectra, _SECOND, _FAR_SECOND, boost, job, 0.45, 1, card)


def first_pass(noisy: Pixels, spectra: Spectrum, job: Job, share: float = 1, card: Card | None = None) -> Pixels:
    return _pass(noisy, None, spectra, _FIRST, _FAR_FIRST, 1, job, 0, share, card)


def _pass(
    noisy: Pixels, guide: Pixels | None, spectra: Spectrum, most: int, far: float, boost: float,
    job: Job, start: float, end: float, card: Card | None,
) -> Pixels:
    waves, haar, window = _tables()
    shared = np.stack([_shared(spectrum) for spectrum in spectra])
    variance = shared[:, NEAR, NEAR].copy()
    limit = far * float(spectra[0].mean()) * PATCH**2

    def divide(y0: int, y1: int) -> None:
        total[:, y0:y1] /= np.maximum(weight[:, y0:y1], np.float32(1e-12))

    if card:
        tables = np.concatenate([waves.ravel(), window.ravel()])
        total, weight = filter_on(
            card, noisy, guide, tables, shared, _STEP, REACH, PATCH, most, limit, _LIMIT, boost, job, start, end
        )
        for_rows(noisy.shape[1], divide)
        return total
    total, weight = np.zeros_like(noisy), np.zeros_like(noisy)
    last = noisy.shape[1] - PATCH
    rows = np.arange(0, last + 1, _STEP)
    if rows[-1] < last:
        rows = np.append(rows, last)
    strips = [rows[n : n + _STRIP] for n in range(0, len(rows), _STRIP)]
    done = 0

    for turn in (strips[::2], strips[1::2]):
        def work(n0: int, n1: int, turn: list[Any] = turn) -> None:
            nonlocal done
            for strip in turn[n0:n1]:
                job.check()
                kernels.filter_groups(
                    noisy, noisy if guide is None else guide, guide is not None, waves, haar, window,
                    variance, shared, strip, _STEP, REACH, most, limit, _LIMIT, boost, total, weight,
                )
                done += 1
                job.progress(start + (end - start) * min(done / len(strips), 1))

        for_rows(len(turn), work, least=1)
    for_rows(noisy.shape[1], divide)
    return total
