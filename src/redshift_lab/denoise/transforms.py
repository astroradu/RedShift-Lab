from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows

type Waves = NDArray[np.complex64]


def quick(n: int) -> int:
    while True:
        rest = n
        for factor in (2, 3, 5):
            while rest % factor == 0:
                rest //= factor
        if rest == 1:
            return n
        n += 1


def rfft2(x: Pixels) -> Waves:
    out: Waves = np.empty((len(x), x.shape[1] // 2 + 1), np.complex64)

    def rows(y0: int, y1: int) -> None:
        out[y0:y1] = np.fft.rfft(x[y0:y1], axis=1)

    for_rows(len(x), rows)
    _columns(out, out, lambda part: np.fft.fft(part, axis=1))
    return out


def irfft2(waves: Waves, shape: tuple[int, int]) -> Pixels:
    part = np.empty_like(waves)
    _columns(waves, part, lambda rows: np.fft.ifft(rows, axis=1))
    out: Pixels = np.empty(shape, np.float32)

    def rows(y0: int, y1: int) -> None:
        out[y0:y1] = np.fft.irfft(part[y0:y1], shape[1], axis=1)

    for_rows(shape[0], rows)
    return out


def dct2(x: Pixels) -> Pixels:
    return _both(x, _dct)


def idct2(x: Pixels) -> Pixels:
    return _both(x, _idct)


def _both(x: Pixels, change: Callable[[Pixels], Pixels]) -> Pixels:
    out: Pixels = np.empty(x.shape, np.float32)

    def rows(y0: int, y1: int) -> None:
        out[y0:y1] = change(x[y0:y1])

    for_rows(len(x), rows)
    _columns(out, out, change)
    return out


def _columns(x: Any, out: Any, change: Callable[[Any], Any]) -> None:
    def work(x0: int, x1: int) -> None:
        out[:, x0:x1] = change(np.ascontiguousarray(x[:, x0:x1].T)).T

    for_rows(x.shape[1], work, least=16)


def _turn(n: int) -> tuple[Waves, Pixels]:
    k = np.arange(n // 2 + 1)
    scale = np.full(n, (2 / n) ** 0.5, np.float32)
    scale[0] = (1 / n) ** 0.5
    return np.exp(-0.5j * np.pi * k / n).astype(np.complex64), scale


def _dct(x: Pixels) -> Pixels:
    n = x.shape[1]
    turn, scale = _turn(n)
    waves = np.fft.rfft(np.concatenate([x[:, ::2], x[:, 1::2][:, ::-1]], axis=1), axis=1) * turn
    out: Pixels = np.empty(x.shape, np.float32)
    half = n // 2 + 1
    out[:, :half] = waves.real
    out[:, half:] = -waves.imag[:, (n - 1) // 2 : 0 : -1]
    out *= scale
    return out


def _idct(x: Pixels) -> Pixels:
    n = x.shape[1]
    turn, scale = _turn(n)
    x = x / scale
    waves = np.zeros((len(x), n // 2 + 1), np.complex64)
    waves.real = x[:, : n // 2 + 1]
    waves.imag[:, 1:] = -x[:, : (n - 1) // 2 : -1]
    part = np.fft.irfft(waves * turn.conj(), n, axis=1)
    out: Pixels = np.empty(x.shape, np.float32)
    out[:, ::2] = part[:, : (n + 1) // 2]
    out[:, 1::2] = part[:, (n + 1) // 2 :][:, ::-1]
    return out
