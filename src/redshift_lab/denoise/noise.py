import itertools
from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine.kernels import block_medians
from redshift_lab.denoise import kernels
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.masking.make import blur

type Spectrum = NDArray[np.float64]
type Missing = NDArray[np.bool_] | None

SIZE = 48
_BLOCK = 16
_SHARE = 0.35
_LEAST = 12
_FLOOR = 0.2
_FINE = 0.872
_QUIET = 0.25
_ENOUGH, _MOST = 150, 6000
_STAR = 1.4


class Level(NamedTuple):
    sky: float
    variance: float
    gain: float

    def even(self, x: Pixels) -> Pixels:
        return self._by_rows(x, self._even)

    def back(self, y: Pixels) -> Pixels:
        return self._by_rows(y, self._back)

    @property
    def _bend(self) -> tuple[float, float]:
        if self.gain <= 0:
            return -np.inf, -np.inf
        s = self.variance**0.5
        return (_FLOOR - 1) * self.variance / self.gain, 2 * s * (_FLOOR**0.5 - 1) / self.gain

    def _even(self, x: Pixels) -> Pixels:
        (bend, bent), s, v = self._bend, self.variance**0.5, x - np.float32(self.sky)
        above = np.maximum(v, np.float32(bend))
        root = np.sqrt(np.float32(self.gain) * above + np.float32(self.variance))
        out: Pixels = 2 * above / (root + np.float32(s))
        if np.isfinite(bend):
            out = np.where(v < bend, np.float32(bent) + (v - np.float32(bend)) / np.float32(_FLOOR**0.5 * s), out)
        return out

    def _back(self, y: Pixels) -> Pixels:
        (bend, bent), s = self._bend, self.variance**0.5
        above = np.maximum(y, np.float32(bent))
        out: Pixels = above * np.float32(s) + np.float32(self.gain / 4) * above * above
        if np.isfinite(bend):
            out = np.where(y < bent, np.float32(bend) + (y - np.float32(bent)) * np.float32(_FLOOR**0.5 * s), out)
        return out + np.float32(self.sky)

    @staticmethod
    def _by_rows(x: Pixels, change: Any) -> Pixels:
        out: Pixels = np.empty(x.shape, np.float32)

        def work(y0: int, y1: int) -> None:
            out[y0:y1] = change(x[y0:y1])

        for_rows(len(x), work)
        return out

    @classmethod
    def of(cls, plane: Pixels, missing: Missing) -> Self:
        height, width = (size // _BLOCK for size in plane.shape)
        gone = np.zeros(plane.shape, bool) if missing is None else missing
        fine = np.abs(plane - blur(plane, 1))
        found = []
        for values in (plane, fine):
            out: Pixels = np.empty((height, width), np.float32)
            for_rows(
                height,
                lambda y0, y1, values=values, out=out: block_medians(values, gone, _BLOCK, out, y0, y1),
                least=1,
            )
            found.append(out.ravel().astype(np.float64))
        use = np.isfinite(found[0])
        if use.sum() < 2 * _LEAST:
            raise ValueError("The image is too small, or too much of it is missing")
        level, variance = found[0][use], (1.4826 * found[1][use] / _FINE) ** 2
        sky = float(np.median(level))
        shares = [*np.linspace(0, 0.9, 10), 0.95, 0.98, 0.995, 1]
        if len(level) < 20 * _LEAST:
            shares = [*np.linspace(0, 1, len(level) // (2 * _LEAST) + 1)]
        edges = np.quantile(level, shares)
        x, y = [], []
        for low, high in itertools.pairwise(edges):
            inside = (level >= low) & (level <= high)
            if inside.sum() >= _LEAST:
                x.append(np.median(level[inside]) - sky)
                y.append(np.quantile(variance[inside], _SHARE))
        rounding = 2e-7 * float(np.abs(level).max())
        if not x or not min(y) > rounding**2:
            raise ValueError("There is no noise to remove in this image")
        at, power = np.array(x), np.array(y)
        gain, there = 0.0, float(np.median(power[: len(power) // 2 + 1]))
        weights = 1 / power
        if np.ptp(at) > there**0.5 * 0.1:
            for _ in range(5):
                gain, there = np.polyfit(at, power, 1, w=weights)
                above = np.maximum((power - gain * at - there) / power, 0)
                weights = 1 / power / (1 + (above / 0.1) ** 2)
        lowest = float(power.min())
        if gain <= 0 or there < 0.2 * lowest:
            return cls(sky, max(float(np.median(power)), lowest), 0.0)
        return cls(sky, float(there), float(gain))


def spectrum_of(planes: Pixels, missing: Missing) -> Spectrum:
    bad = _stars_in(planes[0])
    if missing is not None:
        bad |= missing
    height, width = bad.shape
    ys, xs = np.arange(0, height - SIZE + 1, SIZE // 2), np.arange(0, width - SIZE + 1, SIZE // 2)
    if not len(ys) or not len(xs):
        raise ValueError("The image is too small, or too much of it is missing")
    total = np.pad(np.cumsum(np.cumsum(~bad, 0, np.int64), 1), ((1, 0), (1, 0)))
    y, x = ys[:, None], xs[None]
    good = (total[y + SIZE, x + SIZE] - total[y, x + SIZE] - total[y + SIZE, x] + total[y, x]) / SIZE**2
    chosen = np.argwhere(good >= 0.5)
    for least in (0.97, 0.9, 0.75):
        if (good >= least).sum() >= _ENOUGH:
            chosen = np.argwhere(good >= least)
            break
    if len(chosen) < 4:
        raise ValueError("Too much of the image is stars, or missing, to measure its noise")
    chosen = chosen[np.linspace(0, len(chosen) - 1, min(len(chosen), _MOST)).astype(int)]
    window = np.outer(np.hanning(SIZE), np.hanning(SIZE)).astype(np.float32)
    out = np.empty((len(planes), len(chosen), SIZE, SIZE // 2 + 1), np.float32)

    def work(n0: int, n1: int) -> None:
        for n in range(n0, n1):
            at = np.s_[ys[chosen[n, 0]] :, xs[chosen[n, 1]] :]
            use = ~bad[at][:SIZE, :SIZE]
            w = window * use
            for c, plane in enumerate(planes):
                block = plane[at][:SIZE, :SIZE]
                block = block - block[use].mean()
                out[c, n] = np.abs(np.fft.rfft2(block * w)) ** 2 / np.square(w).sum()

    for_rows(len(chosen), work, least=16)
    return np.stack([_smooth(_quiet(part)) for part in out])


def _quiet(blocks: Pixels) -> Spectrum:
    half: Pixels = np.empty(blocks.shape[1:], np.float32)

    def work(y0: int, y1: int) -> None:
        half[y0:y1] = np.quantile(blocks[:, y0:y1], _QUIET, axis=0)

    for_rows(len(half), work, least=1)
    whole = np.empty((SIZE, SIZE))
    whole[:, : SIZE // 2 + 1] = half
    mirrored = np.roll(half[::-1], 1, axis=0)
    whole[:, SIZE // 2 + 1 :] = mirrored[:, SIZE // 2 - 1 : 0 : -1]
    power: Spectrum = whole / -np.log(1 - _QUIET)
    return power


def _smooth(power: Spectrum) -> Spectrum:
    power = (power + np.roll(power[::-1, ::-1], (1, 1), (0, 1))) / 2
    power = np.mean([np.roll(power, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
    f = np.fft.fftfreq(SIZE)
    away = np.hypot(f[:, None], f)
    power[away < 1.6 / SIZE] = power[(away >= 1.6 / SIZE) & (away < 3.2 / SIZE)].mean()
    return power


def _stars_in(plane: Pixels) -> NDArray[np.bool_]:
    above = plane - local_median(plane)
    sample = above[::3, ::3]
    deviation = 1.4826 * float(np.median(np.abs(sample - np.median(sample))))
    return grown(blur(above, 1) > _STAR * deviation, 2)


def local_median(plane: Pixels, reach: int = 10) -> Pixels:
    height, width = plane.shape
    step = 4
    grid: Pixels = np.empty((-(-height // step) + 1, -(-width // step) + 1), np.float32)
    for_rows(len(grid), lambda y0, y1: kernels.median_grid(plane, step, reach, grid, y0, y1), 4)
    out: Pixels = np.empty_like(plane)
    for_rows(height, lambda y0, y1: kernels.from_grid(grid, step, out, y0, y1))
    return out


def grown(spots: NDArray[np.bool_], reach: int) -> NDArray[np.bool_]:
    out = spots.copy()
    for _ in range(reach):
        before = out.copy()
        out[1:] |= before[:-1]
        out[:-1] |= before[1:]
        out[:, 1:] |= before[:, :-1]
        out[:, :-1] |= before[:, 1:]
    return out
