from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.banding.kernels import medians
from redshift_lab.banding.settings import Banding
from redshift_lab.banding.streaks import Streaks, add_streaks, find_streaks
from redshift_lab.banding.wide import steps
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job
from redshift_lab.masking.make import blur
from redshift_lab.rcastro.run import measure as measure_noise

_WIDE = 12.0
_OBJECT = 3.0
_NEAR = 2.0
_LEAST = 0.1
_TURNS = 2
_NEIGHBOURS = 41


class Lines(NamedTuple):
    rows: NDArray[np.float32]
    columns: NDArray[np.float32]


class Measured(NamedTuple):
    missing: NDArray[np.bool_] | None
    deviation: float
    protected: Lines
    plain: Lines
    streaks: tuple[Streaks, ...]


def measure(image: Image, job: Job) -> Measured:
    found = measure_noise(image, job)
    job.log("Measuring every row and column")
    protected: list[_Pair] = []
    plain: list[_Pair] = []
    short: list[Streaks] = []
    for plane in image.levels[0]:
        use = np.ones(plane.shape, bool) if found.missing is None else ~found.missing
        wide = _Pair(steps(plane.T, use.T, found.deviation), steps(plane, use, found.deviation))
        job.check()
        even = wide.taken_from(plane)
        for protect, lines in ((True, protected), (False, plain)):
            thin, rest, used = _offsets(even, use, protect)
            lines.append(wide + thin)
            if protect:
                short.append(find_streaks(rest, used))
            job.check()
    return Measured(found.missing, found.deviation, _all(protected), _all(plain), tuple(short))


class _Pair(NamedTuple):
    rows: Pixels
    columns: Pixels

    def __add__(self, other: "_Pair") -> "_Pair":
        return _Pair(self.rows + other.rows, self.columns + other.columns)

    def taken_from(self, plane: Pixels) -> Pixels:
        out: Pixels = plane - self.rows[:, None] - self.columns
        return out


def _all(pairs: list[_Pair]) -> Lines:
    return Lines(np.stack([p.rows for p in pairs]), np.stack([p.columns for p in pairs]))


def _offsets(plane: Pixels, use: NDArray[np.bool_], protect: bool) -> tuple[_Pair, Pixels, NDArray[np.bool_]]:
    lines = _Pair(np.zeros(len(plane), np.float32), np.zeros(plane.shape[1], np.float32))
    rest, there = _rest(plane, use), use
    for turn in range(_TURNS):
        if protect:
            smooth = blur(np.where(use, rest, np.float32(0)), _NEAR)
            use = use & (np.abs(rest) < _OBJECT * _spread(rest[use])) & (smooth < _OBJECT * _spread(smooth[use]))
            if not use.any():
                break
            rest = _rest(lines.taken_from(plane), use)
        deviation = _spread(rest[use])
        lines = _Pair(_line(rest, use, False, deviation, lines.rows), _line(rest, use, True, deviation, lines.columns))
        rest = _rest(lines.taken_from(plane), use)
        if turn < _TURNS - 1:
            use = there
    return _Pair(_settled(lines.rows), _settled(lines.columns)), rest, use


def _settled(offsets: Pixels) -> Pixels:
    spread = float(offsets.std())
    if len(offsets) <= _NEIGHBOURS or not spread:
        return offsets
    share = float(np.clip((0.8 - _spread(offsets) / spread) / 0.3, 0, 1))
    around = np.lib.stride_tricks.sliding_window_view(np.pad(offsets, _NEIGHBOURS // 2, "reflect"), _NEIGHBOURS)
    out: Pixels = (offsets - share * np.median(around, axis=-1)).astype(np.float32)
    return out


def _rest(plane: Pixels, use: NDArray[np.bool_]) -> Pixels:
    weight = use.astype(np.float32)
    around = blur(np.where(use, plane, np.float32(0)), _WIDE) / np.maximum(blur(weight, _WIDE), 1e-3)
    return (plane - around).astype(np.float32)


def _spread(values: Pixels) -> float:
    sample = values[:: max(1, values.size // 1_000_000)]
    return 1.4826 * float(np.median(np.abs(sample - np.median(sample)))) if sample.size else 0.0


def _line(rest: Pixels, use: NDArray[np.bool_], down: bool, deviation: float, before: Pixels) -> Pixels:
    length, count = rest.shape if down else rest.shape[::-1]
    found = np.zeros((count, 2), np.float64)
    for_rows(count, lambda a, b: medians(rest, use, down, found, a, b), least=8)
    level, pixels = found.T
    good = pixels >= max(_LEAST * length, 8)
    if not good.any():
        return np.zeros(count, np.float32)
    offsets = np.where(good, level - np.median(level[good]) + before, 0)
    error = np.pi / 2 * deviation**2 / np.maximum(pixels, 1)
    bands = max(float(np.mean(offsets[good] ** 2)) - float(np.mean(error[good])), 0.0)
    return (offsets * bands / np.maximum(bands + error, 1e-30)).astype(np.float32)


def removed(image: Image, measured: Measured, s: Banding, job: Job, area: Area | None = None) -> Pixels:
    channels, height, width = image.shape
    x, y, w, h = area or (0, 0, width, height)
    lines = measured.protected if s.protect else measured.plain
    out: Pixels = np.zeros((channels, h, w), np.float32)
    if s.direction != "columns":
        job.log(f"Rows are off by {float(lines.rows.std()):.2g}")
        out += lines.rows[:, y : y + h, None]
    if s.direction != "rows":
        job.log(f"Columns are off by {float(lines.columns.std()):.2g}")
        out += lines.columns[:, None, x : x + w]
    if s.streaks:
        for plane, streaks in zip(out, measured.streaks, strict=True):
            add_streaks(plane, streaks, s.direction, Area(x, y, w, h))
    out *= np.float32(s.amount)
    if measured.missing is not None:
        out[:, measured.missing[y : y + h, x : x + w]] = 0
    job.progress(1)
    return out
