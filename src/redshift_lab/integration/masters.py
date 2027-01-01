from collections.abc import Callable
from functools import lru_cache

import numpy as np

from redshift_lab.imaging.image import Pixels, to_unit
from redshift_lab.imaging.mosaic import COLOURS, Pattern, cells
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.readers import BLACK, Header, Raw

_ENOUGH = 5
_REJECT = 3.0
_SMALLEST_SPREAD = 1 / 65535
_DARKEST_FLAT = 0.1
_SIMULATED = 20_000
_CAMERA_RANGE = 65535
_LARGEST_SUM = 2**24


def to_range(raw: Raw) -> Pixels:
    planes, limits = raw.planes, raw.limits
    if planes.dtype.kind == "f":
        if limits is None:
            in_camera_units = np.nanmax(planes) > 2
            limits = 0, _CAMERA_RANGE if in_camera_units else 1
    elif planes.dtype.itemsize > 1 and limits and limits[1] - limits[0] != _CAMERA_RANGE:
        low = limits[0]
        if planes.dtype.itemsize == 2 or planes.max() - low <= _LARGEST_SUM:
            planes, limits = planes.astype(np.float64) - low, (0, _CAMERA_RANGE)
    return to_unit(raw._replace(planes=planes, limits=limits), clip=False)


def reads(count: int) -> int:
    return count if count < _ENOUGH else 2 * count


def combine(count: int, frame: Callable[[int], Pixels], check: Callable[[], None]) -> Pixels:
    if count < _ENOUGH:
        frames: list[Pixels] = []
        for i in range(count):
            check()
            frames.append(_like(frames[0] if frames else None, frame(i)))
        out: Pixels = np.empty_like(frames[0])

        def middle(y0: int, y1: int) -> None:
            out[:, y0:y1] = np.median([f[:, y0:y1] for f in frames], axis=0)

        for_rows(out.shape[1], middle)
        return out

    check()
    first = frame(0)
    low, high = first.copy(), first.copy()
    total = first.astype(np.float64)
    squares = total**2
    for i in range(1, count):
        check()
        pixels = _like(first, frame(i))

        def gather(y0: int, y1: int, pixels: Pixels = pixels) -> None:
            part = pixels[:, y0:y1]
            np.minimum(low[:, y0:y1], part, out=low[:, y0:y1])
            np.maximum(high[:, y0:y1], part, out=high[:, y0:y1])
            wide = part.astype(np.float64)
            total[:, y0:y1] += wide
            squares[:, y0:y1] += wide * wide

        for_rows(first.shape[1], gather)

    mean: Pixels = np.empty_like(first)
    limit: Pixels = np.empty_like(first)
    kept = count - 2

    def measure(y0: int, y1: int) -> None:
        rows = np.s_[:, y0:y1]
        a, b = low[rows].astype(np.float64), high[rows].astype(np.float64)
        centre = (total[rows] - a - b) / kept
        variance = (squares[rows] - a * a - b * b - kept * centre**2) / (kept - 1)
        spread = np.sqrt(np.maximum(variance, 0)) / _narrowing(count)
        mean[rows] = centre
        limit[rows] = _REJECT * np.maximum(spread, _SMALLEST_SPREAD)

    _narrowing(count)
    for_rows(first.shape[1], measure)
    total[:] = 0
    used = np.zeros(first.shape, np.uint32)
    for i in range(count):
        check()
        pixels = _like(first, frame(i))

        def add(y0: int, y1: int, pixels: Pixels = pixels) -> None:
            rows = np.s_[:, y0:y1]
            good = np.abs(pixels[rows] - mean[rows]) <= limit[rows]
            np.add(total[rows], pixels[rows], out=total[rows], where=good)
            used[rows] += good

        for_rows(first.shape[1], add)
    np.divide(total, used, out=mean, where=used > 0, casting="same_kind")
    return mean


def black_level(headers: tuple[Header, ...]) -> list[float] | None:
    values = {name: value for name, value, _ in headers}
    found = [v for name in BLACK if isinstance(v := values.get(name), int | float)]
    return found if len(found) == len(BLACK) else None


def subtract_black(pixels: Pixels, raw: Raw) -> None:
    levels = black_level(raw.headers)
    if levels is None:
        raise ValueError("The file doesn't say how dark black is")
    for i, level in enumerate(levels):
        pixels[:, i // 2 :: 2, i % 2 :: 2] -= np.float32(level / _CAMERA_RANGE)


def master_flat(
    count: int, frame: Callable[[int], Pixels], offset: Pixels | None, check: Callable[[], None],
    pattern: Pattern | None = None,
) -> Pixels:
    def even(i: int) -> Pixels:
        pixels = frame(i)
        if offset is not None:
            pixels = _like(offset, pixels) - offset
        return pixels / _brightness(pixels, pattern)

    flat = combine(count, even, check)
    master: Pixels = np.maximum(flat / _brightness(flat, pattern), _DARKEST_FLAT)
    return master


def _brightness(pixels: Pixels, pattern: Pattern | None) -> Pixels:
    if pattern:
        return _brightness_of_colours(pixels, pattern)
    mean: Pixels = pixels.mean(axis=(1, 2), dtype=np.float64, keepdims=True).astype(np.float32)
    if not (mean > 0).all():
        raise ValueError("A flat is darker than its dark flat or bias")
    return mean


def _brightness_of_colours(pixels: Pixels, pattern: Pattern) -> Pixels:
    out: Pixels = np.empty_like(pixels)
    for colour in range(COLOURS):
        places = [np.s_[0, y::2, x::2] for y, x in cells(pattern, colour)]
        mean = np.mean([pixels[p].mean(dtype=np.float64) for p in places])
        if not mean > 0:
            raise ValueError("A flat is darker than its dark flat or bias")
        for p in places:
            out[p] = mean
    return out


def _like(first: Pixels | None, pixels: Pixels) -> Pixels:
    if first is not None and first.shape != pixels.shape:
        raise ValueError("The frames don't have the same size")
    return pixels


@lru_cache
def _narrowing(count: int) -> float:
    values = np.random.default_rng(0).standard_normal((_SIMULATED, min(count, 200)))
    values.sort(axis=1)
    return float(np.sqrt(values[:, 1:-1].var(axis=1, ddof=1).mean()))
