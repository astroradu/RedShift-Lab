from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.redshift import read_redshift
from redshift_lab.integration.results import CalibratedLight, calibrated_in
from redshift_lab.measure.scan import level_of
from redshift_lab.registration import kernels
from redshift_lab.registration.files import Area, Registration, Sources
from redshift_lab.registration.stars import grey_of
from redshift_lab.registration.transform import Points, Transform

_STEP = 16
_PAST = 0.5
_ENOUGH = 20
_MOST = 40
_EVERY = 4
_AHEAD = 4
_SKY = 0.02
_SKY_DEVIATIONS = 2.0


class Overview(NamedTuple):
    raw: Raw
    x: int
    y: int
    size: tuple[int, int]
    frame: Area | None


def whole_area(folder: Path, sources: Sources = None) -> Area:
    lights, first = _in_use(folder, sources)
    return _canvas(lights, first)[0]


def _in_use(folder: Path, sources: Sources) -> tuple[list[CalibratedLight], Registration]:
    lights = calibrated_in(folder, sources=sources)
    lights = [i for i in lights if i.registration and i.registration.transform]
    lights = [i for i in lights if i.registration and i.registration.enabled]
    references = [i.registration.reference for i in lights if i.registration]
    if not references:
        raise ValueError("No registered light is in use")
    common = max(sorted({r for r in references if r}), key=references.count)
    lights = [i for i in lights if i.registration and i.registration.reference == common]
    first = lights[0].registration
    assert first
    return lights, first


def make_overview(folder: Path, sources: Sources = None) -> Overview:
    lights, first = _in_use(folder, sources)
    assert first.size
    area, covered = _canvas(lights, first)
    if first.frame:
        area = _with(area, first.frame)

    total: Pixels = np.zeros((area.height, area.width), np.float32)
    share = _SKY / len(lights)
    corners = _corners(area)
    chosen = lights
    if len(lights) > _ENOUGH:
        names = [i.source for i in lights]
        start = names.index(first.reference) if first.reference in names else 0
        chosen = [lights[i] for i in _pick(covered, start)]
    shifts: list[float] = []
    for light, (grey, shift) in _read_ahead(chosen):
        shifts.append(shift)
        median, deviation = level_of(grey)
        factor = share / (_SKY_DEVIATIONS * max(deviation, 1e-9))
        grid = _transform(light)(corners.reshape(-1, 2)).reshape(corners.shape) - shift
        offset = share - median * factor

        def add(
            y0: int, y1: int, grey: Pixels = grey, grid: Points = grid,
            factor: float = factor, offset: float = offset,
        ) -> None:
            kernels.add_resampled(grey, grid, _STEP, factor, offset, total, y0, y1)

        for_rows(area.height, add)
    if len(chosen) < len(lights):
        count = _count(lights, [0.0] * len(lights), area)
        _shade(total, _count(chosen, shifts, area), count, share)
    return Overview(Raw(total[None], (0.0, 1.0)), area.x, area.y, first.size, first.frame)


def _transform(light: CalibratedLight) -> Transform:
    assert light.registration and light.registration.transform
    return light.registration.transform


def _corners(area: Area) -> Points:
    x = area.x + _STEP * np.arange(area.width // _STEP + 2.0)
    y = area.y + _STEP * np.arange(area.height // _STEP + 2.0)
    return np.stack(np.meshgrid(x, y), axis=-1)


def _canvas(lights: list[CalibratedLight], first: Registration) -> tuple[Area, NDArray[np.bool_]]:
    assert first.size
    width, height = first.size
    left, top = -int(_PAST * width), -int(_PAST * height)
    columns = (width - 2 * left) // _STEP + 2
    rows = (height - 2 * top) // _STEP + 2
    covered = np.zeros((len(lights), -(-rows // _EVERY), -(-columns // _EVERY)), np.bool_)
    limits = np.tile(np.array([0, columns, 0, rows]), (len(lights), 1))

    def look(start: int, stop: int) -> None:
        for i in range(start, stop):
            kernels.reach(
                *_polynomial(lights[i]), (left, top), _STEP, *_size(lights[i]),
                covered[i], _EVERY, limits[i],
            )

    for_rows(len(lights), look, 1)
    seen = limits[limits[:, 1] >= 0]
    low, high = np.array([0, 0]), np.array([width, height])
    if len(seen):
        low = np.minimum(low, (left, top) + _STEP * (seen[:, [0, 2]].min(axis=0) - 1))
        high = np.maximum(high, (left, top) + _STEP * (seen[:, [1, 3]].max(axis=0) + 1))
    x, y = np.maximum(low, [left, top]).tolist()
    right, bottom = np.minimum(high, [width - left, height - top]).tolist()
    return Area(x=x, y=y, width=right - x, height=bottom - y), covered


def _polynomial(light: CalibratedLight) -> tuple[Points, int, tuple[float, float], float]:
    transform = _transform(light)
    return (
        np.array([transform.x, transform.y]).T.copy(),
        transform.order,
        transform.middle,
        transform.unit,
    )


def _size(light: CalibratedLight) -> tuple[int, int]:
    return light.frame.width, light.frame.height


def _pick(covered: NDArray[np.bool_], start: int) -> list[int]:
    count = covered.sum(axis=0)
    picked, have, depth = [start], covered[start].astype(int), 1
    while len(picked) < min(len(covered), _ENOUGH if depth > 1 else _MOST):
        gain = (covered & (have < depth)).sum(axis=(1, 2))
        gain[picked] = 0
        best = int(gain.argmax())
        if gain[best]:
            picked.append(best)
            have += covered[best]
        elif depth < count.max():
            depth += 1
        else:
            break
    return picked


def _count(lights: list[CalibratedLight], shifts: list[float], area: Area) -> NDArray[np.uint16]:
    total = np.zeros((area.height, area.width), np.uint16)
    known = [
        (_polynomial(light), _size(light), shift)
        for light, shift in zip(lights, shifts, strict=True)
    ]

    def add(j0: int, j1: int) -> None:
        for polynomial, size, shift in known:
            kernels.add_covered(
                *polynomial, (area.x, area.y), _STEP, *size, shift, total, j0, j1
            )

    for_rows(-(-area.height // _STEP), add, 1)
    return total


def _shade(
    total: Pixels, have: NDArray[np.uint16], count: NDArray[np.uint16], share: float
) -> None:
    def shade(y0: int, y1: int) -> None:
        few, part = have[y0:y1], total[y0:y1]
        part /= np.maximum(few, 1)
        part[few == 0] = share
        part *= count[y0:y1]

    for_rows(len(total), shade)


def _with(area: Area, other: Area) -> Area:
    x, y = min(area.x, other.x), min(area.y, other.y)
    right = max(area.x + area.width, other.x + other.width)
    bottom = max(area.y + area.height, other.y + other.height)
    return Area(x=x, y=y, width=right - x, height=bottom - y)


def _read_ahead(
    lights: list[CalibratedLight],
) -> Iterator[tuple[CalibratedLight, tuple[Pixels, float]]]:
    def read(light: CalibratedLight) -> tuple[Pixels, float]:
        try:
            return grey_of(read_redshift(Path(light.frame.path)).raw)
        except (OSError, ValueError) as err:
            raise ValueError(f"{light.frame.name}: {err}") from err

    with ThreadPoolExecutor(_AHEAD, thread_name_prefix="lights") as pool:
        waiting: list[tuple[CalibratedLight, Future[tuple[Pixels, float]]]] = []
        for light in lights:
            waiting.append((light, pool.submit(read, light)))
            if len(waiting) > _AHEAD:
                ready, pixels = waiting.pop(0)
                yield ready, pixels.result()
        for ready, pixels in waiting:
            yield ready, pixels.result()
