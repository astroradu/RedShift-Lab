from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path as File
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.comet import kernels
from redshift_lab.comet.files import Place, middle_of, save_places
from redshift_lab.comet.path import Numbers, Path, fit_path, on_reference
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import WORKERS, for_rows
from redshift_lab.imaging.redshift import read_redshift
from redshift_lab.integration.results import CalibratedLight, calibrated_in
from redshift_lab.jobs import Job
from redshift_lab.measure import kernels as loops
from redshift_lab.measure.scan import level_of
from redshift_lab.registration.files import Sources
from redshift_lab.registration.kernels import add_resampled
from redshift_lab.registration.stars import grey_of
from redshift_lab.registration.transform import Points

type Marks = dict[str, tuple[float, float]]

_SIDE = 1100
_SEARCHED = 24
_LOW = 0.35
_PER_LIGHT = 14
_ABOVE = 4.0
_NEAR = 2.5
_LEAST_WAY = 3.0
_SEEN = 0.5
_STANDS_OUT = 60.0
_CLEAR = 4.0
_GRID = 16


class Found(NamedTuple):
    places: dict[str, Place | None]
    speed: float | None
    seen: int


class _Light(NamedTuple):
    light: CalibratedLight
    time: float


def find_comet(
    folder: File, job: Job, sources: Sources = None, marks: Marks | None = None, guide: Marks | None = None
) -> Found:
    marks = marks or {}
    registered = [i for i in calibrated_in(folder, sources=sources) if i.registration and i.registration.transform]
    if len(registered) < 2:
        raise ValueError("At least two lights with stars that match are needed")
    lights = _timed(registered)
    used = [i for i in lights if i.light.registration and i.light.registration.enabled]
    if len(used) < 2:
        raise ValueError("At least two lights in use have to say when they were taken")
    known = [i for i in lights if i.light.frame.path in marks]
    if len({i.time for i in known}) >= 2:
        start = _through(known, marks)
        job.log(f"Following the {len(known)} places that were set by hand")
        near = 0.0
    elif guide and len(expected := [i for i in lights if i.light.frame.path in guide]) >= 2:
        start = _through(expected, guide)
        job.log("Starting from where the comet is expected")
        near = 0.0
    else:
        job.part(0, 0.6)
        start, near = _search(used, known, marks, job)
    job.part(0.6, 0.98)
    path, off = _measure(used, start, near, marks, job)
    return _keep(registered, lights, path, off, marks, job)


def _timed(lights: Sequence[CalibratedLight]) -> list[_Light]:
    times = [(i, middle_of(i.frame)) for i in lights]
    known = [(i, t) for i, t in times if t is not None]
    first: datetime | None = min((t for _, t in known), default=None)
    if first is None:
        raise ValueError("The lights don't say when they were taken, so the comet's way can't be worked out")
    return sorted((_Light(i, (t - first).total_seconds()) for i, t in known), key=lambda i: i.time)


def _on_reference(light: CalibratedLight, place: tuple[float, float]) -> tuple[float, float]:
    assert light.registration and light.registration.transform
    return on_reference(light.registration.transform, place)


def _on_light(light: CalibratedLight, places: Points) -> Points:
    assert light.registration and light.registration.transform
    return light.registration.transform(places)


def _through(lights: list[_Light], marks: Marks) -> Path:
    places = np.array([_on_reference(i.light, marks[i.light.frame.path]) for i in lights])
    return fit_path(np.array([i.time for i in lights]), places, np.ones(len(lights), bool))[0]


def _grey(light: CalibratedLight) -> tuple[Pixels, float]:
    try:
        return grey_of(read_redshift(File(light.frame.path)).raw)
    except (OSError, ValueError) as err:
        raise ValueError(f"{light.frame.name}: {err}") from err


def _search(used: list[_Light], known: list[_Light], marks: Marks, job: Job) -> tuple[Path, float]:
    picked = used
    if len(used) > _SEARCHED:
        picked = [used[i] for i in np.unique(np.linspace(0, len(used) - 1, _SEARCHED).round().astype(int))]
    first = picked[0].light.registration
    assert first and first.size
    width, height = first.size
    side = max(1, -(-max(width, height) // _SIDE))
    job.log(f"Looking for what moves between the stars, on {len(picked)} lights")
    shape = height // side, width // side
    small = np.empty((len(picked), *shape), np.float32)
    for i, (_, picture) in enumerate(job.each(lambda i: _small(i.light, side, shape), picked)):
        small[i] = picture
        job.progress(0.7 * (i + 1) / len(picked))
    stars = _stars_alone(small)
    things = [_things(picture, stars) for picture in small]
    del small
    job.check()
    times = np.array([i.time for i in picked])
    sensor = [
        _on_light(i.light, (t[:, :2]) * side) / side if len(t) else np.empty((0, 2))
        for i, t in zip(picked, things, strict=True)
    ]
    near = None
    if known:
        one = known[0]
        near = one.time, np.array(_on_reference(one.light, marks[one.light.frame.path])) / side
    way = _best_way(times, things, sensor, near)
    job.progress(1)
    if way is None:
        raise ValueError(
            "No comet was found that moves between the stars. Mark it on the first and on the last light, "
            "and the app works out the rest."
        )
    places, at = way
    path, _ = fit_path(times[at], places * side)
    return path, _NEAR * side


def _small(light: CalibratedLight, side: int, shape: tuple[int, int]) -> Pixels:
    grey, shift = _grey(light)
    rows, columns = grey.shape[0] // side, grey.shape[1] // side
    if side > 1:
        binned: Pixels = grey[: rows * side, : columns * side].reshape(rows, side, columns, side).mean(axis=(1, 3), dtype=np.float32)
    else:
        binned = np.ascontiguousarray(grey)
    median, deviation = level_of(binned)
    out: Pixels = np.zeros(shape, np.float32)
    marks: Pixels = np.zeros(shape, np.float32)
    x = _GRID * np.arange(shape[1] // _GRID + 2.0)
    y = _GRID * np.arange(shape[0] // _GRID + 2.0)
    corners = np.stack(np.meshgrid(x, y), axis=-1)
    grid = (_on_light(light, corners.reshape(-1, 2) * side) - shift).reshape(corners.shape) / side
    factor = 1 / max(deviation, 1e-9)
    add_resampled(binned, grid, _GRID, factor, -median * factor, out, 0, shape[0])
    add_resampled(np.zeros_like(binned), grid, _GRID, 1.0, 1.0, marks, 0, shape[0])
    out[marks == 0] = np.nan
    return out


def _stars_alone(small: Pixels) -> Pixels:
    rank = int(_LOW * (len(small) - 1))
    out = np.empty(small.shape[1:], np.float32)

    def work(y0: int, y1: int) -> None:
        out[y0:y1] = np.partition(small[:, y0:y1], rank, axis=0)[rank]

    for_rows(small.shape[1], work)
    return out


def _things(picture: Pixels, stars: Pixels) -> Numbers:
    left = picture - stars
    missing = ~np.isfinite(left)
    left[missing] = 0
    left -= np.float32(np.median(left[~missing])) if not missing.all() else 0
    left /= 1 + np.maximum(np.nan_to_num(stars), 0) * np.float32(0.15)
    left[missing] = 0
    steps = [left]
    for gap in (1, 2, 4, 8):
        following = np.empty_like(left)
        loops.smooth(steps[-1], following, gap, 0, len(left))
        steps.append(following)
    found = []
    for fine, coarse in ((steps[1], steps[3]), (steps[2], steps[4])):
        sample = (fine - coarse)[::3, ::3]
        spread = 1.4826 * float(np.median(np.abs(sample - np.median(sample))))
        if not spread:
            continue
        peaks = loops.find_peaks(fine, coarse, _ABOVE * spread, 0, len(left))
        if len(peaks):
            x, y = peaks[:, 0], peaks[:, 1]
            found.append(np.stack([x + 0.5, y + 0.5, (fine - coarse)[y, x] / spread], axis=1))
    if not found:
        return np.empty((0, 3))
    things = np.concatenate(found)
    things = things[np.argsort(-things[:, 2])]
    kept: list[NDArray[np.float64]] = []
    for thing in things:
        if all(np.hypot(*(thing[:2] - other[:2])) > 3 for other in kept):
            kept.append(thing)
        if len(kept) == _PER_LIGHT:
            break
    return np.array(kept)


def _best_way(
    times: Numbers, things: list[Numbers], sensor: list[Points], near: tuple[float, Points] | None
) -> tuple[Points, NDArray[np.int64]] | None:
    count = len(times)
    whole = float(np.ptp(times))
    if not whole:
        return None
    places = np.full((count, _PER_LIGHT, 2), np.inf)
    strength = np.zeros((count, _PER_LIGHT))
    for i, t in enumerate(things):
        places[i, : len(t)] = t[:, :2]
        strength[i, : len(t)] = np.minimum(t[:, 2], _STANDS_OUT)
    early = [i for i in range(count) if times[i] <= times[0] + whole / 3]
    late = [i for i in range(count) if times[i] >= times[-1] - whole / 3]
    least = max(2, int(np.ceil(_SEEN * count))) if count < 4 else max(3, int(np.ceil(_SEEN * count)))
    best: tuple[float, NDArray[np.int64], NDArray[np.int64]] | None = None
    rows = np.arange(count)
    for a in early:
        for b in late:
            if times[b] <= times[a]:
                continue
            for p in things[a][:, :2]:
                speed = (places[b, : len(things[b])] - p) / (times[b] - times[a])
                speed = speed[np.hypot(*speed.T) * whole > _LEAST_WAY]
                if near is not None and len(speed):
                    there = p + speed * (near[0] - times[a])
                    speed = speed[np.hypot(*(there - near[1]).T) < 3 * _NEAR]
                if not len(speed):
                    continue
                way = p + speed[:, None] * (times - times[a])[None, :, None]
                far = np.hypot(*np.moveaxis(places[None] - way[:, :, None], -1, 0))
                which = far.argmin(axis=2)
                hit = np.take_along_axis(far, which[..., None], 2)[..., 0] < _NEAR
                score = np.where(hit, strength[rows, which], 0).sum(axis=1)
                score[hit.sum(axis=1) < least] = 0
                for s in np.argsort(-score):
                    if not score[s] or (best and score[s] <= best[0]):
                        break
                    at = np.flatnonzero(hit[s])
                    if not _stays(sensor, at, which[s]):
                        best = float(score[s]), at, which[s]
                        break
    if best is None:
        return None
    _, at, which_ = best
    return places[at, which_[at]], at


def _stays(sensor: list[Points], at: NDArray[np.int64], which: NDArray[np.int64]) -> bool:
    spots = np.array([sensor[i][which[i]] for i in at])
    return len(spots) >= 3 and bool((np.ptp(spots, axis=0) < 1.5).all())


def _measure(
    used: list[_Light], start: Path, near: float, marks: Marks, job: Job
) -> tuple[Path, dict[str, float]]:
    times = np.array([i.time for i in used])
    expected = start(times)
    cuts: list[tuple[Pixels, Points]] = []
    sizes = [i.light.registration.fwhm for i in used if i.light.registration and i.light.registration.fwhm]
    sharp = max(1.3 * float(np.median(sizes)) if sizes else 3.0, 3.0)
    wide = max(2 * sharp, near)
    reach = int(6 * wide) + 8

    def cut(i: int) -> tuple[Pixels, Points]:
        job.check()
        light = used[i].light
        grey, shift = _grey(light)
        x, y = _on_light(light, expected[i][None])[0] - shift
        x0, y0 = (max(int(v) - reach, 0) for v in (x, y))
        part = grey[y0 : max(int(y) + reach, 0), x0 : max(int(x) + reach, 0)].astype(np.float32)
        return part, np.array([x0 + shift, y0 + shift], np.float64)

    with ThreadPoolExecutor(min(4, WORKERS), thread_name_prefix="lights") as pool:
        for i, one in enumerate(pool.map(cut, range(len(used)))):
            cuts.append(one)
            job.progress((i + 1) / len(used))

    path = start
    off: dict[str, float] = {}
    for sigma in (wide, sharp, sharp):
        places, good = np.empty((len(used), 2)), np.zeros(len(used), bool)
        by_hand = np.array([i.light.frame.path in marks for i in used])
        there = path(times)
        for i, (light, (part, corner)) in enumerate(zip(used, cuts, strict=True)):
            if by_hand[i]:
                places[i], good[i] = _on_reference(light.light, marks[light.light.frame.path]), True
                continue
            x, y = _on_light(light.light, there[i][None])[0] - corner
            if min(part.shape, default=0) < 3 or not (0 <= x < part.shape[1] and 0 <= y < part.shape[0]):
                continue
            cx, cy, clear = kernels.centre(part, x, y, sigma, 40)
            if clear > _CLEAR and np.hypot(cx - x, cy - y) < 2 * sigma:
                at = _on_reference(light.light, (float(cx + corner[0]), float(cy + corner[1])))
                places[i], good[i] = at, True
        if good.sum() < 2 or len(np.unique(times[good])) < 2:
            break
        path, agree = fit_path(times[good], places[good], by_hand[good])
        left = np.hypot(*(path(times[good]) - places[good]).T)
        names = [used[i].light.frame.path for i in np.flatnonzero(good)]
        off = {name: float(v) for name, v, ok in zip(names, left, agree, strict=True) if ok}
    return path, off


def centre_near(path: File, place: tuple[float, float], sigma: float) -> tuple[float, float]:
    grey, shift = grey_of(read_redshift(path).raw)
    x, y = centre_on(grey, (place[0] - shift, place[1] - shift), sigma)
    return x + shift, y + shift


def centre_on(grey: Pixels, place: tuple[float, float], sigma: float) -> tuple[float, float]:
    x, y = place
    for size in (sigma, max(sigma / 2, 2.0)):
        cx, cy, clear = kernels.centre(grey, x, y, size, 40)
        if clear < _CLEAR or np.hypot(cx - place[0], cy - place[1]) > 2 * sigma:
            break
        x, y = float(cx), float(cy)
    return x, y


def _keep(
    registered: list[CalibratedLight], lights: list[_Light], path: Path, off: dict[str, float], marks: Marks, job: Job
) -> Found:
    places: dict[str, Place | None] = {i.frame.path: None for i in registered}
    for light, time in lights:
        name = light.frame.path
        if name in marks:
            x, y = marks[name]
        else:
            x, y = _on_light(light, path(np.array([time])))[0].tolist()
        if not (0 <= x < light.frame.width and 0 <= y < light.frame.height):
            job.log(f"{light.frame.name}: the comet is outside")
            continue
        by: Literal["hand", "found", "path"] = "hand" if name in marks else "found" if name in off else "path"
        places[name] = Place(x=x, y=y, by=by, off=off.get(name))
    job.check()
    save_places(places)
    ends = path(np.array([lights[0].time, lights[-1].time]))
    whole = lights[-1].time - lights[0].time
    speed = float(np.hypot(*(ends[1] - ends[0]))) / whole * 3600 if whole else None
    typical = float(np.median(list(off.values()))) if off else None
    job.log(f"Seen on {len(off)} of {len(lights)} lights" + (f", {typical:.2f} px from its way" if typical is not None else ""))
    if speed is not None:
        job.log(f"It moves {speed:.1f} px an hour")
    job.progress(1)
    return Found(places, speed, len(off))
