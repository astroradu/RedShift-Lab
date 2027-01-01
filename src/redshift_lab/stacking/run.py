from collections import Counter
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, field_validator

from redshift_lab.comet.path import comet_shifts, shifted
from redshift_lab.comet.stars import add_layer, blurred, comet_layer, star_layer
from redshift_lab.correction.files import COPIES, Applied, corrections_of, usable
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.mosaic import COLOUR_CAMERA, COLOURS
from redshift_lab.imaging.readers import BLACK, Header, Raw
from redshift_lab.imaging.redshift import (
    SUFFIX,
    Project,
    read_redshift_header,
    update_metadata,
    write_redshift,
)
from redshift_lab.integration.output import (
    free_path,
    name_days,
    name_part,
    saved_entry,
)
from redshift_lab.integration.results import CalibratedLight, calibrated_in
from redshift_lab.integration.times import times_in
from redshift_lab.jobs import Job
from redshift_lab.measure.scan import (
    CLEAR,
    LIFT,
    MIN_STARS,
    find_peaks,
    find_stars,
    level_of,
    measure_noise,
    robust_mean,
)
from redshift_lab.registration.files import (
    Area,
    Registration,
    Sources,
    registered_in,
)
from redshift_lab.registration.quality import is_current
from redshift_lab.stacking.combine import VERSION, Combined, Settings, combine
from redshift_lab.stacking.dither import Sampling, sampling_of
from redshift_lab.stacking.drizzle import DROP, Scale
from redshift_lab.stacking.drizzle import VERSION as DRIZZLE_VERSION
from redshift_lab.stacking.light import open_corrected
from redshift_lab.stacking.planes import FILLING, planes_of, room_for
from redshift_lab.stacking.scale import (
    Light,
    Numbers,
    camera_gain,
    sky_of,
    weights_of,
)

_REPLACED = {
    *("IMAGETYP", "FRAME", "FILTER", "EXPTIME", "EXPOSURE", "DATE-LOC", "DATE-OBS", "NCOMBINE"),
    *("BZERO", "BSCALE", "WCSAXES", "RADESYS", "LONPOLE", "LATPOLE", "EQUINOX"),
    *("BAYERPAT", "XBAYROFF", "YBAYROFF", "COLORSRC", *BLACK),
}
_OF_ONE_LIGHT = ("CTYPE", "CRPIX", "CRVAL", "CUNIT", "CDELT", "CROTA", "CD1_", "CD2_", "PC1_", "PC2_")

_NOTHING: Pixels = np.empty((0, 0), np.float32)
_PIXEL_SIZES = ("XPIXSZ", "YPIXSZ")


type Follows = Literal["stars", "comet"]
type Comets = dict[tuple[str | None, int | None], Pixels]


class Choice(Settings):
    filter: str | None
    drizzle: list[Scale] = Field(default_factory=list)
    follows: Follows | None = None
    remove_stars: bool = False

    @field_validator("drizzle")
    @classmethod
    def _once(cls, scales: list[Scale]) -> list[Scale]:
        return sorted(set(scales))


class StackedLight(BaseModel):
    source: str
    name: str
    weight: float
    sky: float
    signal: float
    noise: float
    fwhm: float
    rejected: float
    taken: datetime | None = None
    exposure: float | None = None
    gain: float | None = None
    temperature: float | None = None
    stars: int | None = None
    eccentricity: float | None = None
    error: float | None = None
    repaired: int | None = None
    comet: tuple[float, float] | None = None
    deconvolved: bool = False


class CalibrationFiles(BaseModel):
    kind: Literal["dark", "bias", "flat"]
    files: list[str]
    lights: int


class StackCorrection(BaseModel):
    version: str
    gradient: bool
    normalize: bool
    reference: str | None
    notes: list[str]
    deconvolve: bool = False


class Drizzle(BaseModel):
    version: str
    scale: Scale
    drop: float
    filled: float
    sampling: Sampling


class Stack(BaseModel):
    path: str = ""
    version: str
    filter: str | None
    colour: bool = False
    settings: Settings
    area: Area
    exposure: float | None
    noise: float | None
    fwhm: float | None
    lights: list[StackedLight]
    applied: str
    correction: StackCorrection | None = None
    drizzle: Drizzle | None = None
    card: str | None = None
    follows: Follows | None = None
    stars_removed: bool = False
    calibration: list[CalibrationFiles] = []
    seconds: dict[str, float] = {}
    earlier: dict[str, float] = {}


class Made(NamedTuple):
    stack: Stack
    high: NDArray[np.uint16]
    low: NDArray[np.uint16]
    drizzled: list[Stack]


class FilterSampling(Sampling):
    filter: str | None


class _Opened(NamedTuple):
    entry: CalibratedLight
    raw: Pixels | None
    sky: float


def stack_lights(
    folder: Path, choices: list[Choice], job: Job, sources: Sources = None, gpu: bool = False
) -> list[Made]:
    lights = _usable(folder, job, sources)
    for choice in choices:
        if not any(i.frame.filter == choice.filter for i in lights):
            raise ValueError(f"No light in use has the filter {choice.filter}")
    if any(c.follows == "comet" for c in choices):
        unknown = [i.frame.name for i in lights if not i.comet]
        lights = [i for i in lights if i.comet]
        if unknown:
            job.log(f"Left out, as the comet's place isn't known on them: {', '.join(unknown)}")
        if not lights:
            raise ValueError("The comet's place isn't known on any light. Find it first.")
    choices = sorted(choices, key=lambda c: c.follows != "comet")
    comets: Comets = {}
    if any(c.follows for c in choices):
        lights = [_unframed(i) for i in lights]
    corrections = {}
    for choice in choices:
        used = [i for i in lights if i.frame.filter == choice.filter]
        corrections[choice.filter] = corrections_of(used)
        if any(i.frame.pattern for i in used):
            if not all(i.frame.pattern for i in used):
                raise ValueError("Mono lights can't be mixed with those of a colour camera")
            if choice.drizzle:
                raise ValueError("Drizzle isn't available for lights of a colour camera yet")
    mono = [i for i in lights if not i.frame.pattern]
    with room_for(mono, folder) as room:
        planes = {i.frame.path: plane for i, plane in zip(mono, room, strict=True)}
        with job.timed("read"):
            skies = _open_all(lights, planes, {c.filter for c in choices}, job)
            gains = _gains(skies)
        each = job.seconds["read"] / sum(
            i.entry.frame.filter == c.filter for i in skies for c in choices
        )
        made = []
        for n, choice in enumerate(choices):
            with job.within(0.1 + 0.9 * n / len(choices), 0.1 + 0.9 * (n + 1) / len(choices)):
                opened = [i for i in skies if i.entry.frame.filter == choice.filter]
                job.seconds = {"read": each * len(opened)}
                if opened[0].entry.frame.pattern:
                    made.append(_stack_colours(folder, opened, choice, job, gpu, comets))
                else:
                    made.append(_stack(folder, opened, gains, corrections[choice.filter], choice, job, gpu, comets))
    job.progress(1)
    return made


def _unframed(light: CalibratedLight) -> CalibratedLight:
    assert light.registration
    return light.model_copy(update={"registration": light.registration.model_copy(update={"frame": None})})


def stacks_in(folder: Path, sources: Sources = None) -> list[Stack]:
    found = []
    for path in folder.glob(f"*{SUFFIX}"):
        if path.name.startswith("."):
            continue
        try:
            entry = read_redshift_header(path)[0]["metadata"].get("stack")
        except Exception:
            continue
        if entry:
            stack = Stack.model_validate({**entry, "path": str(path)})
            if sources is None or any(i.source in sources for i in stack.lights):
                found.append(stack)
    found.sort(key=lambda s: s.drizzle.scale if s.drizzle else 0)
    return sorted(found, key=lambda s: s.applied, reverse=True)


def samplings_in(folder: Path, sources: Sources = None) -> list[FilterSampling]:
    filters: dict[str | None, list[Registration]] = {}
    for light in calibrated_in(folder, sources=sources):
        registration = light.registration
        if registration and usable(light) and not light.frame.pattern:
            filters.setdefault(light.frame.filter, []).append(registration)
    out = []
    for name, used in filters.items():
        found = sampling_of([i.transform for i in used if i.transform], _framing(used[0]))
        out.append(FilterSampling(filter=name, **found.model_dump()))
    return out


def _framing(registration: Registration) -> Area:
    assert registration.size
    width, height = registration.size
    return registration.frame or Area(x=0, y=0, width=width, height=height)


class Registered(BaseModel):
    count: int
    bytes: int
    gone: int


def registered_lights(folder: Path, sources: Sources = None) -> Registered:
    paths = registered_in(folder, sources)
    originals = [str(saved_entry(p, "calibration", "source")) for p in paths]
    return Registered(
        count=len(paths),
        bytes=sum(p.stat().st_size for p in (*paths, *_copies(folder, set(originals)))),
        gone=sum(not Path(s).is_file() for s in originals),
    )


def delete_registered(folder: Path, sources: Sources = None) -> None:
    paths = registered_in(folder, sources)
    copies = _copies(folder, {str(saved_entry(p, "calibration", "source")) for p in paths})
    for path in (*copies, *paths):
        path.unlink()
    with suppress(OSError):
        (folder / COPIES).rmdir()


def _copies(folder: Path, sources: set[str]) -> list[Path]:
    paths = (folder / COPIES).glob(f"*{SUFFIX}")
    return [p for p in paths if saved_entry(p, "deconvolved", "source") in sources]


def _usable(folder: Path, job: Job, sources: Sources) -> list[CalibratedLight]:
    lights = calibrated_in(folder, sources=sources)
    lights = [i for i in lights if i.registration and i.registration.transform]
    if not lights:
        raise ValueError("No light is registered")
    if not is_current(lights):
        raise ValueError("Measure the lights first")
    used = []
    for light in lights:
        assert light.registration and light.quality
        if not light.registration.enabled:
            continue
        if light.quality.problem or not light.quality.signal:
            job.log(f"Left out: {light.frame.name} ({light.quality.problem})")
        else:
            used.append(light)
    return used


def _open_all(
    lights: list[CalibratedLight], planes: dict[str, Pixels], wanted: set[str | None], job: Job
) -> list[_Opened]:
    def one(light: CalibratedLight) -> _Opened:
        if light.frame.pattern:
            return _Opened(light, None, 0)
        try:
            pixels = open_corrected(light, light.frame.filter in wanted, room=planes[light.frame.path])
        except (OSError, ValueError) as err:
            raise ValueError(f"{light.frame.name}: {err}") from err
        assert light.registration and light.registration.transform and light.quality
        sky = sky_of(pixels, light.registration.transform, light.quality.area)
        return _Opened(light, pixels, sky)

    job.part(0, 0.1)
    opened = []
    for _, light in job.each(one, lights):
        opened.append(light)
        job.progress(len(opened) / len(lights))
    return opened


def _gains(lights: list[_Opened], colour: int | None = None) -> dict[str, float]:
    lights = [i for i in lights if bool(i.entry.frame.pattern) == (colour is not None)]
    settings: dict[tuple[object, object], list[_Opened]] = {}
    for light in lights:
        settings.setdefault((light.entry.frame.gain, light.entry.frame.binning), []).append(light)
    out: dict[str, float] = {}
    for group in settings.values():
        noises = [i.entry.quality.of(colour).noise for i in group if i.entry.quality]
        for light, gain in zip(group, camera_gain([i.sky for i in group], noises), strict=True):
            out[light.entry.frame.path] = float(gain)
    return out


def _stack(
    folder: Path, opened: list[_Opened], gains: dict[str, float],
    corrections: list[Applied | None], choice: Choice, job: Job, gpu: bool, comets: Comets,
) -> Made:
    lights = _lights(opened, gains, corrections)
    area = _area_of(opened, job)
    result = _combine(lights, [i.entry for i in opened], area, choice, job, gpu, comets, choice.drizzle)
    return _keep(
        folder, opened, lights, area, result, result.pixels[None], corrections[0], choice, job
    )


def _stack_colours(
    folder: Path, opened: list[_Opened], choice: Choice, job: Job, gpu: bool, comets: Comets
) -> Made:
    entries = [i.entry for i in opened]
    qualities = [i.quality for i in entries if i.quality]
    transforms = [i.registration.transform for i in entries if i.registration]
    greys = [
        Light(_NOTHING, t, 0, q.signal, q.noise, 0, q.fwhm)
        for q, t in zip(qualities, transforms, strict=True)
        if t and q.signal and q.noise and q.fwhm
    ]
    weights = weights_of(greys, "optimal")
    area = _area_of(opened, job)
    results, skies = [], np.zeros(len(opened))
    for colour in range(COLOURS):
        with job.within(0.95 * colour / COLOURS, 0.95 * (colour + 1) / COLOURS):
            result, sky = _stack_colour(folder, entries, colour, weights, area, choice, job, gpu, comets)
        results.append(result)
        skies += sky / COLOURS
    whole = results[1]._replace(
        high=np.maximum.reduce([r.high for r in results]),
        low=np.maximum.reduce([r.low for r in results]),
        covered=np.minimum.reduce([r.covered for r in results]),
        rejected=np.mean([r.rejected for r in results], axis=0).tolist(),
    )
    job.part(0.95, 1)
    greys = [i._replace(sky=float(sky)) for i, sky in zip(greys, skies, strict=True)]
    pixels = np.stack([r.pixels for r in results])
    return _keep(
        folder, opened, greys, area, whole, pixels, corrections_of(entries)[0], choice, job
    )


def _stack_colour(
    folder: Path, entries: list[CalibratedLight], colour: int, weights: Numbers, area: Area,
    choice: Choice, job: Job, gpu: bool, comets: Comets,
) -> tuple[Combined, Numbers]:
    def one(pair: tuple[CalibratedLight, Pixels]) -> _Opened:
        entry, plane = pair
        assert entry.registration and entry.registration.transform and entry.quality
        sky = sky_of(plane, entry.registration.transform, entry.quality.area)
        return _Opened(entry, plane, sky)

    job.log(("Red", "Green", "Blue")[colour])
    corrections = corrections_of(entries, colour)
    with planes_of(entries, colour, folder, job) as planes:
        pairs = list(zip(entries, planes, strict=True))
        found = {pair[0].frame.path: opened for pair, opened in job.each(one, pairs)}
        now = [found[i.frame.path] for i in entries]
        lights = _lights(now, _gains(now, colour), corrections, colour)
        lights = [i._replace(weight=float(w)) for i, w in zip(lights, weights, strict=True)]
        with job.within(FILLING, 1):
            return _combine(lights, entries, area, choice, job, gpu, comets, colour=colour), np.array([i.sky for i in now])


def _combine(
    lights: list[Light], entries: list[CalibratedLight], area: Area, choice: Choice, job: Job, gpu: bool,
    comets: Comets, scales: Sequence[Scale] = (), colour: int | None = None,
) -> Combined:
    settings = Settings(weights=choice.weights, strength=choice.strength)
    few = len(lights) < 3
    if choice.follows is None or not all(i.comet for i in entries) or (few and choice.follows == "stars"):
        return combine(lights, area, settings, job, scales=scales, gpu=gpu)
    lights = [i if i.pixels.flags.writeable else i._replace(pixels=np.array(i.pixels)) for i in lights]
    shifts, key = comet_shifts(entries), (choice.filter, colour)
    moved = [i._replace(transform=shifted(i.transform, *by)) for i, by in zip(lights, shifts, strict=True)]
    if choice.follows == "comet" and (few or not choice.remove_stars):
        return combine(moved, area, settings, job, scales=scales, gpu=gpu)

    made = None
    begun = 0.0
    if choice.follows == "comet" or key not in comets:
        end = 1 if choice.follows == "comet" else 0.6
        job.log("Stacking the stars, to take them out of every light")
        with job.within(0, 0.4 * end):
            layer = star_layer(combine(lights, area, settings, job, gpu=gpu), float(np.median([i.fwhm for i in lights])))
        job.log("Taking the stars out")
        for _ in job.each(lambda i: add_layer(i, layer, -1), lights):
            pass
        with job.within(0.45 * end, end):
            made = combine(moved, area, settings, job, scales=scales, gpu=gpu)
        for _ in job.each(lambda i: add_layer(i, layer, 1), lights):
            pass
        comets[key] = comet_layer(made)
        begun = end
    if choice.follows == "comet":
        assert made
        return made

    job.log("Stacking the stars without the comet, which is added again as it moved")
    comet = comets[key]
    for _ in job.each(lambda i: add_layer(i, comet, -1), moved):
        pass
    with job.within(begun, 1):
        stars = combine(lights, area, settings, job, scales=scales, gpu=gpu)
    for _ in job.each(lambda i: add_layer(i, comet, 1), moved):
        pass
    blur = blurred(comet, lights, moved, stars.weights, area)
    return stars._replace(pixels=stars.pixels + np.float32(stars.signal) * blur)


def _lights(
    opened: list[_Opened], gains: dict[str, float], corrections: list[Applied | None],
    colour: int | None = None,
) -> list[Light]:
    lights = []
    for (entry, pixels, sky), correction in zip(opened, corrections, strict=True):
        assert entry.registration and entry.registration.transform and entry.quality
        quality, gain = entry.quality.of(colour), gains[entry.frame.path]
        assert pixels is not None and quality.signal and quality.noise and quality.fwhm
        light = Light(pixels, entry.registration.transform, sky, quality.signal, quality.noise, gain, quality.fwhm, correction)
        copy = entry.correction.deconvolved if entry.correction else None
        if copy:
            weight = float(weights_of([light], "optimal")[0])
            light = light._replace(fwhm=light.fwhm * copy.sharper, weight=weight)
        lights.append(light)
    return lights


def _area_of(opened: list[_Opened], job: Job) -> Area:
    first = opened[0].entry
    assert first.registration
    area = _framing(first.registration)
    name = first.frame.filter or "No filter"
    job.log(f"{name}: {len(opened)} lights, {area.width} × {area.height} px")
    return area


def _keep(
    folder: Path, opened: list[_Opened], lights: list[Light], area: Area, result: Combined,
    pixels: Pixels, done: Applied | None, choice: Choice, job: Job,
) -> Made:
    if not result.covered.any():
        raise ValueError(f"No light of the filter {choice.filter} covers the framing")
    job.check()
    settings = Settings(weights=choice.weights, strength=choice.strength)
    colour = len(pixels) > 1
    grey = np.average(pixels, axis=0, weights=(1, 2, 1)).astype(np.float32) if colour else pixels[0]
    with job.timed("measure"):
        noise, fwhm = _measure(grey, result.covered)
        of_drizzles = [_measure(d.pixels, d.covered) for d in result.drizzled]
    job.check()
    frames = [i.entry.frame for i in opened]
    times = [f.exposure for f in frames]
    stack = Stack(
        version=VERSION,
        filter=choice.filter,
        colour=colour,
        settings=settings,
        area=area,
        exposure=sum(t for t in times if t) if all(times) else None,
        noise=noise,
        fwhm=fwhm,
        lights=[
            StackedLight(
                source=i.entry.source or i.entry.frame.path,
                name=i.entry.frame.name,
                weight=result.weights[n],
                sky=light.sky,
                signal=light.signal,
                noise=light.noise,
                fwhm=(i.entry.quality.fwhm if i.entry.quality else None) or light.fwhm,
                rejected=result.rejected[n],
                taken=i.entry.frame.taken,
                exposure=i.entry.frame.exposure,
                gain=i.entry.frame.gain,
                temperature=i.entry.frame.temperature,
                stars=i.entry.quality.stars if i.entry.quality else None,
                eccentricity=i.entry.quality.eccentricity if i.entry.quality else None,
                error=i.entry.registration.error if i.entry.registration else None,
                repaired=_repaired(i.entry),
                deconvolved=bool(i.entry.correction and i.entry.correction.deconvolved),
                comet=(i.entry.comet.x, i.entry.comet.y) if choice.follows and i.entry.comet else None,
            )
            for n, (i, light) in enumerate(zip(opened, lights, strict=True))
        ],
        applied=datetime.now(UTC).isoformat(timespec="microseconds"),
        correction=StackCorrection.model_validate(done.own.model_dump()) if done else None,
        calibration=_calibration([i.entry for i in opened]),
        card=result.card,
        follows=choice.follows,
        stars_removed=choice.follows == "comet" and choice.remove_stars and len(opened) >= 3,
        earlier=times_in(folder),
    )
    taken: set[str] = set()
    path = free_path(folder, _name(stack, frames), taken, lambda _: False)
    sampling = sampling_of([i.transform for i in lights], area)
    drizzled = [
        stack.model_copy(
            update={
                "path": str(
                    free_path(folder, f"{path.stem}_drizzle{d.scale}x", taken, lambda _: False)
                ),
                "noise": measured[0],
                "fwhm": measured[1],
                "drizzle": Drizzle(
                    version=DRIZZLE_VERSION,
                    scale=d.scale,
                    drop=DROP[d.scale],
                    filled=d.filled,
                    sampling=sampling,
                ),
            }
        )
        for d, measured in zip(result.drizzled, of_drizzles, strict=True)
    ]
    stack.path = str(path)
    with job.timed("save"):
        _save(stack, pixels, result, opened)
        for one, d in zip(drizzled, result.drizzled, strict=True):
            _save(one, d.pixels[None], result, opened)
    for one in (stack, *drizzled):
        one.seconds = job.seconds
        update_metadata(Path(one.path), Path(one.path), stack=_entry(one))
    job.log(f"{path.name}: {_summary(stack, result)}")
    for one in drizzled:
        assert one.drizzle
        job.log(f"{Path(one.path).name}: {one.drizzle.filled:.2%} from the normal stack")
    return Made(stack, result.high, result.low, drizzled)


def _entry(stack: Stack) -> dict[str, Any]:
    return stack.model_dump(mode="json", exclude={"path"})


def _repaired(light: CalibratedLight) -> int | None:
    return None if light.hot is None or light.cold is None else light.hot + light.cold


def _calibration(lights: list[CalibratedLight]) -> list[CalibrationFiles]:
    kinds: tuple[Literal["dark", "bias", "flat"], ...] = ("dark", "bias", "flat")
    out = []
    for kind in kinds:
        sets = Counter(tuple(files) for i in lights if (files := getattr(i, kind)))
        out += [CalibrationFiles(kind=kind, files=list(f), lights=n) for f, n in sets.items()]
    return out


def _measure(image: Pixels, covered: NDArray[np.uint16]) -> tuple[float | None, float | None]:
    median, deviation = level_of(image[covered > 0][None])
    lifted = image - np.float32(median - LIFT * deviation)
    pixels = np.where(covered > 0, lifted, np.float32(0))
    try:
        noise, layers = measure_noise(pixels)
        stars = find_stars(pixels, find_peaks(layers, noise))
    except ValueError:
        return None, None
    clear = stars[stars[:, 5] > CLEAR]
    enough = len(clear) >= MIN_STARS
    return noise, robust_mean(np.sqrt(clear[:, 2] * clear[:, 3])) if enough else None


def _name(stack: Stack, frames: list[Any]) -> str:
    minutes = round(stack.exposure / 60) if stack.exposure else 0
    parts = [
        stack.follows or "stack",
        name_part(stack.filter) if stack.filter else None,
        f"{len(frames)}lights",
        f"{minutes // 60}h{minutes % 60:02d}min" if minutes else None,
        name_days([f.taken for f in frames if f.taken]),
    ]
    return "_".join(p for p in parts if p)


def _save(stack: Stack, pixels: Pixels, result: Combined, opened: list[_Opened]) -> None:
    best = opened[int(np.argmax(result.weights))].entry
    source = read_redshift_header(Path(best.frame.path))[0]
    dates = [i.entry.frame.taken for i in opened if i.entry.frame.taken]
    known = [
        ("IMAGETYP", "Master Light"),
        ("FILTER", stack.filter),
        ("EXPTIME", stack.exposure),
        ("DATE-LOC", min(dates).isoformat() if dates else None),
        ("NCOMBINE", len(opened)),
        (COLOUR_CAMERA[0], COLOUR_CAMERA[1] if stack.colour else None),
    ]
    scale = stack.drizzle.scale if stack.drizzle else 1
    kept: list[Header] = [
        (
            name,
            value / scale if name in _PIXEL_SIZES and isinstance(value, int | float) else value,
            comment,
        )
        for name, value, comment in source["metadata"]["headers"]
        if name not in _REPLACED and not str(name).startswith(_OF_ONE_LIGHT)
    ]
    headers = (*kept, *((name, value, "") for name, value in known if value is not None))
    raw = Raw(pixels, (0.0, 1.0), year=source["image"]["year"], headers=headers)
    write_redshift(Path(stack.path), Project(raw, stack=_entry(stack)))


def _summary(stack: Stack, result: Combined) -> str:
    lost = float(result.high.sum(dtype=float) + result.low.sum(dtype=float))
    share = lost / max(float(result.covered.sum(dtype=float)), 1)
    parts = [f"rejected {share:.2%}"]
    if stack.noise:
        parts.append(f"noise {stack.noise:.3e}")
    if stack.fwhm:
        parts.append(f"FWHM {stack.fwhm:.2f} px")
    return ", ".join(parts)
