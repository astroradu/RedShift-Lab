from contextlib import nullcontext, suppress
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from redshift_lab.correction import deconvolve as copies
from redshift_lab.correction.clean import Clean
from redshift_lab.correction.files import (
    VERSION,
    Applied,
    Correction,
    corrections_of,
    id_of,
    pack,
    usable,
)
from redshift_lab.correction.kernels import BOX
from redshift_lab.correction.maps import make_maps, middles
from redshift_lab.correction.scale import LEAST, star_scales
from redshift_lab.correction.solve import solve
from redshift_lab.correction.surface import Surface
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.mosaic import COLOURS
from redshift_lab.imaging.redshift import update_metadata
from redshift_lab.integration.results import CalibratedLight, calibrated_in
from redshift_lab.jobs import Job
from redshift_lab.registration.common import backwards
from redshift_lab.registration.files import Sources
from redshift_lab.registration.quality import is_current
from redshift_lab.stacking.light import open_corrected, open_light
from redshift_lab.stacking.scale import sky_of

UNEVEN = 0.25
GREEN = 1
_MOSTLY = 0.5
_THINNER = 4


class Corrected(BaseModel):
    filter: str | None
    lights: int
    reference: str | None
    notes: list[str]
    deconvolved: int = 0


class Wanted(BaseModel):
    gradient: bool
    normalize: bool
    references: dict[
        str, str
    ] = {}
    deconvolve: bool = False
    enhanced: dict[str, Clean] = {}


class View(NamedTuple):
    before: Pixels
    after: Pixels | None
    removed: Pixels | None


class _Found(NamedTuple):
    made: dict[str, Correction]
    paths: list[str]
    ranges: NDArray[np.float64]
    varies: NDArray[np.float32]
    notes: list[str]


_KEPT = 12
_found: dict[tuple[object, ...], _Found] = {}
_lock = Lock()


def correct(
    folder: Path,
    gradient: bool,
    normalize: bool,
    references: dict[str, str],
    job: Job,
    sources: Sources = None,
    enhanced: dict[str, Clean] | None = None,
    only: str | None = None,
    deconvolve: bool = False,
    gpu: bool = False,
) -> list[Corrected]:
    wanted = Wanted(
        gradient=gradient, normalize=normalize, references=references, enhanced=enhanced or {},
        deconvolve=deconvolve and normalize,
    )
    lights = calibrated_in(folder, sources=sources)
    registered = [i for i in lights if i.registration and i.registration.transform]
    if (gradient or normalize) and not is_current(registered):
        raise ValueError("Measure the lights first")
    made: dict[str, Correction] = {}
    results = []
    filters = list(dict.fromkeys(i.frame.filter for i in registered if usable(i)))
    if only is not None:
        filters = [i.frame.filter for i in registered if usable(i) and i.frame.path == only]
        if not filters:
            raise ValueError("This light isn't in use")
    end = 0.15 if wanted.deconvolve else 0.95
    if gradient or normalize:
        for n, name in enumerate(filters):
            used = [i for i in registered if usable(i) and i.frame.filter == name]
            with job.within(end * n / len(filters), end * (n + 1) / len(filters)):
                found, result = _correct(used, wanted, job)
            made |= found
            results.append(result.model_copy(update={"filter": name}))
            job.log(f"{name or 'No filter'}: {result.lights} lights corrected")
    if wanted.deconvolve:
        with job.within(end, 0.95):
            _make_copies([i for i in registered if usable(i)], made, results, job, only, gpu)
    job.check()
    if only is None:
        copies.tidy(folder, calibrated_in(folder))
        changed = [i for i in lights if i.correction or i.frame.path in made]
        for light in changed:
            path = Path(light.frame.path)
            correction = made.get(light.frame.path)
            update_metadata(path, path, correction=correction.model_dump() if correction else None)
    job.part(0, 1)
    job.progress(1)
    return results


def _correct(
    used: list[CalibratedLight], wanted: Wanted, job: Job | None
) -> tuple[dict[str, Correction], Corrected]:
    made, result = _evened(used, wanted, job)
    if made and wanted.deconvolve and wanted.normalize:
        made = _with_copies(used, made, result.reference)
    return made, result


def _evened(
    used: list[CalibratedLight], wanted: Wanted, job: Job | None
) -> tuple[dict[str, Correction], Corrected]:
    name = used[0].frame.filter or ""
    chosen, clean = wanted.references.get(name), wanted.enhanced.get(name)
    result = Corrected(filter=None, lights=0, reference=None, notes=[])
    if any(i.frame.channels > 1 for i in used):
        return {}, result.model_copy(update={"notes": ["colour"]})
    if len(used) == 1:
        return {}, result.model_copy(update={"notes": ["one_light"]})
    if not any(i.frame.pattern for i in used):
        made, result = _correct_one(used, wanted, chosen, chosen, job, None)
        return _with_clean(used, made, result.reference, clean), result
    if not all(i.frame.pattern for i in used):
        raise ValueError("Mono lights can't be mixed with those of a colour camera")
    done: dict[int, dict[str, Correction]] = {}
    reference, notes = chosen, []
    for n, colour in enumerate((GREEN, 0, 2)):
        with job.within(n / COLOURS, (n + 1) / COLOURS) if job else nullcontext():
            done[colour], result = _correct_one(used, wanted, reference, chosen, job, colour)
        reference = result.reference
        notes += [i for i in result.notes if i not in notes]
    made = {}
    for path in done[GREEN]:
        each = [done[c][path] for c in range(COLOURS)]
        worst = max(each, key=lambda i: i.gradient_range)
        said = list(dict.fromkeys(note for i in each for note in i.notes))
        made[path] = worst.model_copy(update={"colours": each, "notes": said})
    made = _with_clean(used, made, result.reference, clean)
    return made, result.model_copy(update={"notes": notes})


def _make_copies(
    used: list[CalibratedLight], made: dict[str, Correction], results: list[Corrected],
    job: Job, only: str | None, gpu: bool,
) -> None:
    chosen = []
    for result in results:
        mine = [i for i in used if i.frame.filter == result.filter and i.frame.path in made]
        for light in copies.worst(mine) if mine else []:
            if only is None or light.frame.path == only:
                chosen.append((light, _good_for(light, mine, result.reference), result))
    waiting = [i for i in chosen if not copies.known(*i[:2])]
    for n, (light, good, _) in enumerate(waiting):
        job.check()
        job.log(f"Deconvolution of {light.frame.name}, {n + 1} of {len(waiting)}")
        with job.within(n / len(waiting), (n + 1) / len(waiting)):
            copies.make(light, good, job, gpu)
    for light, good, result in chosen:
        path = light.frame.path
        made[path] = made[path].model_copy(update={"deconvolved": copies.known(light, good)})
        result.deconvolved += 1


def _good_for(
    light: CalibratedLight, used: list[CalibratedLight], reference: str | None
) -> CalibratedLight | None:
    return next((i for i in used if i.source == reference and i is not light), None)


def _with_copies(
    used: list[CalibratedLight], made: dict[str, Correction], reference: str | None
) -> dict[str, Correction]:
    out = {path: c.model_copy(update={"deconvolve": True}) for path, c in made.items()}
    for light in copies.worst(used):
        path = light.frame.path
        found = copies.known(light, _good_for(light, used, reference))
        out[path] = out[path].model_copy(update={"deconvolved": found})
    return out


def _with_clean(
    used: list[CalibratedLight],
    made: dict[str, Correction],
    reference: str | None,
    clean: Clean | None,
) -> dict[str, Correction]:
    if not clean or reference != clean.source:
        return made
    own = {i.frame.path for i in used if i.source == reference}
    return {
        path: c.model_copy(update={"enhanced": clean.id, "clean": clean if path in own else None})
        for path, c in made.items()
    }


def _correct_one(
    used: list[CalibratedLight], choice: Wanted, wanted: str | None,
    chosen: str | None, job: Job | None, colour: int | None,
) -> tuple[dict[str, Correction], Corrected]:
    paths = tuple(sorted(i.frame.path for i in used))
    key = (id_of(used), paths, choice.gradient, colour)
    with _lock:
        found = _found.get(key)
    if not found:
        if not job:
            raise LookupError("Not worked out yet")
        found = _find(used, choice.gradient, job, colour)
        with _lock:
            _found[key] = found
            while len(_found) > _KEPT:
                del _found[next(iter(_found))]
    by_path = {i.frame.path: i for i in used}
    ordered = [by_path[path] for path in found.paths]
    reference = (
        _reference(ordered, found.ranges, found.varies, wanted) if choice.normalize else None
    )
    update = {
        "normalize": choice.normalize,
        "reference": reference,
        "by_hand": reference is not None and reference == chosen,
    }
    made = {path: c.model_copy(update=update) for path, c in found.made.items()}
    return made, Corrected(filter=None, lights=len(used), reference=reference, notes=found.notes)


def _find(used: list[CalibratedLight], gradient: bool, job: Job, colour: int | None) -> _Found:
    used = sorted(
        used, key=lambda i: i.frame.taken or datetime.max
    )
    job.part(0, 0.55)
    scales, stars = star_scales(used, job, colour)
    job.part(0.55, 0.9)
    maps = make_maps(used, job, colour)
    scale, varies = np.ones_like(maps.pixels), np.empty(len(used), np.float32)
    for i, (own, surface, size) in enumerate(zip(scale, scales, maps.sizes, strict=True)):
        part = np.exp(surface.at(middles(*size), *size))
        own[: part.shape[0], : part.shape[1]] = part
        varies[i] = np.ptp(part)
    job.part(0.9, 1)
    solved = solve(
        maps, scale, varies <= UNEVEN, shared=gradient and len(used) > 2, sensor=gradient, job=job
    )

    notes = []
    if len(used) == 2:
        notes.append("two_lights")
    elif gradient and solved.kept > _MOSTLY:
        notes.append("one_night" if len(set(maps.pointing.tolist())) == 1 else "shared_stays")
    if stars < LEAST:
        notes.append("few_stars")
    ranges = []
    for i, size in enumerate(maps.sizes):
        here = middles(*size)
        there = maps.back[i, : here.shape[0], : here.shape[1]]
        behind = solved.background[i].at(here, *size) + solved.shared.at(there, *maps.size)
        ranges.append(float(np.ptp(behind)) / maps.level[i])
    if solved.unsure:
        notes.append("sensor_unsure")
    dust = [
        None if d is None else d[: size[1] // BOX, : size[0] // BOX]
        for d, size in zip(map(solved.sensor.get, maps.night.tolist()), maps.sizes, strict=True)
    ]
    identity = id_of(used)
    made = {
        light.frame.path: Correction(
            version=VERSION,
            id=identity,
            gradient=gradient,
            normalize=False,
            reference=None,
            by_hand=False,
            lights=len(used),
            size=maps.sizes[i],
            level=float(maps.level[i]),
            scale=_short(scales[i]),
            background=_short(solved.background[i]),
            shared=_short(solved.shared),
            sensor=None if (d := dust[i]) is None else pack(d),
            gradient_range=ranges[i],
            scale_range=float(varies[i]),
            donuts=0 if d is None else float((d != 0).mean()),
            notes=[*notes, *(["uneven"] if varies[i] > UNEVEN else [])],
        )
        for i, light in enumerate(used)
    }
    return _Found(made, [i.frame.path for i in used], np.array(ranges), varies, notes)


def _short(surface: Surface) -> Surface:
    return Surface(order=surface.order, factors=[float(f"{f:.7g}") for f in surface.factors])


def _reference(
    used: list[CalibratedLight],
    gradients: NDArray[np.float64],
    varies: NDArray[np.float32],
    chosen: str | None,
) -> str | None:
    if any(i.source == chosen for i in used):
        return chosen
    good = (gradients <= np.median(gradients)) & (varies <= UNEVEN)
    if not good.any():
        good = gradients <= np.median(gradients)
    scores = np.array([_score(i) for i in used])
    return used[int(np.argmax(np.where(good, scores, -1)))].source


def _score(light: CalibratedLight) -> float:
    q = light.quality
    if not q or not q.signal or not q.noise or not q.fwhm or not q.stars:
        return 0.0
    round_ = np.sqrt(1 - (q.eccentricity or 0) ** 2)
    return float((q.signal / q.noise) ** 2 / q.fwhm * round_ * np.sqrt(q.stars))


def drafts(folder: Path, wanted: Wanted, sources: Sources = None) -> dict[str, Correction]:
    lights = [i for i in calibrated_in(folder, sources=sources) if usable(i)]
    made: dict[str, Correction] = {}
    if wanted.gradient or wanted.normalize:
        for name in dict.fromkeys(i.frame.filter for i in lights):
            with suppress(LookupError):
                made |= _correct([i for i in lights if i.frame.filter == name], wanted, None)[0]
    return made


def view(folder: Path, path: str, sources: Sources = None, wanted: Wanted | None = None) -> View:
    lights = [i for i in calibrated_in(folder, sources=sources) if usable(i)]
    light = next((i for i in lights if i.frame.path == path), None)
    if light is None:
        raise ValueError("This light isn't in use")
    used = [i for i in lights if i.frame.filter == light.frame.filter]
    if wanted and not _is_saved(used, wanted):
        made = drafts(folder, wanted, sources)
        used = [i.model_copy(update={"correction": made.get(i.frame.path)}) for i in used]
        light = next(i for i in used if i.frame.path == path)
    colours = range(COLOURS) if light.frame.pattern else (None,)
    if wanted and light.correction is None:
        return View(np.concatenate([_small(light, c)[None] for c in colours]), None, None)
    corrections_of(used)
    if light.correction is None:
        raise ValueError("This light has no correction")
    shown = [_view(light, corrections_of(used, c)[used.index(light)], c) for c in colours]
    before, after, removed = (np.concatenate(planes) for planes in zip(*shown, strict=True))
    return View(before, after, removed)


def _is_saved(used: list[CalibratedLight], wanted: Wanted) -> bool:
    now, name = id_of(used), used[0].frame.filter or ""
    chosen, clean = wanted.references.get(name), wanted.enhanced.get(name)
    if not (wanted.gradient or wanted.normalize):
        return False
    for c in (i.correction for i in used):
        if (
            c is None
            or c.id != now
            or (c.gradient, c.normalize) != (wanted.gradient, wanted.normalize)
            or c.deconvolve != (wanted.deconvolve and wanted.normalize)
        ):
            return False
        if c.normalize and (c.reference != chosen if chosen else c.by_hand):
            return False
        if c.enhanced != (clean.id if clean and clean.source == c.reference else None):
            return False
    return True


def _small(light: CalibratedLight, colour: int | None) -> Pixels:
    pixels = open_light(Path(light.frame.path), check=False, colours=False, colour=colour)
    rows, columns = pixels.shape[0] // _THINNER, pixels.shape[1] // _THINNER
    cut = pixels[: rows * _THINNER, : columns * _THINNER]
    out: Pixels = cut.reshape(rows, _THINNER, columns, _THINNER).mean(axis=(1, 3), dtype=np.float32)
    return out


def _view(
    light: CalibratedLight, applied: Applied | None, colour: int | None
) -> tuple[Pixels, Pixels, Pixels]:
    registration = light.registration
    assert applied and light.quality and registration and registration.transform
    assert registration.size
    quality = light.quality.of(colour)
    assert quality.signal
    pixels = open_light(Path(light.frame.path), check=False, colours=False, colour=colour)
    rows, columns = pixels.shape[0] // _THINNER, pixels.shape[1] // _THINNER
    x, y = _THINNER * (np.arange(columns) + 0.5), _THINNER * (np.arange(rows) + 0.5)
    here = np.stack(np.meshgrid(x, y), axis=-1)
    there = backwards(registration.transform, *registration.size)(here.reshape(-1, 2))
    gain, offset, _ = applied.at(here, there.reshape(here.shape))
    sky = sky_of(pixels, registration.transform, quality.area)
    if light.correction and light.correction.deconvolved:
        cut = np.s_[: rows * _THINNER, : columns * _THINNER]
        before, start = pixels[cut], open_corrected(light, check=False, colour=colour)[cut]
        gain, offset = (i.repeat(_THINNER, 0).repeat(_THINNER, 1) for i in (gain, offset))
    else:
        before = start = _small(light, colour)
    after = (start * gain - offset * quality.signal + sky).astype(np.float32)
    return before[None], after[None], (before - after)[None]
