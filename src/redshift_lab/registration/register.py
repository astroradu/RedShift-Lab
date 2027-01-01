from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from redshift_lab.imaging.redshift import read_redshift
from redshift_lab.integration.results import CalibratedLight, calibrated_in
from redshift_lab.jobs import Job
from redshift_lab.registration.align import Fit, Stars, align
from redshift_lab.registration.files import Registration, Sources, save_registration
from redshift_lab.registration.stars import stars_of
from redshift_lab.registration.transform import identity

_REFERENCES = 3
_ENOUGH = 0.8


class Failure(BaseModel):
    name: str
    reason: str


class Result(BaseModel):
    registered: int
    failed: list[Failure]
    measure_problem: str | None = None


class Light:
    def __init__(self, light: CalibratedLight) -> None:
        self.path, self.name = Path(light.frame.path), light.frame.name
        self.source = light.source or light.frame.path
        self.before = light.registration
        self.stars: Stars | None = None
        self.fit: Fit | None = None
        self.problem: str | None = None


def register(folder: Path, job: Job, sources: Sources = None) -> Result:
    return register_lights([Light(i) for i in calibrated_in(folder, sources=sources) if not i.frame.error], job)


def register_lights(lights: list[Light], job: Job) -> Result:
    if len(lights) < 2:
        raise ValueError("At least two calibrated lights are needed")

    for done, (light, _) in enumerate(job.each(_find_stars, lights), 1):
        if light.stars:
            job.log(
                f"{light.name}: {light.stars.total} stars, FWHM {light.stars.fwhm:.2f} px"
            )
        job.progress(0.8 * done / len(lights))

    good = [i for i in lights if i.stars]
    if not good:
        raise ValueError("No stars were found in any of the lights")
    best: tuple[Light, list[tuple[Light, Fit | str]]] | None = None
    for reference in sorted(good, key=_rank, reverse=True)[:_REFERENCES]:
        job.log(f"Aligning to {reference.name}")
        found = list(job.each(lambda light, to=reference: _align(to, light), good))
        if best is None or _aligned(found) > _aligned(best[1]):
            best = reference, found
        if _aligned(found) >= _ENOUGH * len(good):
            break
    assert best
    reference, found = best
    if _aligned(found) < 2:
        raise ValueError("The lights don't show the same stars")
    for light, fit in found:
        if isinstance(fit, str):
            light.problem = fit
        else:
            light.fit = fit
    job.progress(0.9)

    _save(lights, reference)
    failed = [Failure(name=i.name, reason=i.problem) for i in lights if i.problem]
    for light in lights:
        job.log(
            f"{light.name}: {light.problem}"
            if light.fit is None
            else f"{light.name}: {light.fit.error:.3f} px, {light.fit.pairs} stars"
        )
    job.progress(1)
    job.log(f"{len(lights) - len(failed)} registered, {len(failed)} failed")
    return Result(registered=len(lights) - len(failed), failed=failed)


def _find_stars(light: Light) -> None:
    try:
        light.stars = stars_of(read_redshift(light.path).raw)
    except Exception as err:
        light.problem = str(err) or type(err).__name__


def _rank(light: Light) -> tuple[bool, float]:
    stars = light.stars
    assert stars
    roundness = (1 - stars.eccentricity**2) ** 0.5
    used = light.before is None or light.before.enabled
    return used, stars.total**0.5 * roundness / stars.fwhm


def _align(reference: Light, light: Light) -> Fit | str:
    assert reference.stars and light.stars
    if light is reference:
        size = light.stars.width, light.stars.height
        return Fit(identity(*size), 0.0, len(light.stars.places))
    try:
        return align(reference.stars, light.stars)
    except ValueError as err:
        return str(err)


def _aligned(found: Iterable[tuple[Light, Fit | str]]) -> int:
    return sum(not isinstance(fit, str) for _, fit in found)


def _save(lights: list[Light], reference: Light) -> None:
    assert reference.stars
    size = reference.stars.width, reference.stars.height
    frame = next(
        (
            i.before.frame
            for i in lights
            if i.before and i.before.frame and i.before.reference == reference.source
        ),
        None,
    )
    applied = datetime.now(UTC).isoformat(timespec="milliseconds")
    taken: set[str] = set()
    for light in lights:
        measured = Registration(
            stars=light.stars.total if light.stars else None,
            fwhm=light.stars.fwhm if light.stars else None,
            eccentricity=light.stars.eccentricity if light.stars else None,
            enabled=light.before.enabled if light.before else True,
            applied=applied,
            centred=True,
        )
        if light.fit:
            aligned = {
                "reference": reference.source,
                "size": size,
                "transform": light.fit.transform,
                "error": light.fit.error,
                "pairs": light.fit.pairs,
                "frame": frame,
            }
            entry = measured.model_copy(update=aligned)
        else:
            entry = measured.model_copy(update={"problem": light.problem})
        save_registration(light.path, entry, taken)
