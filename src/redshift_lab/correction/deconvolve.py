import hashlib
from contextlib import suppress
from pathlib import Path

import numpy as np

from redshift_lab.correction.files import COPIES, Deconvolved
from redshift_lab.denoise import run as denoise
from redshift_lab.denoise.settings import VERSION as DENOISE_VERSION
from redshift_lab.denoise.settings import Denoise
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.mosaic import COLOUR_CAMERA, COLOURS
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.redshift import (
    SUFFIX,
    Project,
    read_redshift_header,
    update_metadata,
    write_redshift,
)
from redshift_lab.integration.results import CalibratedLight
from redshift_lab.jobs import Job
from redshift_lab.measure.scan import scan
from redshift_lab.registration.pair import Named
from redshift_lab.sharpen import motion
from redshift_lab.sharpen.settings import MOTION_VERSION, Deconvolve
from redshift_lab.stacking.light import open_light

SHARE = 0.1
_MOTION = Deconvolve(mode="motion", nebula=0, stars=0, caution=0.4)
_AMOUNT = 0.2
_CLIPPED = 0.85
_ROOM = 4096


def worst(used: list[CalibratedLight]) -> list[CalibratedLight]:
    count = max(1, int(SHARE * len(used) + 0.5))
    return sorted(used, key=_length, reverse=True)[:count]


def _length(light: CalibratedLight) -> float:
    quality = light.quality
    if not quality or not quality.fwhm:
        return 0.0
    return float(quality.fwhm / (1 - min(quality.eccentricity or 0, 0.999) ** 2) ** 0.25)


def known(light: CalibratedLight, reference: CalibratedLight | None) -> Deconvolved | None:
    try:
        return Deconvolved.model_validate(
            read_redshift_header(_path_of(light, reference))[0]["metadata"]["deconvolved"]
        )
    except (OSError, ValueError, KeyError):
        return None


def make(light: CalibratedLight, reference: CalibratedLight | None, job: Job, gpu: bool) -> Deconvolved:
    colours = range(COLOURS) if light.frame.pattern else (None,)
    pixels = _planes(light, check=True)
    image = _image(pixels)
    good = Named(reference.frame.name, _image(_planes(reference))) if reference else None
    gone = np.zeros_like(pixels)
    with job.within(0, 0.25):
        trail = _trail(image, good, light, job)
        if trail:
            measured, good = trail
            gone += motion.removed(image, measured, good, _MOTION, job)
    job.check()
    with job.within(0.25, 0.95):
        still = image.with_pixels(image.levels[0] - gone) if trail else image
        settings = Denoise(amount=_AMOUNT, detail=0, protect_stars=True, gpu=gpu)
        with job.within(0, 0.05):
            noise = denoise.measure(still, job)
        with job.within(0.05, 1):
            gone += np.float32(_AMOUNT) * denoise.removed(still, noise, settings, job)
    gone[pixels >= _CLIPPED] = 0
    after: Pixels = pixels - gone
    job.part(0.95, 1)
    before, now = scan(image, Job()), scan(_image(after), Job())
    course = trail[0].course if trail else None
    path = _path_of(light, reference)
    assert light.quality and light.quality.fwhm and light.registration
    sharper = now.fwhm / before.fwhm if trail and now.fwhm and before.fwhm else 1.0
    entry = Deconvolved(
        file=path.name,
        source=light.source or light.frame.path,
        registered=light.registration.applied,
        trail=course.length if course else None,
        fwhm=light.quality.fwhm * sharper,
        eccentricity=now.eccentricity,
        sharper=sharper,
    )
    job.check()
    path.parent.mkdir(exist_ok=True)
    raw = Raw(after, (0.0, 1.0), headers=(COLOUR_CAMERA,) if len(colours) > 1 else ())
    write_redshift(path, Project(raw), room=_ROOM)
    update_metadata(path, path, deconvolved=entry.model_dump())
    job.progress(1)
    job.log(
        f"FWHM {light.quality.fwhm:.2f} → {entry.fwhm:.2f} px"
        if trail
        else "Its stars are wide but not trailed, so only its noise was reduced"
    )
    return entry


def _trail(
    image: Image, good: Named | None, light: CalibratedLight, job: Job
) -> tuple[motion.Measured, Named | None] | None:
    assert light.quality and light.quality.fwhm
    measured = motion.Measured(image, job)
    for reference in dict.fromkeys((good, None)):
        try:
            with job.within(0, 0.4):
                found = measured.trailed(image, reference, job)
        except ValueError as err:
            job.log(str(err))
            continue
        narrower = np.mean([c.trail.goal.width for c in found]) < light.quality.fwhm
        return (measured, reference) if narrower else None
    return None


def tidy(folder: Path, lights: list[CalibratedLight]) -> None:
    now = {(i.source or i.frame.path, i.registration.applied) for i in lights if i.registration}
    for path in copies_in(folder):
        with suppress(OSError, ValueError, KeyError):
            entry = Deconvolved.model_validate(read_redshift_header(path)[0]["metadata"]["deconvolved"])
            if (entry.source, entry.registered) not in now:
                path.unlink()
    with suppress(OSError):
        (folder / COPIES).rmdir()


def copies_in(folder: Path) -> list[Path]:
    return sorted((folder / COPIES).glob(f"*{SUFFIX}"))


def _path_of(light: CalibratedLight, reference: CalibratedLight | None) -> Path:
    parts = [MOTION_VERSION, DENOISE_VERSION, str(_AMOUNT)]
    for one in (light, reference):
        if one and one.registration:
            parts += [one.source or one.frame.path, str(one.registration.applied)]
    path = Path(light.frame.path)
    key = hashlib.sha256("\n".join(parts).encode()).hexdigest()[:10]
    return path.parent / COPIES / f"{path.stem}_{key}{SUFFIX}"


def _planes(light: CalibratedLight, check: bool = False) -> Pixels:
    path = Path(light.frame.path)
    if not light.frame.pattern:
        return np.array(open_light(path, check, colours=False)[None])
    return np.stack([open_light(path, check and c == 0, colour=c) for c in range(COLOURS)])


def _image(pixels: Pixels) -> Image:
    return Image(Raw(pixels, (0.0, 1.0)))
