from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from redshift_lab.correction.files import corrections_of, usable
from redshift_lab.correction.run import correct
from redshift_lab.frames.files import (
    Made,
    check_output,
    count_of,
    load,
    planes_of,
    save,
    targets_of,
)
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.mosaic import COLOURS
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.redshift import Project, write_redshift
from redshift_lab.integration.calibrate import Failure, reason_of
from redshift_lab.integration.output import free_path
from redshift_lab.integration.results import CalibratedLight, calibrated_in
from redshift_lab.jobs import Job
from redshift_lab.registration.align import align
from redshift_lab.registration.common import backwards
from redshift_lab.registration.files import Area
from redshift_lab.registration.quality import measure_lights
from redshift_lab.registration.register import Light, register_lights
from redshift_lab.registration.transform import Points
from redshift_lab.stacking import kernels
from redshift_lab.stacking.combine import STEP, corners_of, grid_of


def normalize_files(files: Sequence[Path], folder: Path, job: Job) -> Made:
    check_output(folder)
    if len(files) < 2:
        raise ValueError("Needs at least 2 frames")
    targets = targets_of(files, folder, "_norm")
    problems: dict[str, str] = {}
    with TemporaryDirectory(prefix=".normalize-", dir=folder) as copies:
        work = Path(copies)
        job.part(0, 0.15)
        _copy(files, work, problems, job)
        lights = [Light(i) for i in calibrated_in(work)]
        with job.within(0.15, 0.4):
            register_lights(lights, job)
        problems |= {i.source: i.problem for i in lights if i.problem}
        with job.within(0.4, 0.55):
            measure_lights(work, job)
        with job.within(0.55, 0.75):
            results = correct(work, False, True, {}, job)
        entries = calibrated_in(work)
        used = [i for i in entries if usable(i)]
        for entry in entries:
            if entry not in used and entry.source and entry.source not in problems:
                quality = entry.quality
                problems[entry.source] = (quality and quality.problem) or "It couldn't be measured"
        best = results[0].reference if results else None
        if not best:
            raise ValueError("Fewer than 2 of the frames can be compared")
        job.log(f"The best frame is {Path(best).name}")
        job.part(0.75, 1)
        _apply(used, lights, best, targets, problems, job)
    job.progress(1)
    failed = [Failure(name=Path(s).name, reason=problems[s]) for s in map(str, files) if s in problems]
    for failure in failed:
        job.log(f"{failure.name} failed: {failure.reason}")
    return Made(saved=len(files) - len(failed), failed=failed, reference=Path(best).name)


def _copy(files: Sequence[Path], work: Path, problems: dict[str, str], job: Job) -> None:
    taken: set[str] = set()
    names = {path: free_path(work, f"{path.stem}_cal", taken, lambda _: False) for path in files}

    def copy(path: Path) -> str | None:
        try:
            raw = load(path)
            if len(raw.planes) > 1:
                return "It's a colour image already. This needs raw frames, from before their alignment."
            write_redshift(names[path], Project(raw, calibration={"source": str(path), "filter": None}))
        except Exception as err:
            return reason_of(err)
        return None

    for n, (path, problem) in enumerate(job.each(copy, files), 1):
        if problem:
            problems[str(path)] = problem
        job.progress(n / len(files))
    if len(files) - len(problems) < 2:
        source, reason = next(iter(problems.items()))
        raise ValueError(f"Fewer than 2 of the frames can be used. {Path(source).name}: {reason}")


def _apply(
    used: list[CalibratedLight], lights: list[Light], reference: str, targets: dict[Path, Path],
    problems: dict[str, str], job: Job,
) -> None:
    stars = {i.source: i.stars for i in lights}
    best = next(i for i in used if i.source == reference)
    base = stars[reference]
    registration = best.registration
    assert base and registration and registration.transform and registration.size
    colours: Sequence[int | None] = range(COLOURS) if best.frame.pattern else (None,)
    corrections = [corrections_of(used, c) for c in colours]
    area = Area(x=0, y=0, width=base.width, height=base.height)
    corners = corners_of(area)
    back = backwards(registration.transform, *registration.size)
    there = back(corners.reshape(-1, 2)).reshape(corners.shape)
    name = Path(reference).name

    def one(entry: CalibratedLight) -> str | None:
        assert entry.source
        source = Path(entry.source)
        try:
            raw = load(Path(entry.frame.path))
            if entry is best:
                whole = np.stack(list(planes_of(raw)))
                save(targets[source], source, raw, whole, "Reference of the normalization", reference=reference)
                return None
            own = stars[entry.source]
            assert own
            fit = align(base, own)
            grid = grid_of(fit.transform, area)
            out: Pixels = np.empty((count_of(raw), area.height, area.width), np.float32)
            for n, (plane, moved) in enumerate(zip(planes_of(raw), out, strict=True)):
                applied = corrections[n][used.index(entry)]
                assert applied and applied.base and entry.quality and best.quality
                signal = entry.quality.of(colours[n]).signal
                wanted = best.quality.of(colours[n]).signal
                assert signal and wanted
                _match(plane, moved, grid, np.stack(applied.at(grid, there), axis=-1), signal, wanted, applied.base.level)
            save(
                targets[source], source, raw, out, f"Aligned and normalized to {name}, {fit.error:.3f} px off",
                reference=reference, error=fit.error, pairs=fit.pairs,
            )
        except Exception as err:
            return reason_of(err)
        return None

    for n, (entry, problem) in enumerate(job.each(one, used), 1):
        assert entry.source
        if problem:
            problems[entry.source] = problem
        else:
            job.log(f"Saved {targets[Path(entry.source)].name}")
        job.progress(n / len(used))


def _match(
    plane: Pixels, out: Pixels, grid: Points, correction: Points, signal: float,
    wanted: float, level: float,
) -> None:
    def work(y0: int, y1: int) -> None:
        part = out[y0:y1]
        factor, share = np.empty_like(part), np.empty_like(part)
        kernels.resample(plane, grid, STEP, y0, 1, np.inf, part, factor, 0, y1 - y0)
        part /= np.float32(signal)
        kernels.correct(part, factor, share, correction, STEP, y0, 1, 0, y1 - y0)
        part += np.float32(level)
        part *= np.float32(wanted)

    for_rows(len(out), work)
