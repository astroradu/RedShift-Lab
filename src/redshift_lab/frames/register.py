from collections.abc import Sequence
from pathlib import Path

import numpy as np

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
from redshift_lab.integration.calibrate import Failure, reason_of
from redshift_lab.jobs import Job
from redshift_lab.registration.align import align
from redshift_lab.registration.files import Area
from redshift_lab.registration.pair import resample
from redshift_lab.registration.stars import stars_of
from redshift_lab.stacking.combine import grid_of


def register_files(files: Sequence[Path], reference: Path, folder: Path, job: Job) -> Made:
    check_output(folder)
    if reference not in files or len(files) < 2:
        raise ValueError("Needs a reference and at least one other frame")
    targets = targets_of(files, folder, "_reg")
    job.log(f"Aligning to {reference.name}")
    try:
        raw = load(reference)
        stars = stars_of(raw)
        whole = np.stack(list(planes_of(raw)))
    except Exception as err:
        raise ValueError(f"{reference.name}: {reason_of(err)}") from err
    job.log(f"{reference.name}: {stars.total} stars, FWHM {stars.fwhm:.2f} px")
    save(targets[reference], reference, raw, whole, "Reference of the alignment", reference=str(reference))
    del raw, whole
    others = [f for f in files if f != reference]
    job.progress(1 / len(files))
    area = Area(x=0, y=0, width=stars.width, height=stars.height)

    def move(path: Path) -> str | None:
        try:
            raw = load(path)
            fit = align(stars, stars_of(raw))
            grid = grid_of(fit.transform, area)
            out: Pixels = np.empty((count_of(raw), area.height, area.width), np.float32)
            for plane, moved in zip(planes_of(raw), out, strict=True):
                resample(plane, grid, moved)
            save(
                targets[path], path, raw, out, f"Aligned to {reference.name}, {fit.error:.3f} px off",
                reference=str(reference), error=fit.error, pairs=fit.pairs,
            )
        except Exception as err:
            return reason_of(err)
        job.log(f"{path.name}: {fit.error:.3f} px, {fit.pairs} stars")
        return None

    failed = []
    for n, (path, problem) in enumerate(job.each(move, others), 2):
        if problem:
            failed.append(Failure(name=path.name, reason=problem))
            job.log(f"{path.name} failed: {problem}")
        job.progress(n / len(files))
    return Made(saved=len(files) - len(failed), failed=failed, reference=reference.name)
