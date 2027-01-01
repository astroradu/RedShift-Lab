import numpy as np

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.store import OpenImage
from redshift_lab.jobs import Job
from redshift_lab.registration.align import Stars, align
from redshift_lab.registration.match import nearest_pairs
from redshift_lab.registration.pair import moved
from redshift_lab.registration.stars import stars_of

_ALIGNED = 0.3
_LEAST_PAIRS = 8


def aligned(entries: list[OpenImage], job: Job) -> tuple[list[Pixels], list[Stars | None]]:
    first = entries[0]
    height, width = first.image.shape[1:]
    stars = [_stars_of(e, job) for e in entries]
    target = stars[0]
    out = [first.image.levels[0]]
    for entry, found in zip(entries[1:], stars[1:], strict=True):
        job.check()
        same = entry.image.shape[1:] == first.image.shape[1:]
        if found is None or target is None:
            if not same:
                raise ValueError(f"{entry.name} can't be aligned to {first.name}: too few stars")
            job.log(f"Too few stars to check that {entry.name} is aligned to {first.name}")
            out.append(entry.image.levels[0])
            continue
        mine, theirs = nearest_pairs(target.places, found.places, 8.0)
        off = np.hypot(*(target.places[mine] - found.places[theirs]).T)
        if same and len(mine) >= _LEAST_PAIRS and np.median(off) < _ALIGNED:
            out.append(entry.image.levels[0])
            continue
        try:
            fit = align(target, found)
        except ValueError as err:
            raise ValueError(f"{entry.name} can't be aligned to {first.name}: {err}") from err
        job.log(f"{entry.name} moved onto {first.name}, {fit.error:.2f} px off")
        out.append(np.nan_to_num(moved(entry.image, fit.transform, width, height), copy=False, nan=0.0))
    return out, stars


def _stars_of(entry: OpenImage, job: Job) -> Stars | None:
    job.check()
    job.log(f"Finding the stars of {entry.name}")
    try:
        return stars_of(Raw(entry.image.levels[0], (0.0, 1.0)))
    except ValueError:
        return None
