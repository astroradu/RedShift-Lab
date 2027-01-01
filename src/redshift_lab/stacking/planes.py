import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from redshift_lab.core.memory import installed
from redshift_lab.imaging.files import check_folder
from redshift_lab.imaging.image import Pixels
from redshift_lab.integration.results import CalibratedLight
from redshift_lab.jobs import Job
from redshift_lab.stacking.light import open_corrected

_SHARE = 0.25
FILLING = 0.15


@contextmanager
def room_for(lights: list[CalibratedLight], folder: Path) -> Iterator[list[Pixels]]:
    shapes = [(i.frame.height, i.frame.width) for i in lights]
    ends = np.cumsum([0, *(height * width for height, width in shapes)])[1:]
    needed, free = 4 * int(ends[-1]) if lights else 0, shutil.disk_usage(folder).free
    if needed <= _SHARE * installed():
        yield [np.empty(shape, np.float32) for shape in shapes]
        return
    if free < needed:
        sizes = f"{needed / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free"
        raise ValueError(f"Not enough space in the working folder: {sizes}")
    check_folder(folder)
    with TemporaryFile(dir=folder) as f:
        whole = np.memmap(f, np.float32, "w+", shape=(int(ends[-1]),))
        yield [
            whole[end - height * width : end].reshape(height, width)
            for end, (height, width) in zip(ends.tolist(), shapes, strict=True)
        ]


@contextmanager
def planes_of(
    lights: list[CalibratedLight], colour: int, folder: Path, job: Job
) -> Iterator[list[Pixels]]:
    with room_for(lights, folder) as planes:
        def fill(i: int) -> None:
            try:
                planes[i][:] = open_corrected(lights[i], colour == 0, colour=colour)
            except (OSError, ValueError) as err:
                raise ValueError(f"{lights[i].frame.name}: {err}") from err

        job.part(0, FILLING)
        with job.timed("read"):
            for i, _ in job.each(fill, range(len(lights))):
                job.progress((i + 1) / len(lights))
        yield planes
