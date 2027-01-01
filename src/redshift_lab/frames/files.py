from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from redshift_lab.combine.line import missing_in
from redshift_lab.imaging.files import check_folder
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.mosaic import (
    COLOUR_CAMERA,
    COLOURS,
    interpolate,
    pattern_of,
)
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.redshift import Project, write_redshift
from redshift_lab.imaging.store import read_file
from redshift_lab.integration.calibrate import (
    Failure,
    read_project,
    reason_of,
)
from redshift_lab.integration.defects import is_mosaic, spacing
from redshift_lab.integration.masters import to_range
from redshift_lab.integration.output import file_key, free_path, saved_entry
from redshift_lab.registration.files import END

_PATTERN = ("BAYERPAT", "XBAYROFF", "YBAYROFF")


class Made(BaseModel):
    saved: int
    failed: list[Failure]
    reference: str


def check_output(folder: Path) -> None:
    try:
        check_folder(folder)
    except OSError as err:
        raise ValueError(f"Files can't be saved in the output folder: {reason_of(err)}") from err


def load(path: Path) -> Raw:
    project = read_project(path)
    if not project.instructions:
        return project.raw._replace(planes=to_range(project.raw), limits=(0.0, 1.0))
    _, image = read_file(path)
    raw = project.raw._replace(planes=image.levels[0], limits=(0.0, 1.0), may_be_linear=image.linear)
    return _in_colour(raw) if pattern_of(project.raw) else raw


def _in_colour(raw: Raw) -> Raw:
    kept = tuple(h for h in raw.headers if h[0] not in _PATTERN)
    return raw._replace(headers=(*kept, COLOUR_CAMERA))


def planes_of(raw: Raw) -> Iterator[Pixels]:
    pattern = pattern_of(raw)
    if pattern:
        for colour in range(COLOURS):
            yield interpolate(raw.planes[0], pattern, colour)
        return
    if spacing(raw) == 2 or is_mosaic(raw.planes):
        raise ValueError("The file doesn't say which colours its pixels have")
    missing = missing_in(list(raw.planes))
    for plane in raw.planes:
        yield plane if missing is None else np.where(missing, np.float32(np.nan), plane)


def count_of(raw: Raw) -> int:
    return COLOURS if pattern_of(raw) else len(raw.planes)


def targets_of(files: Sequence[Path], folder: Path, end: str) -> dict[Path, Path]:
    taken = {file_key(p) for p in files if p.parent.resolve() == folder.resolve()}

    def target(source: Path) -> Path:
        stem = END.sub("", source.stem) + end
        return free_path(
            folder, stem, taken, lambda m: saved_entry(m, "registration", "source") == str(source)
        )

    return {source: target(source) for source in files}


def save(target: Path, source: Path, raw: Raw, pixels: Pixels, history: str, **entry: Any) -> None:
    np.nan_to_num(pixels, copy=False, nan=0.0)
    if pattern_of(raw):
        raw = _in_colour(raw)
    headers = (*raw.headers, ("HISTORY", history, ""))
    applied = datetime.now(UTC).isoformat(timespec="milliseconds")
    about = {"source": str(source), **entry, "applied": applied}
    made = raw._replace(planes=pixels, limits=(0.0, 1.0), headers=headers)
    write_redshift(target, Project(made, registration=about))
