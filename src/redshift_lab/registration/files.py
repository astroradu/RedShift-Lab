import re
from pathlib import Path

from pydantic import BaseModel, Field

from redshift_lab.imaging.redshift import (
    SUFFIX,
    read_redshift_header,
    update_metadata,
)
from redshift_lab.integration.output import free_path, saved_entry
from redshift_lab.registration.transform import Transform

END = re.compile(r"_(cal|reg|norm)(_\d+)?$")

type Sources = set[str] | None


class Area(BaseModel):
    x: int
    y: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class Registration(BaseModel):
    problem: str | None = None
    reference: str | None = None
    size: tuple[int, int] | None = None
    transform: Transform | None = None
    error: float | None = None
    pairs: int | None = None
    stars: int | None = None
    fwhm: float | None = None
    eccentricity: float | None = None
    enabled: bool = True
    frame: Area | None = None
    applied: str | None = None
    centred: bool = False

    def fits(self, pattern: str | None) -> bool:
        return self.centred or not pattern


class Quality(BaseModel):
    area: Area
    problem: str | None = None
    stars: int | None = None
    fwhm: float | None = None
    eccentricity: float | None = None
    noise: float | None = None
    signal: float | None = None
    colours: list["Quality"] | None = None

    def of(self, colour: int | None) -> "Quality":
        return self.colours[colour] if self.colours and colour is not None else self


def save_registration(path: Path, registration: Registration, taken: set[str]) -> Path:
    end = "_cal" if registration.transform is None else "_reg"
    stem = END.sub("", path.stem) + end
    target = free_path(path.parent, stem, taken, lambda p: p == path)
    update_metadata(path, path, registration=registration.model_dump(), quality=None, correction=None)
    if target != path:
        path.rename(target)
    return target


def set_used(folder: Path, used: set[str], sources: Sources = None) -> None:
    for path in registered_in(folder, sources):
        if (str(path) in used) != saved_entry(path, "registration", "enabled"):
            _change(path, enabled=str(path) in used)


def set_frame(folder: Path, frame: Area | None, sources: Sources = None) -> None:
    for path in registered_in(folder, sources):
        _change(path, frame=frame.model_dump() if frame else None)


def registered_in(folder: Path, sources: Sources = None) -> list[Path]:
    return [
        path
        for path in sorted(folder.glob(f"*{SUFFIX}"))
        if not path.name.startswith(".")
        and saved_entry(path, "registration", "transform")
        and (sources is None or saved_entry(path, "calibration", "source") in sources)
    ]


def _change(path: Path, **values: object) -> None:
    entry = read_redshift_header(path)[0]["metadata"].get("registration")
    if not entry or not entry.get("transform"):
        raise ValueError("This light isn't registered")
    update_metadata(path, path, registration={**entry, **values})
