from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from redshift_lab.imaging.redshift import update_metadata
from redshift_lab.integration.detect import Frame


class Place(BaseModel):
    x: float
    y: float
    by: Literal["hand", "found", "path"]
    off: float | None = None


class Sky(BaseModel):
    wcs: dict[str, Any] | None = None
    ra: float | None = None
    dec: float | None = None
    scale: float | None = None
    rotation: float | None = None
    problem: str | None = None


def save_places(places: dict[str, Place | None]) -> None:
    for path, place in places.items():
        update_metadata(Path(path), Path(path), comet=place.model_dump() if place else None)


def middle_of(frame: Frame) -> datetime | None:
    return frame.taken and frame.taken + timedelta(seconds=(frame.exposure or 0) / 2)
