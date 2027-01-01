from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from redshift_lab.comet.files import Place, Sky
from redshift_lab.correction.files import COPIES, Correction
from redshift_lab.imaging.redshift import SUFFIX, read_redshift_header
from redshift_lab.integration.detect import Frame, detect
from redshift_lab.registration.files import Quality, Registration, Sources


class CalibratedLight(BaseModel):
    frame: Frame
    source: str | None = None
    source_exists: bool = False
    dark: list[str] | None = None
    bias: list[str] | None = None
    flat: list[str] | None = None
    hot: int | None = None
    cold: int | None = None
    registration: Registration | None = None
    quality: Quality | None = None
    correction: Correction | None = None
    comet: Place | None = None
    sky: Sky | None = None


type Map = Callable[[Callable[[Path], CalibratedLight | None], Iterable[Path]], Any]


def calibrated_in(folder: Path, map_: Map = map, sources: Sources = None) -> list[CalibratedLight]:
    paths = sorted(
        p
        for p in folder.iterdir()
        if p.suffix.lower() == SUFFIX and not p.name.startswith(".") and p.is_file()
    )
    found = [light for light in map_(_read, paths) if light]
    return [i for i in found if sources is None or i.source is None or i.source in sources]


def _read(path: Path) -> CalibratedLight | None:
    try:
        metadata = read_redshift_header(path)[0]["metadata"]
        entry = metadata.get("calibration")
    except Exception:
        return CalibratedLight(frame=detect(path))
    if entry is None:
        return None
    frame = detect(path)
    frame.filter = entry.get("filter", frame.filter)
    source = entry["source"]
    correction = metadata.get("correction")
    if correction and (copy := correction.get("deconvolved")) and not (path.parent / COPIES / copy["file"]).is_file():
        correction = None
    return CalibratedLight(
        frame=frame,
        source=source,
        source_exists=Path(source).is_file(),
        registration=metadata.get("registration"),
        quality=metadata.get("quality"),
        correction=correction,
        comet=metadata.get("comet"),
        sky=metadata.get("sky"),
        **{key: entry.get(key) for key in ("dark", "bias", "flat", "hot", "cold")},
    )
