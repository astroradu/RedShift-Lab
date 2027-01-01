from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from redshift_lab.imaging.mosaic import Pattern, pattern_in
from redshift_lab.imaging.readers import read_image
from redshift_lab.imaging.redshift import SUFFIX, read_redshift
from redshift_lab.imaging.summary import Summary, summarise
from redshift_lab.integration.masters import black_level
from redshift_lab.integration.names import (
    Facts,
    Kind,
    filter_name,
    read_date,
    read_folder,
    read_kind,
    read_name,
)
from redshift_lab.integration.pixels import guess_kind

type Source = Literal["user", "header", "name", "folder", "pixels", "none"]

_LONGEST_BIAS = 1.0
_FOLDERS = 3


class Frame(BaseModel):
    path: str
    name: str
    kind: Kind = "unknown"
    kind_source: Source = "none"
    master: bool = False
    filter: str | None = None
    filter_source: Source = "none"
    exposure: float | None = None
    temperature: float | None = None
    gain: float | None = None
    binning: int | None = None
    taken: datetime | None = None
    width: int = 0
    height: int = 0
    channels: int = 0
    pattern: Pattern | None = None
    black: bool = False
    file_size: int = 0
    error: str | None = None
    enabled: bool = True
    calibrated: bool = False


def detect(path: Path) -> Frame:
    frame = Frame(path=str(path), name=path.name)
    try:
        return _detect(path, frame)
    except Exception as err:
        reason = err.strerror if isinstance(err, OSError) else None
        frame.error = reason or str(err) or type(err).__name__
        return frame


def _detect(path: Path, frame: Frame) -> Frame:
    if path.is_dir():
        raise ValueError("The app isn't allowed to read this folder")
    summary = summarise(path)
    header, name = _read_headers(summary), read_name(path.stem)
    sources: list[tuple[Source, Facts]] = [("header", header), ("name", name)]
    sources += [("folder", read_folder(folder)) for folder in _folders(path)]
    exposure = _first(header.exposure, name.exposure)
    kind_source, kind = next(
        ((s, f.kind) for s, f in sources if f.kind and _possible(s, f.kind, exposure)),
        ("none", None),
    )
    filter_source, filter_ = next(((s, f.filter) for s, f in sources if f.filter), ("none", None))
    if kind is None and summary.calibrated:
        kind_source, kind = "header", "light"
    if kind is None:
        raw = read_redshift(path).raw if path.suffix.lower() == SUFFIX else read_image(path)
        kind_source, kind = "pixels", guess_kind(raw)

    temperature, gain = header.temperature, header.gain
    master = header.master or name.master
    if master:
        frames = [read_name(source) for source in summary.sources()]
        temperature = _most_common([f.temperature for f in frames], temperature)
        gain = _most_common([f.gain for f in frames], gain)

    return frame.model_copy(
        update={
            "kind": kind,
            "kind_source": kind_source,
            "master": master,
            "filter": filter_,
            "filter_source": filter_source,
            "exposure": exposure,
            "temperature": _first(temperature, name.temperature),
            "gain": _first(gain, name.gain),
            "binning": _first(header.binning, name.binning),
            "taken": _taken(path, summary, master),
            "width": summary.width,
            "height": summary.height,
            "channels": summary.channels,
            "pattern": pattern_in(summary.headers, summary.height) if summary.channels == 1 else None,
            "black": black_level(summary.headers) is not None,
            "file_size": path.stat().st_size,
            "calibrated": summary.calibrated,
        }
    )


def _possible(source: Source, kind: Kind, exposure: float | None) -> bool:
    return source == "header" or kind != "bias" or exposure is None or exposure < _LONGEST_BIAS


def _read_headers(summary: Summary) -> Facts:
    values = {name: value for name, value, _ in summary.headers}

    def text(*names: str) -> str:
        found = (str(values[n]) for n in names if values.get(n) is not None)
        return next((v for v in found if v.strip()), "")

    def number(*names: str) -> float | None:
        for n in names:
            try:
                return float(text(n))
            except ValueError:
                pass
        return None

    kind, master = read_kind(text("IMAGETYP", "FRAME"))
    binning = text("XBINNING", "BINNING").strip()[:1]
    return Facts(
        kind,
        master,
        filter_name(text("FILTER")),
        number("EXPTIME", "EXPOSURE"),
        number("SET-TEMP", "CCD-TEMP"),
        number("GAIN"),
        int(binning) if binning.isdecimal() and binning != "0" else None,
    )


def _taken(path: Path, summary: Summary, master: bool) -> datetime | None:
    values = {name: value for name, value, _ in summary.headers}
    if local := _parse_date(values.get("DATE-LOC")):
        return local.replace(tzinfo=None)
    if master and (dates := [d for s in summary.sources() if (d := read_date(s))]):
        return min(dates)
    if named := read_date(path.stem):
        return named
    taken = _parse_date(values.get("DATE-OBS"))
    if taken is None or ":" not in str(values["DATE-OBS"]):
        return taken
    utc = taken.astimezone(UTC) if taken.tzinfo else taken.replace(tzinfo=UTC)
    try:
        offset = timedelta(hours=float(str(values.get("SITELONG"))) / 15)
        return (utc + offset).replace(tzinfo=None)
    except (ValueError, OverflowError):
        return utc.astimezone().replace(tzinfo=None)


def _parse_date(value: object) -> datetime | None:
    text = str(value).strip(" '")
    if ":" not in text:
        return read_date(text)
    try:
        found = datetime.fromisoformat(text)
    except ValueError:
        return None
    return found if 1900 < found.year < 2100 else None


def _folders(path: Path) -> list[str]:
    home = Path.home()
    names = []
    for folder in list(path.parents)[:_FOLDERS]:
        if folder == home or folder in home.parents:
            break
        names.append(folder.name)
    return names


def _most_common(values: list[float | None], otherwise: float | None) -> float | None:
    known = Counter(v for v in values if v is not None)
    return known.most_common(1)[0][0] if known else otherwise


def _first[T](*values: T | None) -> T | None:
    return next((v for v in values if v is not None), None)
