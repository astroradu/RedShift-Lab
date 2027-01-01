import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unicodedata import normalize

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.readers import BLACK, Header, Raw
from redshift_lab.imaging.redshift import (
    SUFFIX,
    Project,
    read_redshift_header,
    write_redshift,
)
from redshift_lab.imaging.summary import summarise
from redshift_lab.integration.names import read_date
from redshift_lab.integration.plan import Node

_REPLACED = {
    *("IMAGETYP", "FRAME", "FILTER", "EXPTIME", "EXPOSURE", "GAIN"),
    *("SET-TEMP", "CCD-TEMP", "DATE-LOC", "NCOMBINE"),
}


def calibrated_path(folder: Path, source: Path, taken: set[str]) -> Path:
    return free_path(
        folder,
        f"{source.stem}_cal",
        taken,
        lambda m: saved_entry(m, "calibration", "source") == str(source),
    )


def save_master(
    folder: Path,
    node: Node,
    pixels: Pixels,
    taken_at: list[datetime],
    binning: int | None,
    taken: set[str],
) -> Path | None:
    source = Path(node.paths[0])
    if node.master and source.parent.samefile(folder):
        return None
    summary = summarise(source)
    dates, count = sorted(taken_at), node.count
    if node.master:
        frames = summary.sources()
        dates = sorted(d for f in frames if (d := read_date(f))) or dates
        count = len(frames)
    ours = node.master and source.suffix.lower() == SUFFIX
    stem = source.stem if ours else _master_name(node, dates, count, binning)
    path = free_path(folder, stem, taken, lambda m: saved_entry(m, "master", "files") == node.paths)

    high = float(pixels.max()) if node.kind == "flat" else 1.0
    raw = Raw(pixels, (0.0, high), headers=_headers(summary.headers, node, dates, count))
    applied = datetime.now(UTC).isoformat(timespec="milliseconds")
    write_redshift(path, Project(raw, master={"files": node.paths, "applied": applied}))
    return path


def _master_name(node: Node, dates: list[datetime], count: int, binning: int | None) -> str:
    parts = [
        f"master{node.kind.capitalize()}",
        name_part(node.filter) if node.filter else None,
        f"{node.exposure:g}s" if node.exposure is not None else None,
        f"gain{node.gain:g}" if node.gain is not None else None,
        f"{round(node.temperature)}C" if node.temperature is not None else None,
        f"bin{binning}" if binning else None,
        f"{count}frames" if count else None,
        name_days(dates),
    ]
    return "_".join(p for p in parts if p)


def name_part(text: str) -> str:
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]', "-", text)


def name_days(dates: list[datetime]) -> str:
    days = sorted({d.date().isoformat() for d in dates})
    return "_to_".join([days[0], days[-1]] if len(days) > 1 else days)


def _headers(
    source: tuple[Header, ...], node: Node, dates: list[datetime], count: int
) -> tuple[Header, ...]:
    known: list[tuple[str, Any]] = [
        ("IMAGETYP", f"Master {node.kind.capitalize()}"),
        ("FILTER", node.filter),
        ("EXPTIME", node.exposure),
        ("GAIN", node.gain),
        ("SET-TEMP", node.temperature),
        ("DATE-LOC", dates[0].isoformat() if dates else None),
        ("NCOMBINE", count or None),
    ]
    gone = _REPLACED | set(BLACK) if node.kind == "flat" else _REPLACED
    kept = tuple(h for h in source if h[0] not in gone)
    return kept + tuple((name, value, "") for name, value in known if value is not None)


def file_key(path: Path) -> str:
    return normalize("NFC", path.name).casefold()


def free_path(
    folder: Path, stem: str, taken: set[str], ours: Callable[[Path], object], suffix: str = SUFFIX
) -> Path:
    number = 1
    while True:
        path = folder / f"{stem}{'' if number == 1 else f'_{number}'}{suffix}"
        name = file_key(path)
        if name not in taken and (not path.exists() or ours(path)):
            taken.add(name)
            return path
        number += 1


def saved_entry(path: Path, kind: str, key: str) -> object:
    try:
        return (read_redshift_header(path)[0]["metadata"].get(kind) or {}).get(key)
    except Exception:
        return None
