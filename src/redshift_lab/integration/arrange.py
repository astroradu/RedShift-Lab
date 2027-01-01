import re
from collections import Counter
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel

from redshift_lab.imaging.mosaic import Pattern
from redshift_lab.integration.detect import Frame
from redshift_lab.integration.names import Kind

type Problem = Literal["unreadable", "calibrated", "size", "binning", "channels", "pattern", "copy"]
type Note = Literal["name", "file_type", "guessed"]

_MAJORITY_OF = 3
_CATALOGUE = re.compile(r"(?<![a-z0-9])(ngc|ic|m|sh2|b|c|ldn|vdb|abell)[ -]?\d+", re.IGNORECASE)
_SAME_TYPE = {".fit": ".fits", ".fts": ".fits", ".tif": ".tiff", ".jpg": ".jpeg"}


class Placement(BaseModel):
    kind: Kind
    matches_flats: bool = False
    problems: list[Problem]
    notes: list[Note] = []


class Warning(BaseModel):
    type: Literal["no_dark", "no_flat"]
    exposure: float | None = None
    filter: str | None = None


class Arrangement(BaseModel):
    placements: list[Placement]
    warnings: list[Warning]


class _Reference(NamedTuple):
    width: int
    height: int
    channels: int
    binning: int | None
    pattern: Pattern | None


def arrange(frames: list[Frame], copies: Collection[str] = ()) -> Arrangement:
    reference = _reference(frames)
    placements = [Placement(kind=f.kind, problems=_problems(f, reference)) for f in frames]
    for frame, placement in zip(frames, placements, strict=True):
        if frame.path in copies and not placement.problems:
            placement.problems.append("copy")
    used = [(f, p) for f, p in zip(frames, placements, strict=True) if not p.problems]

    lights = _exposures(used, "light")
    flats = _exposures(used, "flat")
    for frame, placement in used:
        if (
            placement.kind == "dark"
            and frame.kind_source != "user"
            and lights
            and _has(flats, frame.exposure)
            and not _has(lights, frame.exposure)
        ):
            placement.kind, placement.matches_flats = "dark_flat", True

    _add_notes(frames, placements)
    used = [(f, p) for f, p in used if f.enabled]
    darks = _exposures(used, "dark")
    lights = _exposures(used, "light")
    warnings = [Warning(type="no_dark", exposure=e) for e in sorted(lights) if not _has(darks, e)]
    missing = _filters(used, "light") - _filters(used, "flat")
    warnings += [Warning(type="no_flat", filter=f) for f in sorted(missing, key=lambda f: f or "")]
    return Arrangement(placements=placements, warnings=warnings)


def _reference(frames: list[Frame]) -> _Reference | None:
    readable = [f for f in frames if not f.error and not f.calibrated]
    group = [f for f in readable if f.kind == "light"] or readable
    if not group:
        return None
    size = Counter((f.width, f.height, f.channels) for f in group).most_common(1)[0][0]
    same = [f for f in group if (f.width, f.height, f.channels) == size]
    binnings = Counter(f.binning for f in same if f.binning)
    pattern = Counter(f.pattern for f in same).most_common(1)[0][0]
    return _Reference(*size, binnings.most_common(1)[0][0] if binnings else None, pattern)


def _problems(frame: Frame, reference: _Reference | None) -> list[Problem]:
    if frame.calibrated:
        return ["calibrated"]
    if frame.error or not reference:
        return ["unreadable"]
    problems: list[Problem] = []
    if (frame.width, frame.height) != (reference.width, reference.height):
        problems.append("size")
    if frame.binning and reference.binning and frame.binning != reference.binning:
        problems.append("binning")
    if frame.channels != reference.channels:
        problems.append("channels")
    named = frame.pattern and reference.pattern
    if frame.pattern != reference.pattern and (named or frame.kind == "light"):
        problems.append("pattern")
    return problems


def _add_notes(frames: list[Frame], placements: list[Placement]) -> None:
    groups: dict[tuple[Kind, bool], list[tuple[Frame, Placement]]] = {}
    for frame, placement in zip(frames, placements, strict=True):
        if not frame.error:
            groups.setdefault((placement.kind, frame.master), []).append((frame, placement))
            if frame.kind_source == "pixels":
                placement.notes.append("guessed")
    checks: list[tuple[Note, Callable[[str], str]]] = [
        ("name", _name_form),
        ("file_type", _file_type),
    ]
    for group in groups.values():
        for note, form_of in checks:
            forms = [form_of(frame.name) for frame, _ in group]
            usual, count = Counter(forms).most_common(1)[0]
            if len(forms) < _MAJORITY_OF or 2 * count <= len(forms):
                continue
            for form, (_, placement) in zip(forms, group, strict=True):
                if form != usual:
                    placement.notes.append(note)


def _name_form(name: str) -> str:
    parts = re.split(r"[_\s]+", _CATALOGUE.sub("object", Path(name).stem))
    form = "".join("w" if any(c.isalpha() for c in part) else "#" for part in parts if part)
    return re.sub(r"(.)\1+", r"\1", form)


def _file_type(name: str) -> str:
    suffix = Path(name).suffix.lower()
    return _SAME_TYPE.get(suffix, suffix)


def _exposures(used: list[tuple[Frame, Placement]], kind: Kind) -> set[float]:
    return {f.exposure for f, p in used if p.kind == kind and f.exposure is not None}


def _filters(used: list[tuple[Frame, Placement]], kind: Kind) -> set[str | None]:
    return {f.filter for f, p in used if p.kind == kind}


def _has(exposures: set[float], exposure: float | None) -> bool:
    return exposure is not None and any(same_exposure(e, exposure) for e in exposures)


def same_exposure(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.01, 0.02 * max(a, b))
