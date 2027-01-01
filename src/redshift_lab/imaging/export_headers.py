import math
import re
import warnings
from typing import Any

import numpy as np
import structlog

from redshift_lab.imaging.geometry import MOVES, matrix_of, move_solution
from redshift_lab.imaging.mosaic import COLOUR_CAMERA, shifted
from redshift_lab.imaging.readers import Header
from redshift_lab.imaging.redshift import Project

log = structlog.get_logger(__name__)

STORAGE = re.compile(
    r"SIMPLE|XTENSION|BITPIX|NAXIS\d*|EXTEND|PCOUNT|GCOUNT|GROUPS|BSCALE|BZERO|BLANK"
    r"|DATAMIN|DATAMAX|CHECKSUM|DATASUM|END|ROWORDER"
)
_COORDINATES = re.compile(
    r"WCSAXES[A-Z]?|(CTYPE|CRPIX|CRVAL|CUNIT|CDELT|CROTA)\d[A-Z]?|(CD|PC|PV|PS)\d_\d+[A-Z]?"
    r"|(A|B|AP|BP)_(ORDER|DMAX|\d_\d)|LONPOLE[A-Z]?|LATPOLE[A-Z]?|RADESYS[A-Z]?|RADECSYS"
)
_REFERENCE = re.compile(r"CRPIX([12])[A-Z]?")
_ALTERNATE = re.compile(r".*(\d|AXES|SYS|POLE)[A-Z]")
_DISTORTION = re.compile(r"(A|B|AP|BP)_\d_(\d)")
_PIXEL_SIZES = ("XPIXSZ", "YPIXSZ")
COMMENTARY = ("COMMENT", "HISTORY", "")


def export_headers(project: Project, corner: tuple[int, int]) -> tuple[Header, ...]:
    source = project.raw.headers
    aligned = any(step["type"] == "register" for step in project.instructions)
    coloured = any(step["type"] != "crop" for step in project.instructions)
    moved = any(step["type"] in MOVES for step in project.instructions)
    drop = project.solution is not None or aligned or moved
    zoom = dict(zip(_PIXEL_SIZES, _zoom(project), strict=True))
    if any(n == "ROWORDER" and str(v).strip().upper() == "BOTTOM-UP" for n, v, _ in source):
        source = _flipped(source, project.raw.planes.shape[1])
    own = _source_coordinates(source) if moved and not aligned else None
    out: list[Header] = []
    for name, value, comment in source:
        if STORAGE.fullmatch(name) or (drop and _COORDINATES.fullmatch(name)):
            continue
        reference = _REFERENCE.fullmatch(name)
        if reference and isinstance(value, int | float):
            value -= corner[int(reference[1]) - 1]
        elif name in zoom and zoom[name] != 1 and isinstance(value, int | float):
            value /= zoom[name]
        elif name == "BAYERPAT":
            if coloured:
                out.append(COLOUR_CAMERA)
                continue
            value = _shifted_pattern(value, corner)
        out.append((name, value, comment))
    out.append(("ROWORDER", "TOP-DOWN", "Order of the rows"))
    if project.solution is not None:
        out += _coordinates(project.solution["wcs"], corner)
    elif own:
        out += _coordinates(_moved(own, project), (0, 0))
    return tuple(out)


def _zoom(project: Project) -> tuple[float, float]:
    _, height, width = project.raw.planes.shape
    x, y = 1.0, 1.0
    for step in project.instructions:
        if step["type"] in MOVES:
            a, b, c, d = matrix_of(step, (width, height))
            x, y = abs(a) * x + abs(b) * y, abs(c) * x + abs(d) * y
        width, height = step["width"], step["height"]
    return x, y


def _source_coordinates(source: tuple[Header, ...]) -> dict[str, Any] | None:
    from astropy.wcs import WCS, FITSFixedWarning

    header = to_fits(tuple(h for h in source if _COORDINATES.fullmatch(h[0])))
    kinds = str(header.get("CTYPE1", "")), str(header.get("CTYPE2", ""))
    if kinds not in (("RA---TAN", "DEC--TAN"), ("RA---TAN-SIP", "DEC--TAN-SIP")):
        return None
    if header.get("LONPOLE", 180) != 180 or any(name.startswith("PV") for name in header):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(header)
        matrix = wcs.pixel_scale_matrix
    except Exception:
        log.warning("export.coordinates_left_out")
        return None

    def terms(values: Any) -> list[tuple[int, int, float]]:
        found = np.argwhere(values) if values is not None else ()
        return [(int(i), int(j), float(values[i, j])) for i, j in found]

    x, y = (float(v) for v in wcs.wcs.crpix)
    return {
        "reference": (x - 0.5, y - 0.5),
        "sky": tuple(float(v) for v in wcs.wcs.crval),
        "matrix": tuple(float(v) for v in matrix.ravel()),
        "a": terms(wcs.sip and wcs.sip.a),
        "b": terms(wcs.sip and wcs.sip.b),
    }


def _moved(wcs: dict[str, Any], project: Project) -> dict[str, Any]:
    _, height, width = project.raw.planes.shape
    for step in project.instructions:
        if step["type"] == "crop":
            x, y = wcs["reference"]
            wcs = {**wcs, "reference": (x - step["x"], y - step["y"])}
        elif step["type"] in MOVES:
            solution = {"wcs": wcs, "stars": [], "objects": []}
            wcs = move_solution(solution, matrix_of(step, (width, height)), (width, height))["wcs"]
        width, height = step["width"], step["height"]
    return wcs


def _flipped(source: tuple[Header, ...], height: int) -> tuple[Header, ...]:
    names = {name for name, _, _ in source}
    rows = next((key for key in ("CD2_2", "PC2_2", "CDELT2") if key in names), None)
    turned = {"CD2_2": ("CD1_2", "CD2_2"), "PC2_2": ("PC1_2", "PC2_2"), "CDELT2": ("CDELT2",)}
    if rows == "CDELT2" and names & {"CD1_2", "CD2_1", "PC1_2", "PC2_1"}:
        rows = None
    out: list[Header] = []
    for name, value, comment in source:
        if _COORDINATES.fullmatch(name) and (rows is None or _ALTERNATE.fullmatch(name)):
            continue
        if isinstance(value, int | float):
            term = _DISTORTION.fullmatch(name)
            if name == "CRPIX2":
                value = height + 1 - value
            elif term:
                value *= (-1) ** (int(term[2]) + (term[1] in ("B", "BP")))
            elif rows and name in turned[rows]:
                value = -value
        elif name == "BAYERPAT":
            value = _shifted_pattern(value, (0, height - 1))
        out.append((name, value, comment))
    return tuple(out)


def _shifted_pattern(value: Any, corner: tuple[int, int]) -> Any:
    if not isinstance(value, str) or len(value.strip()) != 4:
        return value
    return shifted(value.strip(), *corner)


def _coordinates(wcs: dict[str, Any], corner: tuple[int, int]) -> list[Header]:
    sip = "-SIP" if wcs["a"] or wcs["b"] else ""
    out: list[Header] = [
        ("WCSAXES", 2, ""),
        ("CTYPE1", f"RA---TAN{sip}", ""),
        ("CTYPE2", f"DEC--TAN{sip}", ""),
        ("CUNIT1", "deg", ""),
        ("CUNIT2", "deg", ""),
        ("RADESYS", "ICRS", ""),
    ]
    for axis in (0, 1):
        out.append((f"CRPIX{axis + 1}", wcs["reference"][axis] - corner[axis] + 0.5, ""))
        out.append((f"CRVAL{axis + 1}", wcs["sky"][axis], ""))
    names = ("CD1_1", "CD1_2", "CD2_1", "CD2_2")
    out += [(name, value, "") for name, value in zip(names, wcs["matrix"], strict=True)]
    if sip:
        for name, terms in (("A", wcs["a"]), ("B", wcs["b"])):
            out.append((f"{name}_ORDER", max([2, *(i + j for i, j, _ in terms)]), ""))
            out += [(f"{name}_{i}_{j}", value, "") for i, j, value in terms]
    return out


def to_fits(headers: tuple[Header, ...]) -> Any:
    from astropy.io.fits import Card
    from astropy.io.fits import Header as FitsHeader

    out = FitsHeader()
    for name, value, comment in headers:
        try:
            if name in COMMENTARY:
                text = _ascii(str(value or comment))
                add = {"COMMENT": out.add_comment, "HISTORY": out.add_history, "": out.add_blank}
                add[name](text)
                continue
            if isinstance(value, str):
                value = _ascii(value)
            elif isinstance(value, float) and not math.isfinite(value):
                value = str(value)
            keyword = name if re.fullmatch(r"[A-Z0-9_-]{1,8}", name) else f"HIERARCH {_ascii(name)}"
            comment = _ascii(comment)
            room = 80 - len(str(Card(keyword, value)).rstrip()) - 3
            if len(str(Card(keyword, value))) == 80:
                comment = comment[: max(room, 0)]
            card = Card(keyword, value, comment)
            str(card)
            out.append(card, end=True)
        except ValueError:
            log.warning("export.header_left_out", keyword=name)
    return out


def _ascii(text: str) -> str:
    text = text.encode("ascii", "replace").decode()
    return re.sub(r"[^ -~]+", " ", text)
