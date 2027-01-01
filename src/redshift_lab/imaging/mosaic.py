from typing import Any, Literal, cast, get_args

import numpy as np

from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.readers import Header, Raw

type Pattern = Literal["RGGB", "BGGR", "GRBG", "GBRG"]

COLOURS = 3
COLOUR_CAMERA: Header = ("COLORSRC", "OSC", "Colour camera, not balanced")


def pattern_of(raw: Raw) -> Pattern | None:
    return pattern_in(raw.headers, raw.planes.shape[1]) if len(raw.planes) == 1 else None


def pattern_in(headers: tuple[Header, ...], height: int) -> Pattern | None:
    values = {name: value for name, value, _ in headers}
    text = str(values.get("BAYERPAT") or "").strip().upper()
    if text not in get_args(Pattern.__value__):
        return None
    x, y = (_whole(values.get(name)) for name in ("XBAYROFF", "YBAYROFF"))
    if str(values.get("ROWORDER", "")).strip().upper() == "BOTTOM-UP":
        y += height - 1
    return cast(Pattern, shifted(text, x, y))


def shifted(pattern: str, x: int, y: int) -> str:
    return "".join(pattern[(row + y) % 2 * 2 + (col + x) % 2] for row in (0, 1) for col in (0, 1))


def is_from_colour_camera(raw: Raw) -> bool:
    marked = any((name, value) == COLOUR_CAMERA[:2] for name, value, _ in raw.headers)
    return marked or pattern_of(raw) is not None


def cells(pattern: Pattern, colour: int) -> list[tuple[int, int]]:
    return [divmod(i, 2) for i, name in enumerate(pattern) if name == "RGB"[colour]]


def interpolate(mosaic: Any, pattern: Pattern, colour: int | None = None) -> Any:
    from redshift_lab.imaging.mosaic_kernels import fill

    height, width = mosaic.shape
    padded = np.pad(mosaic, 1, mode="reflect").astype(np.float32, copy=False)
    wanted = range(COLOURS) if colour is None else (colour,)
    out = np.empty((len(wanted), height, width), np.float32)
    for plane, c in zip(out, wanted, strict=True):
        row, column = cells(pattern, c)[0]

        def work(
            y0: int, y1: int, row: int = row, column: int = column, c: int = c, plane: Any = plane
        ) -> None:
            fill(padded, row, column, c == 1, plane, y0, y1)

        for_rows(height, work)
    return out if colour is None else out[0]


def spread_of(colour: int) -> tuple[tuple[tuple[float, ...], ...], float]:
    if "RGB"[colour] == "G":
        return ((0, 0.25, 0), (0.25, 1, 0.25), (0, 0.25, 0)), 0.5
    return ((0.25, 0.5, 0.25), (0.5, 1, 0.5), (0.25, 0.5, 0.25)), 0.25


def _whole(value: object) -> int:
    try:
        return int(float(str(value)))
    except ValueError:
        return 0
