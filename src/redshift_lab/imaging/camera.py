from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, get_args

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.mosaic import Pattern
from redshift_lab.imaging.readers import BLACK, Header

_BITS = 16


def read_camera(path: Path) -> tuple[NDArray[np.uint16], tuple[Header, ...]]:
    with _opened(path) as raw:
        headers = _headers(raw)
        planes = np.ascontiguousarray(raw.raw_image_visible)[None] * np.uint16(_factor(raw))
    return planes, headers


def read_camera_headers(path: Path) -> tuple[int, int, int, tuple[Header, ...]]:
    with _opened(path) as raw:
        return raw.sizes.width, raw.sizes.height, 1, _headers(raw)


@contextmanager
def _opened(path: Path) -> Iterator[Any]:
    import rawpy

    try:
        with rawpy.imread(str(path)) as raw:
            yield raw
    except rawpy.LibRawFileUnsupportedError as err:
        raise ValueError("This camera or file type isn't supported") from err
    except rawpy.LibRawError as err:
        raise ValueError("The camera file can't be read. It may be damaged or cut short.") from err


def _factor(raw: Any) -> int:
    bits = int(raw.white_level).bit_length()
    return int(2 ** max(_BITS - bits, 0))


def _places(raw: Any) -> list[int]:
    try:
        whole = raw.raw_pattern
    except NotImplementedError:
        return []
    if whole is None or whole.shape != (2, 2):
        return []
    lit = np.roll(whole, (-raw.sizes.top_margin, -raw.sizes.left_margin), axis=(0, 1))
    return [int(i) for i in lit.ravel()]


def _headers(raw: Any) -> tuple[Header, ...]:
    places = _places(raw)
    pattern = "".join(raw.color_desc.decode()[i] for i in places)
    if pattern not in get_args(Pattern.__value__):
        raise ValueError("This camera's colour pattern isn't supported")
    levels, factor, other = raw.black_level_per_channel, _factor(raw), raw.other
    headers: list[Header] = [("BAYERPAT", pattern, "Colours of the first 2 x 2 pixels")]
    if other.shutter_speed > 0:
        headers.append(("EXPTIME", float(f"{other.shutter_speed:.6g}"), "Seconds"))
    if other.iso_speed > 0:
        headers.append(("GAIN", float(f"{other.iso_speed:.6g}"), "ISO"))
    if other.timestamp and other.timestamp.year > 1980:
        headers.append(("DATE-LOC", other.timestamp.isoformat(), "Camera's clock"))
    if any(levels):
        headers += [
            (name, float(levels[i] * factor), "Black level, pattern row by row")
            for name, i in zip(BLACK, places, strict=True)
        ]
    return tuple(headers)
