from pathlib import Path

import numpy as np

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.mosaic import interpolate, pattern_of
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.redshift import (
    load_samples,
    read_redshift,
    read_redshift_header,
)
from redshift_lab.integration.defects import is_mosaic, spacing
from redshift_lab.integration.masters import to_range
from redshift_lab.integration.results import CalibratedLight


def open_corrected(
    light: CalibratedLight, check: bool, *, colours: bool = True, colour: int | None = None, room: Pixels | None = None
) -> Pixels:
    copy = light.correction.deconvolved if light.correction else None
    path = Path(light.frame.path)
    if not copy:
        return open_light(path, check, colours=colours, colour=colour, room=room)
    planes = load_samples(copy.path(light.frame.path), check, None if room is None or colour is not None else room[None])
    plane: Pixels = planes[colour or 0]
    return plane


def open_light(
    path: Path, check: bool, *, colours: bool = True, colour: int | None = None, room: Pixels | None = None
) -> Pixels:
    header = read_redshift_header(path)[0]
    image = header["image"]
    if image["channels"] > 1:
        raise ValueError("Lights in colour can't be stacked yet")
    if image["dtype"] == "<f4" and image["limits"] == [0, 1]:
        raw = Raw(
            load_samples(path, check, None if room is None else room[None]), (0.0, 1.0), headers=tuple(header["metadata"]["headers"])
        )
        pixels: Pixels = np.asarray(raw.planes)
    else:
        raw = read_redshift(path).raw
        pixels = to_range(raw)
    if colour is not None:
        pattern = pattern_of(raw._replace(planes=pixels))
        if not pattern:
            raise ValueError("Mono lights can't be mixed with those of a colour camera")
        filled: Pixels = interpolate(pixels[0], pattern, colour)
        return filled
    if spacing(raw) == 2 or (colours and is_mosaic(pixels)):
        raise ValueError("The file doesn't say which colours its pixels have")
    plane: Pixels = pixels[0]
    return plane
