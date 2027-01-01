from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.export_headers import export_headers, to_fits
from redshift_lab.imaging.files import replacing
from redshift_lab.imaging.image import Image, float_top
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.store import OpenImage

type Samples = NDArray[Any]

_PHOTOS: dict[str, type[np.unsignedinteger[Any]]] = {
    ".png": np.uint16,
    ".jpg": np.uint8,
    ".jpeg": np.uint8,
}
EXPORT_SUFFIXES = frozenset((".fits", ".fit", ".xisf", ".tif", ".tiff", *_PHOTOS))


def export(path: Path, entry: OpenImage, stretched: bool) -> None:
    suffix = path.suffix.lower()
    with replacing(path) as f:
        if suffix in _PHOTOS:
            _write_photo(f, suffix, shown(entry.image, stretched, _PHOTOS[suffix]))
        elif suffix in (".fits", ".fit"):
            _write_fits(f, entry)
        elif suffix == ".xisf":
            _write_xisf(f, entry)
        else:
            _write_tiff(f, entry)


def _samples(entry: OpenImage) -> Samples:
    if _changed(entry):
        return entry.image.levels[0]
    raw = entry.project.raw
    x, y = entry.corner
    channels, height, width = entry.image.shape
    planes = raw.planes[:channels, y : y + height, x : x + width]
    offset = _offset(raw)
    if planes.dtype.kind == "i" and offset == -np.iinfo(planes.dtype).min:
        unsigned = np.dtype(f"u{planes.dtype.itemsize}")
        native = planes.astype(planes.dtype.newbyteorder("="))
        out: Samples = native.view(unsigned) ^ unsigned.type(offset)
        return out
    if offset:
        return planes.astype(np.int32 if planes.dtype.itemsize <= 2 else np.float64) + int(offset)
    return planes


def _offset(raw: Raw) -> float:
    dtype = raw.planes.dtype
    if dtype.kind == "f" or raw.limits is None or raw.limits[1] != np.iinfo(dtype).max:
        return 0
    return -raw.limits[0]


def _changed(entry: OpenImage) -> bool:
    return any(step["type"] != "crop" for step in entry.project.instructions)


def _without_signs(planes: Samples) -> Samples:
    if planes.dtype.kind != "i":
        return planes
    return planes.astype(np.float32 if planes.dtype.itemsize <= 2 else np.float64)


def _write_fits(f: BinaryIO, entry: OpenImage) -> None:
    from astropy.io import fits

    planes = _samples(entry)
    if planes.dtype == np.float16:
        planes = planes.astype(np.float32)
    header = to_fits(export_headers(entry.project, entry.corner))
    fits.PrimaryHDU(planes if len(planes) > 1 else planes[0], header).writeto(f)


def _write_xisf(f: BinaryIO, entry: OpenImage) -> None:
    from redshift_lab.imaging.xisf import write_xisf

    planes = _without_signs(_samples(entry))
    if planes.dtype == np.float16:
        planes = planes.astype(np.float32)
    raw = entry.project.raw
    limits = (0.0, 1.0) if _changed(entry) else raw.limits
    if limits is not None and not _changed(entry):
        limits = limits[0] + _offset(raw), limits[1] + _offset(raw)
    if limits is None:
        limits = 0.0, float_top(float(np.max(planes, where=np.isfinite(planes), initial=0)))
    write_xisf(f, planes, limits, export_headers(entry.project, entry.corner))


def _write_tiff(f: BinaryIO, entry: OpenImage) -> None:
    import tifffile

    planes = _without_signs(_samples(entry))
    cards = to_fits(export_headers(entry.project, entry.corner))
    cards.insert(0, ("SIMPLE", True))
    tifffile.imwrite(
        f,
        np.moveaxis(planes, 0, -1) if len(planes) > 1 else planes[0],
        photometric="rgb" if len(planes) > 1 else "minisblack",
        description=cards.tostring(sep="\n", endcard=False, padding=False),
        metadata=None,
        software=False,
    )


def shown(image: Image, stretched: bool, dtype: type[np.unsignedinteger[Any]]) -> Samples:
    unit = image.levels[0]
    channels, height, width = image.shape
    top = np.iinfo(dtype).max
    shadows, m = np.array(image.stretch, np.float32).T
    out = np.empty((height, width, channels), dtype)

    def work(y0: int, y1: int) -> None:
        part = np.moveaxis(unit[:, y0:y1], 0, -1)
        if stretched:
            part = np.clip((part - shadows) / (1 - shadows), 0, 1)
            part = (m - 1) * part / ((2 * m - 1) * part - m)
        out[y0:y1] = np.rint(np.clip(part, 0, 1) * top)

    for_rows(height, work)
    return out if channels > 1 else out[..., 0]


def _write_photo(f: BinaryIO, suffix: str, pixels: Samples) -> None:
    import imagecodecs

    if suffix == ".png":
        f.write(imagecodecs.png_encode(pixels))
    else:
        f.write(imagecodecs.jpeg8_encode(pixels, level=100, subsampling="444"))
