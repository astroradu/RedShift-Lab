from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

type Header = tuple[str, str | int | float | bool | None, str]

BLACK = ("BLACK1", "BLACK2", "BLACK3", "BLACK4")


class Raw(NamedTuple):
    planes: NDArray[Any]
    limits: tuple[float, float] | None
    may_be_linear: bool = True
    year: float | None = None
    headers: tuple[Header, ...] = ()


def read_image(path: Path) -> Raw:
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Unsupported file type: {path.suffix or path.name}")
    return reader(path)


def read_bytes(data: bytes, suffix: str) -> Raw:
    if suffix.lower() not in _READERS:
        raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")
    with TemporaryDirectory() as folder:
        path = Path(folder, f"pasted{suffix}")
        path.write_bytes(data)
        return read_image(path)


def year_of(date: object) -> float | None:
    try:
        taken = datetime.fromisoformat(str(date).strip(" '"))
    except ValueError:
        return None
    taken = taken.replace(tzinfo=taken.tzinfo or UTC)
    return 2000 + (taken - datetime(2000, 1, 1, 12, tzinfo=UTC)).total_seconds() / (365.25 * 86400)


def _limits(dtype: np.dtype[Any]) -> tuple[float, float] | None:
    return None if dtype.kind == "f" else (0.0, float(np.iinfo(dtype).max))


def _read_fits(path: Path) -> Raw:
    from astropy.io import fits

    with fits.open(path, memmap=False, do_not_scale_image_data=True) as hdus:
        for hdu in hdus:
            if not is_fits_image(hdu):
                continue
            zero, scale = hdu.header.get("BZERO", 0.0), hdu.header.get("BSCALE", 1.0)
            bottom_up = str(hdu.header.get("ROWORDER", "")).strip().upper() == "BOTTOM-UP"
            headers = fits_headers(hdus, hdu)
            year = year_of(next((value for name, value, _ in headers if name == "DATE-OBS" and value), None))
            try:
                data = hdu.data
            except (TypeError, ValueError) as err:
                raise ValueError("The FITS file is damaged or cut short") from err
            if data is None:
                continue
            planes = data if data.ndim == 3 else data[None]
            if bottom_up:
                planes = planes[:, ::-1]
            if planes.dtype.kind == "f" or scale != 1:
                if zero or scale != 1:
                    planes = planes.astype(np.float64) * scale + zero
                return Raw(planes, None, year=year, headers=headers)
            top = float(np.iinfo(planes.dtype).max)
            return Raw(planes, (-zero, top), year=year, headers=headers)
    raise ValueError("The FITS file has no image")


def is_fits_image(hdu: Any) -> bool:
    return getattr(hdu, "is_image", False) and hdu.header.get("NAXIS", 0) in (2, 3)


def fits_headers(hdus: Any, hdu: Any) -> tuple[Header, ...]:
    headers = _read_cards(hdu.header)
    if hdu is hdus[0]:
        return headers
    return (*(h for h in _read_cards(hdus[0].header) if h[0] not in hdu.header), *headers)


def _read_cards(header: Any) -> tuple[Header, ...]:
    return tuple(read_card(card) for card in header.copy(strip=True).cards)


def read_card(card: Any) -> Header:
    from astropy.io.fits import Card, VerifyError
    from astropy.io.fits.card import Undefined

    try:
        value, comment = card.value, card.comment
    except VerifyError:
        try:
            fixed = Card.fromstring(card.image)
            return card.keyword, str(fixed.value), fixed.comment
        except VerifyError:
            return card.keyword, card.image[8:].lstrip("= ").rstrip(), ""
    if isinstance(value, str | int | float):
        return card.keyword, value, comment
    return card.keyword, None if isinstance(value, Undefined) else str(value), comment


def _read_xisf(path: Path) -> Raw:
    from redshift_lab.imaging.xisf import read_xisf

    planes, lo, hi, date, headers = read_xisf(path)
    return Raw(planes, (lo, hi), year=year_of(date), headers=headers)


def _read_tiff(path: Path) -> Raw:
    import tifffile

    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        data, axes = page.asarray(), page.axes
        headers = tiff_headers(page)
    if axes == "YXS":
        data = np.moveaxis(data, -1, 0)
    elif axes == "YX":
        data = data[None]
    elif axes != "SYX":
        raise ValueError(f"Unsupported TIFF layout: {axes}")
    date = next((value for name, value, _ in headers if name == "DATE-OBS"), None)
    return Raw(data, _limits(data.dtype), year=year_of(date), headers=headers)


def tiff_headers(page: Any) -> tuple[Header, ...]:
    from astropy.io import fits

    if not page.description.startswith("SIMPLE  ="):
        return ()
    return _read_cards(fits.Header.fromstring(page.description, sep="\n"))


def _read_photo(path: Path) -> Raw:
    import imagecodecs

    data = path.read_bytes()
    png = path.suffix.lower() == ".png"
    pixels = imagecodecs.png_decode(data) if png else imagecodecs.jpeg8_decode(data)
    planes = pixels[None] if pixels.ndim == 2 else np.moveaxis(pixels, -1, 0)
    return Raw(planes, _limits(planes.dtype), may_be_linear=False)


def _read_camera(path: Path) -> Raw:
    from redshift_lab.imaging.camera import read_camera

    planes, headers = read_camera(path)
    date = next((value for name, value, _ in headers if name == "DATE-LOC"), None)
    return Raw(planes, _limits(planes.dtype), year=year_of(date), headers=headers)


CAMERA_SUFFIXES = (".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".rw2", ".pef", ".raf")
_READERS: dict[str, Callable[[Path], Raw]] = {
    **dict.fromkeys((".fits", ".fit", ".fts", ".fz"), _read_fits),
    ".xisf": _read_xisf,
    **dict.fromkeys((".tif", ".tiff"), _read_tiff),
    **dict.fromkeys((".png", ".jpg", ".jpeg"), _read_photo),
    **dict.fromkeys(CAMERA_SUFFIXES, _read_camera),
}

SUFFIXES = frozenset(_READERS)
