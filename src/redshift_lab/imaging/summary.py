import re
from pathlib import Path
from typing import NamedTuple

from redshift_lab.imaging import readers
from redshift_lab.imaging.readers import Header
from redshift_lab.imaging.redshift import SUFFIX, read_redshift_header

SUFFIXES = readers.SUFFIXES | {SUFFIX}
_FITS = {".fits", ".fit", ".fts", ".fz"}
_FITS_BLOCK = 2880
_SOURCE = re.compile(r"[/\\]([^/\\\"'<>&;|:]+)\.(?:xisf|fits?|fts|tiff?)\b", re.IGNORECASE)


class Summary(NamedTuple):
    width: int
    height: int
    channels: int
    headers: tuple[Header, ...] = ()
    text: str = ""
    calibrated: bool = False

    def sources(self) -> list[str]:
        return _SOURCE.findall(self.text)


def summarise(path: Path) -> Summary:
    suffix = path.suffix.lower()
    end = 0
    if suffix in _FITS:
        summary, end = _summarise_fits(path)
    elif suffix == ".xisf":
        from redshift_lab.imaging.xisf import read_xisf_header

        width, height, channels, headers, end, text = read_xisf_header(path)
        summary = Summary(width, height, channels, headers, text)
    elif suffix == SUFFIX:
        header, end = read_redshift_header(path)
        image = header["image"]
        headers = tuple((name, value, note) for name, value, note in header["metadata"]["headers"])
        calibrated = header["metadata"].get("calibration") is not None
        size = image["width"], image["height"], image["channels"]
        summary = Summary(*size, headers, calibrated=calibrated)
    elif suffix in (".tif", ".tiff"):
        summary, end = _summarise_tiff(path)
    elif suffix in readers.CAMERA_SUFFIXES:
        from redshift_lab.imaging.camera import read_camera_headers

        summary = Summary(*read_camera_headers(path))
    else:
        channels, height, width = readers.read_image(path).planes.shape
        summary = Summary(width, height, channels)
    if path.stat().st_size < end:
        raise ValueError("The file is cut short: some of its pixels are missing")
    return summary._replace(channels=3 if summary.channels >= 3 else 1)


def _summarise_fits(path: Path) -> tuple[Summary, int]:
    from astropy.io import fits

    with fits.open(path) as hdus:
        for hdu in hdus:
            if not readers.is_fits_image(hdu):
                continue
            header, place = hdu.header, hdu.fileinfo()
            channels = header["NAXIS3"] if header["NAXIS"] == 3 else 1
            headers = readers.fits_headers(hdus, hdu)
            end = place["datLoc"] + place["datSpan"] - _FITS_BLOCK
            return Summary(header["NAXIS1"], header["NAXIS2"], channels, headers), end
    raise ValueError("The FITS file has no image")


def _summarise_tiff(path: Path) -> tuple[Summary, int]:
    import tifffile

    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        sizes = dict(zip(page.axes, page.shape, strict=True))
        blocks = zip(page.dataoffsets, page.databytecounts, strict=True)
        end = max((start + size for start, size in blocks), default=0)
        headers = readers.tiff_headers(page)
    if set(sizes) not in ({"Y", "X"}, {"Y", "X", "S"}):
        raise ValueError(f"Unsupported TIFF layout: {page.axes}")
    return Summary(sizes["X"], sizes["Y"], sizes.get("S", 1), headers), end
