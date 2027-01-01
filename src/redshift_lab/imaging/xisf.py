import base64
import re
import struct
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

import imagecodecs
import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.parts import inflate

SIGNATURE = b"XISF0100"
_PROCESSING_KEYWORDS = {"HISTORY", "SSWEIGHT", "ROWORDER"}
_DAMAGED = "The XISF file is damaged: its pixels don't have the size it says"
ALIGN = 4096
NAMESPACE = "http://www.pixinsight.com/xisf"
_SAMPLE_FORMATS = {
    **{f"u{size}": f"UInt{8 * size}" for size in (1, 2, 4, 8)},
    **{f"f{size}": f"Float{8 * size}" for size in (4, 8)},
}


class XisfImage(NamedTuple):
    planes: NDArray[Any]
    lo: float
    hi: float
    date: str | None
    headers: tuple[tuple[str, str | int | float | bool, str], ...]


class XisfHeader(NamedTuple):
    width: int
    height: int
    channels: int
    headers: tuple[tuple[str, str | int | float | bool, str], ...]
    end: int
    text: str


def read_xisf(path: Path) -> XisfImage:
    image, _ = _first_image(path)
    fmt = image.get("sampleFormat", "")
    try:
        dtype = np.dtype(fmt.lower())
    except TypeError:
        raise ValueError(f"Unsupported XISF sample format: {fmt}") from None
    if dtype.kind not in "uf":
        raise ValueError(f"Unsupported XISF sample format: {fmt}")
    dtype = dtype.newbyteorder(">" if image.get("byteOrder") == "big" else "<")

    width, height, channels = _geometry(image)
    pixels = _load_block(path, image, width * height * channels * dtype.itemsize).view(dtype)
    if image.get("pixelStorage", "Planar") == "Normal":
        planes = np.moveaxis(pixels.reshape(height, width, channels), -1, 0)
    else:
        planes = pixels.reshape(channels, height, width)

    if "bounds" in image.attrib:
        lo, hi = (float(v) for v in image.attrib["bounds"].split(":"))
    else:
        lo, hi = 0.0, 1.0 if dtype.kind == "f" else float(np.iinfo(dtype).max)
    return XisfImage(planes, lo, hi, _date(image), _headers(image))


def read_xisf_header(path: Path) -> XisfHeader:
    image, text = _first_image(path)
    headers = _headers(image)
    kind = image.get("imageType")
    if kind and not any(name == "IMAGETYP" for name, _, _ in headers):
        headers = (*headers, ("IMAGETYP", kind, ""))
    where = image.get("location", "").split(":")
    end = int(where[1]) + int(where[2]) if where[0] == "attachment" else 0
    return XisfHeader(*_geometry(image), headers, end, text)


def _first_image(path: Path) -> tuple[ET.Element, str]:
    with path.open("rb") as f:
        head = f.read(16)
        if head[:8] != SIGNATURE:
            raise ValueError("Not an XISF file")
        text = f.read(struct.unpack("<I", head[8:12])[0]).rstrip(b"\0")
    root = ET.fromstring(text)
    image = next((e for e in root.iter() if e.tag.rpartition("}")[2] == "Image"), None)
    if image is None:
        raise ValueError("The XISF file has no image")
    return image, text.decode(errors="replace")


def _geometry(image: ET.Element) -> tuple[int, int, int]:
    *dims, channels = (int(v) for v in image.get("geometry", "").split(":"))
    if len(dims) != 2:
        raise ValueError("Only two-dimensional XISF images are supported")
    if min(*dims, channels) < 1:
        raise ValueError("The XISF image has no pixels")
    return dims[0], dims[1], channels


def _date(image: ET.Element) -> str | None:
    for e in image:
        if e.get("id") == "Observation:Time:Start" or e.get("name") == "DATE-OBS":
            return e.get("value")
    return None


def _headers(image: ET.Element) -> tuple[tuple[str, str | int | float | bool, str], ...]:
    return tuple(
        (name, fits_value(e.get("value", "")), e.get("comment", ""))
        for e in image
        if e.tag.rpartition("}")[2] == "FITSKeyword"
        and (name := e.get("name", "")) not in _PROCESSING_KEYWORDS
    )


def fits_value(text: str) -> str | int | float | bool:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] == "'":
        return text[1:-1].replace("''", "'").rstrip()
    if text in ("T", "F"):
        return text == "T"
    for number in (int, float):
        try:
            return number(text)
        except ValueError:
            pass
    return text


def _load_block(path: Path, image: ET.Element, size: int) -> NDArray[np.uint8]:
    data = _read_block(path, image, size)
    if data.size != size:
        raise ValueError(_DAMAGED)
    return data


def _read_block(path: Path, image: ET.Element, expected: int) -> NDArray[np.uint8]:
    kind, *where = image.get("location", "").split(":")
    raw: NDArray[np.uint8]
    if kind == "attachment":
        raw = np.fromfile(path, np.uint8, int(where[1]), offset=int(where[0]))
    elif kind == "inline" and where == ["base64"]:
        raw = np.frombuffer(base64.b64decode(image.text or ""), np.uint8)
    else:
        raise ValueError(f"Unsupported XISF data location: {kind}")

    compression = image.get("compression")
    if not compression:
        return raw
    codec, size, *item = compression.split(":")
    codec, _, shuffle = codec.partition("+")

    blocks = [tuple(map(int, b.split(","))) for b in image.get("subblocks", "").split(":") if b]
    blocks = blocks or [(raw.size, int(size))]
    if sum(unpacked for _, unpacked in blocks) != expected:
        raise ValueError(_DAMAGED)
    out, pos = [], 0
    for packed, unpacked in blocks:
        out.append(_decompress(codec, raw[pos : pos + packed], unpacked))
        pos += packed
    data = np.concatenate(out) if len(out) > 1 else out[0]

    if shuffle:
        n = int(item[0])
        whole = data.size - data.size % n
        data = np.concatenate([data[:whole].reshape(n, -1).T.ravel(), data[whole:]])
    return data


def _decompress(codec: str, data: NDArray[np.uint8], size: int) -> NDArray[np.uint8]:
    out: Any
    if codec == "zlib":
        out = inflate(data, size)
    elif codec in ("lz4", "lz4hc"):
        out = imagecodecs.lz4_decode(data.tobytes(), out=size)
    elif codec == "zstd":
        out = imagecodecs.zstd_decode(data.tobytes(), out=size)
    else:
        raise ValueError(f"Unsupported XISF compression: {codec}")
    return np.frombuffer(out, np.uint8)


def write_xisf(
    f: BinaryIO,
    planes: NDArray[Any],
    bounds: tuple[float, float],
    headers: tuple[tuple[str, str | int | float | bool | None, str], ...],
) -> None:
    channels, height, width = planes.shape
    image = ET.Element(
        "Image",
        geometry=f"{width}:{height}:{channels}",
        sampleFormat=_SAMPLE_FORMATS[planes.dtype.str[1:]],
        colorSpace="RGB" if channels == 3 else "Gray",
    )
    if planes.dtype.kind == "f" or bounds != (0, np.iinfo(planes.dtype).max):
        image.set("bounds", f"{bounds[0]!r}:{bounds[1]!r}")
    for name, value, comment in headers:
        if name in ("COMMENT", "HISTORY", ""):
            value, comment = None, str(value or comment)
        keyword = {"name": name, "value": fits_text(value), "comment": comment}
        ET.SubElement(image, "FITSKeyword", {k: xml_safe(v) for k, v in keyword.items()})
    root = ET.Element("xisf", version="1.0", xmlns=NAMESPACE)
    root.append(image)
    about = ET.SubElement(root, "Metadata")
    now = datetime.now(UTC).isoformat(timespec="seconds")
    ET.SubElement(about, "Property", id="XISF:CreationTime", type="TimePoint", value=now)
    ET.SubElement(about, "Property", id="XISF:CreatorApplication", type="String").text = "RedShift"

    def xml(start: int) -> bytes:
        image.set("location", f"attachment:{start}:{planes.nbytes}")
        return bytes(ET.tostring(root, "UTF-8", xml_declaration=True))

    start = -(-(16 + len(xml(10**20))) // ALIGN) * ALIGN
    text = xml(start)
    f.write(SIGNATURE + struct.pack("<II", len(text), 0) + text)
    f.write(bytes(start - f.tell()))
    little = planes.dtype.newbyteorder("<")
    for plane in planes:
        f.write(np.ascontiguousarray(plane, little).data)


def fits_text(value: str | int | float | bool | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return repr(value)


def xml_safe(text: str) -> str:
    return re.sub(r"[^ -\uD7FF\uE000-\uFFFD\U00010000-\U0010FFFF]+", " ", text)
