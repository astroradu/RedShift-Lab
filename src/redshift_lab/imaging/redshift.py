import json
import shutil
import struct
from collections.abc import Callable, Iterable, Mapping, MutableMapping
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any, BinaryIO, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.files import replacing
from redshift_lab.imaging.layer import Layer, read_layer
from redshift_lab.imaging.mask import Mask, read_mask
from redshift_lab.imaging.profiles import Profiles
from redshift_lab.imaging.readers import Header, Raw
from redshift_lab.imaging.samples import pack_samples, unpack_samples
from redshift_lab.imaging.saved import read_saved

SUFFIX = ".redshift"
_SIGNATURE = b"REDSHIFT"
VERSION = 4
_START = struct.Struct("<8sII")
ALIGN = 4096
_CHUNK = 16 * 1024 * 1024
type Known = MutableMapping[tuple[str, bytes], NDArray[Any]]

ROOM = 64 * 1024


class Project(NamedTuple):
    raw: Raw
    instructions: tuple[dict[str, Any], ...] = ()
    solution: dict[str, Any] | None = None
    measurement: dict[str, Any] | None = None
    psf: list[dict[str, Any]] | None = None
    calibration: dict[str, Any] | None = None
    registration: dict[str, Any] | None = None
    master: dict[str, Any] | None = None
    stack: dict[str, Any] | None = None
    mask: dict[str, Any] | None = None
    masks: Mapping[str, Mask] = MappingProxyType({})
    layers: Mapping[str, Layer] = MappingProxyType({})
    origin: dict[str, Any] | None = None
    family: Mapping[str, dict[str, Any]] = MappingProxyType({})
    fire: bool = False
    is_mask: bool = False

    @property
    def mask_keys(self) -> set[str]:
        uses = [*(step.get("mask") for step in self.instructions), self.mask]
        return {use["key"] for use in uses if use}

    @property
    def used_layers(self) -> dict[str, Layer]:
        keys = [step["layer"] for step in self.instructions if "layer" in step]
        return {key: self.layers[key] for key in keys}


def _refs(
    origin: dict[str, Any] | None, steps: Iterable[dict[str, Any]], mask: dict[str, Any] | None
) -> set[str]:
    refs = set(origin["sources"]) if origin else set()
    for use in (mask, *(step.get("mask") for step in steps), *steps):
        if use and "source" in use:
            refs.add(use["source"])
    return refs


def family_of(projects: Iterable[Project]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for project in projects:
        waiting = _refs(project.origin, project.instructions, project.mask)
        while waiting:
            key = waiting.pop()
            if key in out or key not in project.family:
                continue
            found = out[key] = project.family[key]
            waiting |= _refs(found["origin"], found["steps"], found["mask"])
    return out


def write_redshift(path: Path, project: Project, room: int = 0, step: float | None = None) -> None:
    with replacing(path) as f:
        write_block(f, project, room=room, step=step)


def write_block(
    f: BinaryIO, project: Project, wrote: Callable[[int], None] = lambda _: None, room: int = 0,
    step: float | None = None,
) -> None:
    first = f.tell()
    planes = project.raw.planes
    channels, height, width = planes.shape
    masks, layers = list(project.masks.values()), list(project.used_layers.values())
    family = family_of([project])
    psf = Profiles.of(project.psf)
    samples = pack_samples(planes, step)
    header = json.dumps(
        {
            "image": {
                "width": width,
                "height": height,
                "channels": channels,
                "dtype": planes.dtype.str,
                "limits": project.raw.limits,
                "linear": project.raw.may_be_linear,
                "year": project.raw.year,
                "packed": samples.about,
            },
            "instructions": project.instructions,
            "metadata": {
                "headers": project.raw.headers,
                "solution": project.solution,
                "measurement": project.measurement,
                "calibration": project.calibration,
                "registration": project.registration,
                "master": project.master,
                "stack": project.stack,
                **({"origin": project.origin} if project.origin else {}),
                **({"family": family} if family else {}),
                **({"fire": True} if project.fire else {}),
                **({"is_mask": True} if project.is_mask else {}),
            },
            **({"mask": project.mask, "masks": [m.entry() for m in masks]} if masks else {}),
            **({"layers": [layer.entry() for layer in layers]} if layers else {}),
            **({"psf": psf.entry()} if psf is not None else {}),
        }
    ).encode()
    header += b" " * room

    f.write(_START.pack(_SIGNATURE, VERSION, len(header)) + header)
    f.write(bytes(first + _samples_at(len(header)) - f.tell()))
    for at in range(0, len(samples.data), _CHUNK):
        part = memoryview(samples.data)[at : at + _CHUNK]
        f.write(part)
        wrote(planes.nbytes * len(part) // len(samples.data))
    f.write(sha256(samples.data).digest())
    parts = [part.data for part in masks] + [part.data for part in layers]
    for data in parts if psf is None else [*parts, psf.data]:
        f.write(data)
        wrote(len(data))


def measured_now(measurement: dict[str, Any] | None) -> dict[str, Any] | None:
    return measurement if measurement and "star_snr" in measurement else None


def read_redshift(path: Path) -> Project:
    with path.open("rb") as f:
        return read_block(f)


def read_block(f: BinaryIO, known: Known | None = None) -> Project:
    first = f.tell()
    header, start, _ = _read_header(f)
    image, metadata = header["image"], header["metadata"]
    f.seek(first + start)
    samples = _read_samples(f, image, known=known)
    masks = [read_mask(entry, f.read(entry["length"])) for entry in header.get("masks", ())]
    layers = [read_layer(entry, f.read(entry["length"])) for entry in header.get("layers", ())]
    psf = metadata.get("psf")
    if entry := header.get("psf"):
        psf = Profiles.read(entry, f.read(entry["length"]))
    limits = image["limits"]
    raw = Raw(
        samples,
        limits and (limits[0], limits[1]),
        image["linear"],
        image["year"],
        tuple((name, value, comment) for name, value, comment in metadata["headers"]),
    )
    return Project(
        raw,
        tuple(header["instructions"]),
        metadata["solution"],
        measured_now(metadata["measurement"]),
        Profiles.of(psf),
        metadata.get("calibration"),
        metadata.get("registration"),
        metadata.get("master"),
        metadata.get("stack"),
        header.get("mask"),
        {mask.key: mask for mask in masks},
        {layer.key: layer for layer in layers},
        metadata.get("origin"),
        metadata.get("family", {}),
        metadata.get("fire", False),
        metadata.get("is_mask", False),
    )


def labels_of(f: BinaryIO) -> tuple[Any, float | None]:
    header, *_ = _read_header(f)
    return header["metadata"]["headers"], header["image"]["year"]


def _read_samples(
    f: BinaryIO, image: dict[str, Any], check: bool = True, room: NDArray[Any] | None = None, known: Known | None = None
) -> NDArray[Any]:
    shape, dtype = (image["channels"], image["height"], image["width"]), np.dtype(image["dtype"])
    packed = image.get("packed")
    size = packed["length"] if packed else int(np.prod(shape)) * dtype.itemsize
    data = np.fromfile(f, np.uint8, size)
    digest = f.read(sha256().digest_size)
    if len(data) < size or (check and sha256(data).digest() != digest):
        raise ValueError("The file is damaged: its pixels don't match their checksum")
    about = json.dumps(image), digest
    if known is not None and (same := known.get(about)) is not None:
        return same
    out: NDArray[Any]
    if packed:
        out = np.empty(shape, dtype) if room is None else room
        unpack_samples(memoryview(data), packed, out)
    else:
        out = data.view(dtype).reshape(shape)
    if known is not None:
        known[about] = out
    return out


def load_samples(path: Path, check: bool = True, room: NDArray[Any] | None = None) -> NDArray[Any]:
    with path.open("rb") as f:
        header, start, _ = _read_header(f)
        image = header["image"]
        if "packed" in image:
            f.seek(start)
            return _read_samples(f, image, check, room)
        shape = image["channels"], image["height"], image["width"]
        samples: NDArray[Any] = np.memmap(f, np.dtype(image["dtype"]), "r", start, shape)
        f.seek(start + samples.nbytes)
        digest = f.read(sha256().digest_size)
        if check and sha256(np.ravel(samples).view(np.uint8)).digest() != digest:
            raise ValueError("The file is damaged: its pixels don't match their checksum")
    return samples


def read_redshift_header(path: Path) -> tuple[dict[str, Any], int]:
    header, start, _ = _header_of(path)
    image = header["image"]
    if "packed" in image:
        return header, start + image["packed"]["length"]
    count = image["channels"] * image["height"] * image["width"]
    return header, start + count * np.dtype(image["dtype"]).itemsize


def update_metadata(path: Path, target: Path, **values: Any) -> None:
    header, start, version = _header_of(path)
    header["metadata"].update(values)
    _replace_header(path, target, header, start, version)


def update_headers(path: Path, headers: tuple[Header, ...], year: float | None) -> None:
    header, start, version = _header_of(path)
    header["metadata"]["headers"], header["image"]["year"] = headers, year
    _replace_header(path, path, header, start, version)


def _header_of(path: Path) -> tuple[dict[str, Any], int, int]:
    with path.open("rb") as f:
        return _read_header(f)


def _replace_header(path: Path, target: Path, header: dict[str, Any], start: int, version: int) -> None:
    text = json.dumps(header).encode()
    if target == path and _samples_at(len(text)) <= start:
        intro = _START.pack(_SIGNATURE, version, start - _START.size) + text
        with path.open("r+b") as out:
            out.write(intro.ljust(start))
        return
    intro = _START.pack(_SIGNATURE, version, len(text)) + text
    with replacing(target) as out, path.open("rb") as f:
        out.write(intro.ljust(_samples_at(len(text)), b"\0"))
        f.seek(start)
        shutil.copyfileobj(f, out, _CHUNK)


def _read_header(f: BinaryIO) -> tuple[dict[str, Any], int, int]:
    start = f.read(_START.size)
    if len(start) < _START.size or not start.startswith(_SIGNATURE):
        raise ValueError("Not a .redshift file")
    _, version, length = _START.unpack(start)
    if not 1 <= version <= VERSION:
        raise ValueError(f"This file needs a newer version of the app (format {version})")
    return read_saved(f.read(length)), _samples_at(length), version


def _samples_at(header_length: int) -> int:
    return -(-(_START.size + header_length) // ALIGN) * ALIGN
