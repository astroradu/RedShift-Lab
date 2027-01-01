from __future__ import annotations

import hashlib
import zlib
from base64 import b64decode, b64encode
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from redshift_lab.correction import kernels
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.mosaic import COLOURS
from redshift_lab.imaging.parts import inflate

SIDE = 64
_MORE = 2


class Clean(BaseModel):
    id: str
    source: str
    size: tuple[int, int]
    values: str

    def at(self, places: NDArray[Any], size: tuple[int, int], colour: int | None) -> NDArray[Any]:
        columns, rows = self.size[0] // SIDE, self.size[1] // SIDE
        grid = np.frombuffer(inflate(b64decode(self.values), 4 * COLOURS * rows * columns), "<f4")
        grid = grid.reshape(-1, rows, columns)[colour or 0]
        grid = np.pad(grid, _MORE, mode="reflect", reflect_type="odd")
        on_image = places.reshape(-1, 1, 2) * (np.array(self.size) / size) + _MORE * SIDE
        out = np.empty((len(on_image), 1), np.float32)
        kernels.warp(grid, on_image, SIDE, out, 0, len(out))
        return out.reshape(places.shape[:-1]).astype(np.float64)


def clean_of(source: str, before: Pixels, after: Pixels, divided: bool) -> Clean:
    if before.shape != after.shape:
        raise ValueError("The two images don't have the same size")
    _, height, width = before.shape
    if min(width, height) <= _MORE * SIDE + SIDE:
        raise ValueError("The reference is too small")
    old, new = _means(before), _means(after)
    if divided:
        sky = np.median(new, axis=(1, 2), keepdims=True)
        gone = sky * (old / np.where(np.abs(new) > 1e-9, new, 1e-9) - 1)
    else:
        gone = old - new
    values = zlib.compress(gone.astype("<f4").tobytes(), 9)
    key = hashlib.sha256(source.encode() + values).hexdigest()[:16]
    return Clean(id=key, source=source, size=(width, height), values=b64encode(values).decode())


def _means(pixels: Pixels) -> NDArray[np.float64]:
    channels, height, width = pixels.shape
    rows, columns = height // SIDE, width // SIDE
    cut = pixels[:, : rows * SIDE, : columns * SIDE]
    out: NDArray[np.float64] = cut.reshape(channels, rows, SIDE, columns, SIDE).mean(
        (2, 4), np.float64
    )
    return out
