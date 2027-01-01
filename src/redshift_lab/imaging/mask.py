from hashlib import sha256
from typing import Any, NamedTuple, Self

import numpy as np

from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parts import Packed, pack, unpack
from redshift_lab.imaging.readers import Raw

_WHITE = 65535


class Mask(NamedTuple):
    key: str
    width: int
    height: int
    data: bytes
    packed: Packed = "zstd"

    @classmethod
    def of(cls, pixels: Pixels) -> Self:
        height, width = pixels.shape

        def rows(y0: int, y1: int) -> Any:
            return np.rint(np.clip(pixels[y0:y1], 0, 1) * _WHITE).astype("<u2")

        data = pack(height, rows)
        return cls(sha256(data).hexdigest(), width, height, data)

    def weights(self) -> Pixels:
        out: Pixels = np.empty((self.height, self.width), np.float32)

        def use(y0: int, values: Any) -> None:
            rows = values.reshape(-1, self.width)
            out[y0 : y0 + len(rows)] = rows
            out[y0 : y0 + len(rows)] /= _WHITE

        unpack(self.data, "<u2", self.width, use, self.packed)
        return out

    def image(self) -> Image:
        return Image(Raw(self.weights()[None], (0.0, 1.0), may_be_linear=False))

    def entry(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "width": self.width,
            "height": self.height,
            "packed": self.packed,
            "length": len(self.data),
        }


def read_mask(entry: dict[str, Any], data: bytes) -> Mask:
    if sha256(data).hexdigest() != entry["key"]:
        raise ValueError("The file is damaged: a mask doesn't match its checksum")
    return Mask(entry["key"], entry["width"], entry["height"], data, entry.get("packed", "zlib"))
