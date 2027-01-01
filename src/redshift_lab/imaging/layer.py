from hashlib import sha256
from typing import Any, NamedTuple, Self

import numpy as np

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parts import Packed, pack, unpack


class Layer(NamedTuple):
    key: str
    channels: int
    width: int
    height: int
    step: float
    data: bytes
    packed: Packed = "zstd"

    @classmethod
    def of(cls, pixels: Pixels, step: float) -> Self:
        channels, height, width = pixels.shape
        flat = pixels.reshape(channels * height, width)

        def rows(y0: int, y1: int) -> Any:
            whole = np.rint(flat[y0:y1] / np.float32(step)).astype(np.int32)
            return ((whole << 1) ^ (whole >> 31)).astype("<u4")

        data = pack(len(flat), rows)
        return cls(sha256(data).hexdigest(), channels, width, height, step, data)

    def pixels(self) -> Pixels:
        out: Pixels = np.empty((self.channels * self.height, self.width), np.float32)

        def use(y0: int, values: Any) -> None:
            whole = (values >> 1).astype(np.int32) ^ -(values & 1).astype(np.int32)
            rows = whole.reshape(-1, self.width).astype(np.float32)
            out[y0 : y0 + len(rows)] = rows * np.float32(self.step)

        unpack(self.data, "<u4", self.width, use, self.packed)
        return out.reshape(self.channels, self.height, self.width)

    def entry(self) -> dict[str, Any]:
        about = {name: getattr(self, name) for name in ("key", "channels", "width", "height", "step", "packed")}
        return {**about, "length": len(self.data)}


def read_layer(entry: dict[str, Any], data: bytes) -> Layer:
    if sha256(data).hexdigest() != entry["key"]:
        raise ValueError("The file is damaged: a stored result doesn't match its checksum")
    size = entry["channels"], entry["width"], entry["height"]
    return Layer(entry["key"], *size, entry["step"], data, entry.get("packed", "zlib"))
