import zlib
from collections.abc import Callable
from typing import Any, Literal

import imagecodecs
import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.parallel import for_rows

type Packed = Literal["zlib", "zstd"]

ROWS = 256
_DAMAGED = "The file is damaged: its data doesn't have the size it says"


def pack(height: int, rows_of: Callable[[int, int], NDArray[Any]]) -> bytes:
    def work(first: int, last: int) -> bytes:
        out = b""
        for i in range(first, last):
            rows = rows_of(i * ROWS, min((i + 1) * ROWS, height))
            data = imagecodecs.zstd_encode(rows.view(np.uint8).reshape(-1, rows.itemsize).T.tobytes(), level=1)
            out += len(data).to_bytes(4, "little") + data
        return out

    return b"".join(for_rows(-(-height // ROWS), work, least=1))


def inflate(data: Any, most: int, packed: Packed = "zlib") -> bytes:
    if packed == "zstd":
        try:
            return bytes(imagecodecs.zstd_decode(data, out=most))
        except Exception as err:
            raise ValueError(_DAMAGED) from err
    whole = zlib.decompressobj()
    out = whole.decompress(data, max(most, 1))
    if whole.decompress(whole.unconsumed_tail, 1) or not whole.eof:
        raise ValueError(_DAMAGED)
    return out


def unpack(
    data: Any, dtype: Any, width: int, use: Callable[[int, NDArray[Any]], None], packed: Packed = "zstd"
) -> None:
    parts, at = [], 0
    while at < len(data):
        end = at + 4 + int.from_bytes(data[at : at + 4], "little")
        parts.append((at + 4, end))
        at = end
    size = np.dtype(dtype).itemsize

    def work(first: int, last: int) -> None:
        for i in range(first, last):
            raw = inflate(data[slice(*parts[i])], ROWS * width * size, packed)
            use(i * ROWS, np.frombuffer(raw, np.uint8).reshape(size, -1).T.copy().view(dtype).ravel())

    for_rows(len(parts), work, least=1)
