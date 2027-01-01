from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.parts import pack, unpack
from redshift_lab.imaging.samples_kernels import from_steps, to_steps

_MOST = 2**30


class PackedSamples(NamedTuple):
    about: dict[str, Any]
    data: bytes


def pack_samples(planes: NDArray[Any], step: float | None = None) -> PackedSamples:
    rounded = _rounded(planes, step) if step else None
    if rounded:
        return rounded
    channels, height, _ = planes.shape

    def rows(y0: int, y1: int) -> NDArray[Any]:
        return np.ascontiguousarray(_rows(planes, y0, y1))

    data = pack(channels * height, rows)
    return PackedSamples({"length": len(data)}, data)


def _rounded(planes: NDArray[Any], step: float) -> PackedSamples | None:
    channels, height, width = planes.shape
    base = [float(np.rint(np.median(plane[::5, ::5]) / step)) for plane in planes]
    furthest = max(abs(float(planes.min())), abs(float(planes.max()))) / step + max(map(abs, base))
    if not furthest < _MOST:
        return None
    bases = np.repeat(base, height)

    def rows(y0: int, y1: int) -> NDArray[Any]:
        out = np.empty((y1 - y0, width), np.uint32)
        to_steps(np.ascontiguousarray(_rows(planes, y0, y1)), y0, step, bases[y0:y1], out)
        return out

    data = pack(channels * height, rows)
    return PackedSamples({"length": len(data), "step": step, "base": base}, data)


def _rows(planes: NDArray[Any], y0: int, y1: int) -> NDArray[Any]:
    height = planes.shape[1]
    channels = range(y0 // height, (y1 - 1) // height + 1)
    parts = [planes[c, max(y0 - c * height, 0) : y1 - c * height] for c in channels]
    out: NDArray[Any] = parts[0] if len(parts) == 1 else np.concatenate(parts, dtype=planes.dtype)
    return out


def unpack_samples(data: Any, about: dict[str, Any], out: NDArray[Any]) -> None:
    channels, height, width = out.shape
    flat = out.reshape(channels * height, width)
    step: float = about.get("step", 0)
    bases = np.repeat(about["base"], height) if step else None

    def use(y0: int, values: NDArray[Any]) -> None:
        to = flat[y0 : y0 + len(values) // width]
        if bases is None:
            to[:] = values.reshape(-1, width)
        else:
            from_steps(values, y0, step, bases[y0 : y0 + len(to)], to)

    unpack(data, "<u4" if step else out.dtype, width, use)
