from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from redshift_lab.gpu.device import Card, GpuError, Shaders
from redshift_lab.imaging.image import Pixels
from redshift_lab.jobs import Job
from redshift_lab.stacking import kernels
from redshift_lab.stacking.scale import Light, Numbers
from redshift_lab.stacking.trails import CAP, SCALE, Mask

if TYPE_CHECKING:
    from redshift_lab.stacking.combine import Limits, _Levels, _Matched

_BUDGET = 512 * 1024**2
_GROUP = 16
_HUGE = 3e38
_FAR = 1e9

_WORK = np.dtype([
    ("width", "u4"), ("rows", "u4"), ("count", "u4"), ("light", "u4"),
    ("source_width", "i4"), ("source_height", "i4"), ("source_first", "i4"),
    ("step", "u4"), ("top", "u4"), ("node_columns", "u4"),
    ("corrected", "u4"), ("limit", "f4"), ("sky", "f4"), ("signal", "f4"), ("weight", "f4"),
    ("reach", "i4"), ("calm", "f4"), ("high", "f4"), ("low", "f4"), ("grow", "f4"), ("cap", "f4"),
    ("scale", "f4"), ("first", "u4"), ("last", "u4"),
    ("start", "f4"), ("bytes", "u4"), ("trail_width", "u4"), ("trail_rows", "u4"),
])
_NODE = np.dtype([("place", "i4", 2), ("rest", "f4", 2), ("how", "f4", 4)])
_LIGHT = np.dtype([(n, "f4") for n in ("variance", "gain", "above", "below", "weight", "signal", "share", "none")])
_BETWEEN = np.dtype([("first", "u4"), ("second", "u4"), ("along", "f4"), ("none", "f4")])


def _groups(*size: int) -> tuple[int, ...]:
    return tuple(-(-i // _GROUP) for i in size)


class Stacker:
    def __init__(self, card: Card, lights: list[Light], matched: "_Matched", step: int) -> None:
        self._card, self._lights, self._matched, self._step = card, lights, matched, step
        self._shaders = self.shaders_of(card)
        self._work = card.buffer(_WORK.itemsize)
        self._one_by_one = Lock()
        self._lanczos = card.filled(kernels._TABLE)
        self._source = card.buffer(4)
        self._nodes = card.buffer(4)

    @staticmethod
    def shaders_of(card: Card) -> Shaders:
        return card.shaders(Path(__file__).with_name("stack.wgsl"))

    def _run(self, name: str, buffers: dict[int, Any], *groups: int, **work: Any) -> None:
        numbers = np.zeros(1, _WORK)
        for key, value in work.items():
            numbers[key] = value
        with self._one_by_one:
            self._card.write(self._work, numbers)
            self._shaders.run(name, {0: self._work, **buffers}, groups)

    def _send(self, i: int, top: int, rows: int) -> dict[str, Any]:
        light, grid, correction = (
            self._lights[i], self._matched.grids[i], self._matched.corrections[i],
        )
        first, last = top // self._step, (top + rows - 1) // self._step + 2
        places = np.clip(grid[first:last], -_FAR, _FAR)
        nodes = np.zeros(places.shape[:2], _NODE)
        whole = np.floor(places)
        nodes["place"], nodes["rest"] = whole, places - whole
        if correction is not None:
            nodes["how"][..., :3] = correction[first:last]
        height, width = light.pixels.shape
        start = int(np.clip(places[..., 1].min() - 4, 0, height))
        end = int(np.clip(places[..., 1].max() + 5, start, height))
        self._source = self._fit(self._source, max(end - start, 1) * width * 4)
        self._nodes = self._fit(self._nodes, nodes.nbytes)
        self._card.write(self._source, light.pixels[start:end])
        self._card.write(self._nodes, nodes)
        return {
            "source_width": width, "source_height": height, "source_first": start,
            "step": self._step, "top": top - first * self._step, "node_columns": places.shape[1],
            "corrected": correction is not None, "sky": light.sky, "signal": light.signal,
        }

    def _fit(self, buffer: Any, size: int) -> Any:
        if size > self._card.largest:
            raise GpuError("a light is too large for it")
        return buffer if buffer.size >= size else self._card.buffer(size)

    def rows_at_once(self, width: int, halo: int) -> int:
        whole = len(self._lights) * width * 4
        if whole * (16 + 2 * halo) > self._card.largest:
            raise GpuError("there are too many lights for it")
        return max(min(_BUDGET, self._card.largest) // whole - 2 * halo, 16) // 2 * 2

    def start_rejecting(self, levels: "_Levels", limits: "Limits", rows: int, width: int, grow: float, clipped: float) -> None:
        count, matched, card = len(self._lights), self._matched, self._card
        pixels, words = rows * width, -(-count // 32)
        self._cube, self._factors = card.buffer(4 * count * pixels), card.buffer(4 * count * pixels)
        self._faintest, self._centre, self._contrast = (card.buffer(4 * pixels) for _ in range(3))
        self._marks, self._wider = (card.buffer(4 * words * pixels) for _ in range(2))
        self._packed = card.buffer(count * rows * (width + 32) // 4)
        about = np.zeros(count, _LIGHT)
        weights = matched.weights / matched.weights.sum()
        about["variance"], about["gain"], about["signal"] = matched.variance, matched.gain, matched.signal
        about["above"], about["below"] = matched.above, matched.below
        about["weight"], about["share"] = weights, 1 - weights
        self._about = card.filled(about)
        self._levels = levels
        self._boxes = card.filled(np.stack([levels.maps, levels.noise], axis=-1).astype(np.float32))
        self._limits, self._grow, self._clipped = limits, grow, clipped

    def reject(
        self, top: int, end: int, halo: int, rejected: NDArray[np.uint8], left: NDArray[np.int8],
        low: NDArray[np.uint16], faintest: Pixels, job: Job,
    ) -> None:
        height, width = faintest.shape
        count, card, matched, levels = len(self._lights), self._card, self._matched, self._levels
        first, last = max(top - halo, 0), min(end + halo, height)
        rows = last - first
        size = {"width": width, "rows": rows, "count": count}
        for i in range(count):
            job.check()
            place = self._send(i, first, rows)
            self._run(
                "load",
                {1: self._source, 2: self._nodes, 3: self._lanczos, 4: self._cube, 5: self._factors},
                *_groups(width, rows), 1, **size, **place, light=i, limit=self._clipped,
            )
        columns = levels.maps.shape[2]
        between = np.concatenate([
            _between(levels.x, np.arange(width), 1),
            _between(levels.y, np.arange(first, last), columns),
        ])
        self._run(
            "prepare",
            {4: self._cube, 5: self._factors, 6: self._about, 7: self._boxes, 8: card.filled(between),
             9: self._faintest, 10: self._centre},
            *_groups(width, rows), 1, **size, bytes=levels.maps[0].size,
        )
        self._run(
            "spread", {10: self._centre, 11: self._contrast}, *_groups(width, rows), 1,
            **size, reach=matched.reach, calm=matched.calm,
        )
        self._run(
            "clip",
            {4: self._cube, 5: self._factors, 6: self._about, 10: self._centre, 11: self._contrast,
             12: self._marks},
            *_groups(width, rows), 1, **size, high=self._limits.high, low=self._limits.low,
        )
        inner = {"first": top - first, "last": end - first}
        halved, across = (end // 2 - top // 2, width // 2), -(-(width // 2) // 4)
        self._run(
            "halve", {5: self._factors, 12: self._marks, 14: self._packed},
            *_groups(across, halved[0]), count, **size, **inner, cap=CAP, scale=SCALE,
        )
        found = card.read(self._packed, np.int8, count * halved[0] * across * 4)
        left[:, top // 2 : end // 2] = found.reshape(count, halved[0], -1)[..., : halved[1]]
        self._run(
            "grow_once", {5: self._factors, 12: self._marks, 13: self._wider},
            *_groups(width, rows), 1, **size, grow=self._grow,
        )
        self._run(
            "grow_again",
            {4: self._cube, 5: self._factors, 10: self._centre, 11: self._contrast, 12: self._marks,
             13: self._wider},
            *_groups(width, rows), 1, **size, grow=self._grow,
        )
        across = -(-width // 32)
        self._run(
            "pack", {12: self._marks, 14: self._packed}, *_groups(across, end - top), count,
            **size, **inner,
        )
        bits = card.read(self._packed, np.uint8, count * (end - top) * across * 4)
        rejected[:, top:end] = bits.reshape(count, end - top, -1)[..., : rejected.shape[2]]
        inside = np.s_[top - first : end - first]
        low[top:end] = card.read(self._contrast, np.float32, rows * width).reshape(rows, width)[inside]
        seen = card.read(self._faintest, np.float32, rows * width).reshape(rows, width)[inside]
        faintest[top:end] = np.where(seen > _HUGE / 2, np.float32(np.inf), seen)

    def stop_rejecting(self) -> None:
        for name in ("_cube", "_factors", "_marks", "_wider", "_packed", "_contrast", "_centre", "_faintest"):
            getattr(self, name).destroy()
            delattr(self, name)

    def average(
        self, weights: Numbers, rejected: NDArray[np.uint8], trails: dict[int, Mask],
        faintest: Pixels, kept: NDArray[np.float64], every: NDArray[np.float64],
        covered: NDArray[np.uint16], dropped: NDArray[np.uint16], job: Job,
    ) -> list[float]:
        height, width = faintest.shape
        card, count = self._card, len(self._lights)
        rows = min(height, min(_BUDGET, card.largest) // (16 * width) // 2 * 2)
        lost = np.zeros((count, 2))
        nothing = card.buffer(4)
        for top in range(0, height, rows):
            end = min(top + rows, height)
            size = (end - top) * width
            sums, counts = card.buffer(16 * size), card.buffer(4 * size)
            limits = card.filled(np.minimum(faintest[top:end], np.float32(_HUGE)))
            totals = [card.buffer(8) for _ in range(count)]
            marks = card.buffer((end - top) * rejected.shape[2])
            for i in range(count):
                job.check()
                place = self._send(i, top, end - top)
                card.write(marks, _padded(rejected[i, top:end]))
                trail = trails.get(i)
                self._run(
                    "add",
                    {1: self._source, 2: self._nodes, 3: self._lanczos, 9: limits, 15: sums, 16: counts,
                     17: marks, 18: nothing if trail is None else card.filled(_padded(trail)),
                     19: totals[i]},
                    *_groups(width, end - top), 1, width=width, rows=end - top, **place,
                    limit=self._clipped, weight=weights[i], first=top, bytes=rejected.shape[2],
                    trail_rows=0 if trail is None else trail.shape[0],
                    trail_width=0 if trail is None else trail.shape[1],
                )
                job.progress((top + (end - top) * (i + 1) / count) / height)
            found = card.read(sums, np.float32, 4 * size).reshape(end - top, width, 4)
            kept[top:end], every[top:end] = found[..., :2], found[..., 2:]
            seen = card.read(counts, np.uint32, size).reshape(end - top, width)
            covered[top:end], dropped[top:end] = seen & 0xFFFF, seen >> 16
            lost += [card.read(i, np.uint32, 2) for i in totals]
            for buffer in (sums, counts, limits, marks):
                buffer.destroy()
        return (lost[:, 0] / np.maximum(height * width - lost[:, 1], 1)).tolist()

    def strongest(self, calm: Pixels, lines: NDArray[np.int64], start: float) -> NDArray[np.uint8]:
        rows, width = calm.shape
        across = -(-width // 4)
        out = self._card.buffer(rows * across * 4)
        self._run(
            "find_lines",
            {14: out, 20: self._card.filled(calm), 21: self._card.filled(lines.astype(np.int32))},
            *_groups(across, rows), 1, width=width, rows=rows, count=lines.shape[0],
            step=lines.shape[1], cap=CAP, start=start,
        )
        found = self._card.read(out, np.uint8, rows * across * 4).reshape(rows, -1)[:, :width]
        out.destroy()
        return found


def _between(middles: Numbers, places: NDArray[np.int64], stride: int) -> NDArray[Any]:
    out = np.zeros(len(places), _BETWEEN)
    first = np.searchsorted(middles[1:-1], places) if len(middles) > 2 else np.zeros_like(places)
    second = np.minimum(first + 1, len(middles) - 1)
    apart = middles[second] - middles[first]
    out["first"], out["second"] = first * stride, second * stride
    out["along"] = np.divide(
        places - middles[first], apart, out=np.zeros(len(places)), where=apart > 0
    )
    return out


def _padded(values: NDArray[np.uint8]) -> NDArray[np.uint8]:
    flat = values.ravel()
    return np.pad(flat, (0, -len(flat) % 4))
