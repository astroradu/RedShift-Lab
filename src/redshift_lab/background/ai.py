import numpy as np
from numpy.typing import NDArray

from redshift_lab.graxpert import models
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.jobs import Job
from redshift_lab.masking.make import blur

_SIDE, _EDGE = 240, 8
_UNIT = 0.04
_SOFTER = 3.0
_SOFTEST = 20.0


def find() -> models.Model:
    return models.find("bge-ai-models", "background extraction with AI", 1)


def surface(pixels: Pixels, missing: NDArray[np.bool_] | None, smoothness: float, job: Job) -> Pixels:
    model = find()
    job.log(f"Finding the sky with the AI model {model.version}")
    if missing is not None:
        sky = np.array([np.median(plane[~missing][::7]) for plane in pixels], np.float32)
        pixels = np.where(missing, sky[:, None, None], pixels)
    small = np.pad(resized(pixels, _SIDE, _SIDE), ((0, 0), (_EDGE, _EDGE), (_EDGE, _EDGE)), "edge")
    middle = np.median(small, axis=(1, 2), keepdims=True)
    spread = np.median(np.abs(small - middle), axis=(1, 2), keepdims=True) / np.float32(_UNIT)
    if not spread.all():
        raise ValueError("Most of a channel has one and the same value, so the AI can't find its sky")
    seen = np.clip((small - middle) / spread, -1, 1)
    square = np.broadcast_to(seen, (3, *seen.shape[1:])).transpose(1, 2, 0)[None].astype(np.float32)
    found = models.session(model.path, False).run(None, {"gen_input_image": square})[0][0]
    maps = found.transpose(2, 0, 1)[: len(pixels)] * spread + middle
    maps = np.stack([blur(plane.astype(np.float32), _SOFTEST * max(smoothness, 0)) for plane in maps])
    maps = np.stack([blur(plane, _SOFTER) for plane in maps[:, _EDGE:-_EDGE, _EDGE:-_EDGE]])
    return resized(maps, *pixels.shape[1:])


def resized(planes: Pixels, height: int, width: int) -> Pixels:
    (y, down), (x, right) = (_places(old, new) for old, new in zip(planes.shape[1:], (height, width), strict=True))
    out: Pixels = np.empty((len(planes), height, width), np.float32)

    def work(y0: int, y1: int) -> None:
        share = down[y0:y1, None]
        for plane, to in zip(planes, out, strict=True):
            rows = plane[y[y0:y1]] * (1 - share) + plane[y[y0:y1] + 1] * share
            to[y0:y1] = rows[:, x] * (1 - right) + rows[:, x + 1] * right

    for_rows(height, work)
    return out


def _places(old: int, new: int) -> tuple[NDArray[np.int64], Pixels]:
    at = np.clip((np.arange(new) + 0.5) * old / new - 0.5, 0, old - 1)
    before = np.minimum(at.astype(np.int64), old - 2)
    return before, (at - before).astype(np.float32)
