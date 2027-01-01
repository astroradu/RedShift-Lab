import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine.line import missing_in
from redshift_lab.graxpert import models
from redshift_lab.graxpert.models import AT_ONCE
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.previews import Area
from redshift_lab.jobs import Job

_OLDEST = 2
_TILE, _STEP = 256, 128
_AROUND = (_TILE - _STEP) // 2
_UNIT = 0.04
_BRIGHTEST = 10.0


def find() -> models.Model:
    return models.find("denoise-ai-models", "denoising", _OLDEST)


def removed(image: Image, job: Job, area: Area | None = None) -> Pixels:
    model = find()
    pixels = image.levels[0]
    channels, height, width = pixels.shape
    x, y, w, h = area or (0, 0, width, height)
    missing = missing_in(list(pixels))
    middle, spread = _scale(pixels, missing)
    job.log(f"Loading the AI model {model.version}")
    run = models.session(model.path, True).run
    job.log("Removing the noise with AI")
    corners = [
        (top, left)
        for top in range(y // _STEP * _STEP, y + h, _STEP)
        for left in range(x // _STEP * _STEP, x + w, _STEP)
    ]
    out: Pixels = np.zeros((channels, h, w), np.float32)
    for n in range(0, len(corners), AT_ONCE):
        job.check()
        some = corners[n : n + AT_ONCE]
        tiles = np.zeros((AT_ONCE, _TILE, _TILE, 3), np.float32)
        for tile, (top, left) in zip(tiles, some, strict=False):
            rows, columns = _mirrored(top, height), _mirrored(left, width)
            seen = pixels[:, rows[:, None], columns]
            if missing is not None:
                seen = np.where(missing[rows[:, None], columns], middle, seen)
            tile[:] = ((seen - middle) / spread).transpose(1, 2, 0)
        with models.running:
            cleaned = run(None, {"gen_input_image": np.clip(tiles, -_BRIGHTEST, _BRIGHTEST)})[0]
        gone = np.where(tiles < _BRIGHTEST, tiles - cleaned, 0)
        for tile, (top, left) in zip(gone, some, strict=False):
            y0, y1 = max(top, y), min(top + _STEP, y + h)
            x0, x1 = max(left, x), min(left + _STEP, x + w)
            inside = tile[y0 - top + _AROUND : y1 - top + _AROUND, x0 - left + _AROUND : x1 - left + _AROUND]
            out[:, y0 - y : y1 - y, x0 - x : x1 - x] = inside.transpose(2, 0, 1)[:channels] * spread
        job.progress(min((n + AT_ONCE) / len(corners), 1))
    if missing is not None:
        out[:, missing[y : y + h, x : x + w]] = 0
    return out


def _scale(pixels: Pixels, missing: NDArray[np.bool_] | None) -> tuple[Pixels, Pixels]:
    some = pixels[:, ::4, ::4].reshape(len(pixels), -1)
    if missing is not None:
        some = some[:, ~missing[::4, ::4].ravel()]
    middle = np.median(some, axis=1, keepdims=True)
    spread = np.median(np.abs(some - middle), axis=1, keepdims=True)
    if not spread.all():
        raise ValueError("Most of a channel has one and the same value, so the AI can't judge its noise")
    unit: Pixels = (spread[..., None] / _UNIT).astype(np.float32)
    return middle[..., None], unit


def _mirrored(start: int, side: int) -> NDArray[np.int64]:
    at = np.abs(np.arange(start - _AROUND, start - _AROUND + _TILE)) % (2 * side - 2)
    out: NDArray[np.int64] = np.minimum(at, 2 * side - 2 - at)
    return out
