import numpy as np
from numpy.typing import NDArray

from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.measure.kernels import smooth

_LAYERS = 5
_NOISE = 3.0


def calmed(pixels: Pixels, missing: NDArray[np.bool_] | None, amount: float) -> Pixels:
    red, green, blue = pixels
    rest: Pixels = green - (red + blue) / 2
    if missing is not None:
        rest[missing] = np.median(rest[~missing][::7])
    gone = np.zeros_like(rest)
    for j in range(_LAYERS):
        if 2 ** (j + 1) >= min(rest.shape):
            break
        wide: Pixels = np.empty_like(rest)
        for_rows(len(rest), lambda a, b, s=rest, d=wide, g=2**j: smooth(s, d, g, a, b))
        layer = rest - wide
        noise = 1.4826 * float(np.median(np.abs(layer[::3, ::3])))
        if noise:
            limit = np.float32((_NOISE * noise) ** 2)

            def work(a: int, b: int, layer: Pixels = layer, limit: np.float32 = limit) -> None:
                part = layer[a:b]
                gone[a:b] += part * np.minimum(limit / np.maximum(part * part, limit), 1)

            for_rows(len(rest), work)
        rest = wide
    gone *= np.float32(amount)
    out: Pixels = np.stack([red + gone / 3, green - gone * 2 / 3, blue + gone / 3])
    if missing is not None:
        out[:, missing] = 0
    return out
