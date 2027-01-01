import numpy as np

from redshift_lab.imaging.image import to_unit
from redshift_lab.imaging.readers import Raw
from redshift_lab.integration.names import Kind

_BANDS, _BAND_ROWS = 8, 96
_STARS = 6.0
_FLAT_ABOVE = 0.1


def guess_kind(raw: Raw) -> Kind:
    height = raw.planes.shape[1]
    starts = np.linspace(0, max(height - _BAND_ROWS, 0), _BANDS).astype(int)
    rows = np.unique(np.concatenate([np.arange(y, min(y + _BAND_ROWS, height)) for y in starts]))
    pixels = to_unit(raw._replace(planes=raw.planes[:1, rows]))[0]

    h, w = (n // 3 for n in pixels.shape)
    blocks = pixels[: 3 * h, : 3 * w].reshape(h, 3, w, 3).swapaxes(1, 2).reshape(-1, 9)
    values = np.median(blocks, axis=1)
    median = float(np.median(values))
    deviation = 1.4826 * float(np.median(np.abs(values - median)))
    if np.percentile(values, 99.9) - median > _STARS * deviation:
        return "light"
    return "flat" if median > _FLAT_ABOVE else "dark"
