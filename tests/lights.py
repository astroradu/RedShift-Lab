from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from test_mosaic import mosaic_of

from redshift_lab.imaging.mosaic import Pattern
from redshift_lab.imaging.readers import Header, Raw
from redshift_lab.imaging.redshift import Project, write_redshift

type Points = NDArray[np.float64]

SIZE = (500, 640)
_sky = np.random.default_rng(7)
SKY = _sky.uniform(-150, 800, (420, 2))
LIGHT = 10 ** _sky.uniform(-2, -0.4, 420)


def picture(
    moved: Points, seed: int, stars: bool = True, noise: float = 5e-4
) -> NDArray[np.float32]:
    y, x = np.mgrid[: SIZE[0], : SIZE[1]] + 0.5
    out = 0.001 + noise * np.random.default_rng(seed).standard_normal(SIZE)
    for (sx, sy), peak in zip(moved, LIGHT, strict=True):
        if stars and -9 < sx < SIZE[1] + 9 and -9 < sy < SIZE[0] + 9:
            rows, columns = (
                np.s_[max(int(sy) - 12, 0) : int(sy) + 13],
                np.s_[max(int(sx) - 12, 0) : int(sx) + 13],
            )
            r = (x[rows, columns] - sx) ** 2 + (y[rows, columns] - sy) ** 2
            out[rows, columns] += peak * np.exp(-r / (2 * 1.1**2))
    return out.astype(np.float32)


TINTS = np.array([0.5, 1.0, 0.8], np.float32)


def colours(moved: Points, seed: int, noise: float = 5e-4) -> NDArray[np.float32]:
    clean = picture(moved, seed, noise=0) * TINTS[:, None, None]
    random = np.random.default_rng(seed).standard_normal(clean.shape)
    return (clean + noise * random).astype(np.float32)


def moved_by(degrees: float, dx: float, dy: float) -> Points:
    a, middle = np.radians(degrees), np.array([320, 250])
    return (
        (SKY - middle) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        + middle
        + (dx, dy)
    )


def save(
    folder: Path, name: str, pixels: NDArray[np.float32], pattern: Pattern | None = None, **entry: Any
) -> Path:
    path = folder / f"{name}_cal.redshift"
    calibration = {"source": f"/{name}.fits", "filter": "H", **entry}
    headers: tuple[Header, ...] = (("IMAGETYP", "LIGHT", ""), ("FILTER", "H", ""))
    if pattern:
        headers = (("IMAGETYP", "LIGHT", ""), ("BAYERPAT", pattern, ""))
        calibration["filter"] = None
        pixels = mosaic_of(pixels, pattern)
    raw = Raw(pixels[None], (0.0, 1.0), headers=headers)
    write_redshift(path, Project(raw, calibration=calibration))
    return path
