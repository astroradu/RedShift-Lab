from typing import Any

import numpy as np
from numpy.typing import NDArray

type Numbers = NDArray[np.float64]


def field_of(wcs: dict[str, Any], corner: tuple[int, int], width: int, height: int) -> tuple[float, float, float]:
    x = corner[0] + np.array([width / 2, 0, width, 0, width])
    y = corner[1] + np.array([height / 2, 0, 0, height, height])
    ra, dec = to_sky(wcs, x, y)
    a, d = np.radians(ra), np.radians(dec)
    cos = np.sin(d) * np.sin(d[0]) + np.cos(d) * np.cos(d[0]) * np.cos(a - a[0])
    return float(ra[0]), float(dec[0]), float(np.degrees(np.arccos(np.clip(cos, -1, 1))).max())


def to_sky(wcs: dict[str, Any], x: Numbers, y: Numbers) -> tuple[Numbers, Numbers]:
    a, b, c, d = wcs["matrix"]
    u, v = x - wcs["reference"][0], y - wcs["reference"][1]
    xi, eta = np.radians(a * u + b * v), np.radians(c * u + d * v)
    ra0, dec0 = np.radians(wcs["sky"])
    depth = np.cos(dec0) - eta * np.sin(dec0)
    ra = ra0 + np.arctan2(xi, depth)
    dec = np.arctan2(np.sin(dec0) + eta * np.cos(dec0), np.hypot(xi, depth))
    return np.degrees(ra) % 360, np.degrees(dec)


def to_image(wcs: dict[str, Any], ra: Numbers, dec: Numbers) -> Numbers:
    ra0, dec0 = np.radians(wcs["sky"])
    away, dec = np.radians(ra) - ra0, np.radians(dec)
    depth = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(away)
    depth = np.where(depth > 0.02, depth, np.nan)
    xi = np.degrees(np.cos(dec) * np.sin(away) / depth)
    eta = np.degrees((np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(away)) / depth)
    a, b, c, d = wcs["matrix"]
    area = a * d - b * c
    u0, v0 = (d * xi - b * eta) / area, (a * eta - c * xi) / area
    u, v = u0, v0
    for _ in range(6):
        u, v = u0 - _bent(wcs["a"], u, v), v0 - _bent(wcs["b"], u, v)
    return np.stack([u + wcs["reference"][0], v + wcs["reference"][1]], 1)


def moved(stars: Numbers, years: float) -> tuple[Numbers, Numbers]:
    ra, dec, along, up = stars[:, :4].T
    return ra + along * years / 3.6e6 / np.cos(np.radians(dec)), dec + up * years / 3.6e6


def _bent(terms: Any, u: Numbers, v: Numbers) -> Numbers:
    out = np.zeros_like(u)
    for i, j, value in terms:
        out = out + value * u**i * v**j
    return out
