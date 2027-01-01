from typing import Any

import numpy as np

from redshift_lab.registration.transform import Points

type Wcs = dict[str, Any]


def axes_of(ra: float, dec: float) -> Points:
    a, d = np.radians([ra, dec])
    return np.array(
        [
            [-np.sin(a), np.cos(a), 0],
            [-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)],
            [np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)],
        ]
    )


def to_sky(wcs: Wcs, places: Points) -> Points:
    away = places - np.array(wcs["reference"])
    u, v = away.T
    bent = [sum((f * u**i * v**j for i, j, f in wcs[k]), np.zeros(len(u))) for k in ("a", "b")]
    flat = np.radians((away + np.stack(bent, 1)) @ np.reshape(wcs["matrix"], (2, 2)).T)
    out: Points = np.column_stack([flat, np.ones(len(flat))]) @ axes_of(*wcs["sky"])
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def from_sky(wcs: Wcs, sky: Points) -> Points:
    x, y, depth = axes_of(*wcs["sky"]) @ sky.T
    depth = np.where(depth > 0.05, depth, np.nan)
    flat = np.degrees(np.stack([x / depth, y / depth], 1))
    out: Points = flat @ np.linalg.inv(np.reshape(wcs["matrix"], (2, 2))).T + wcs["reference"]
    return out


def flat_map(like: Wcs, middle: Points) -> Wcs:
    x, y, z = middle / np.linalg.norm(middle)
    ra, dec = float(np.degrees(np.arctan2(y, x))) % 360, float(np.degrees(np.arcsin(z)))
    a, b, c, d = like["matrix"]
    size = abs(a * d - b * c) ** 0.5
    mirrored = a * d - b * c < 0
    turn = np.arctan2(c + b, a - d) if mirrored else np.arctan2(c - b, a + d)
    cos, sin = size * float(np.cos(turn)), size * float(np.sin(turn))
    matrix = (cos, sin, sin, -cos) if mirrored else (cos, -sin, sin, cos)
    return {"reference": (0.0, 0.0), "sky": (ra, dec), "matrix": matrix, "a": [], "b": []}
