import re
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import asterion
import numpy as np

from redshift_lab.astrometry.names import NamedStar, SolvedStars, name_stars
from redshift_lab.core.paths import app_data_dir
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.jobs import Job

_CATALOGUE = "gaia-500"
_TIMEOUT = 30.0
_MAIN_OBJECTS = re.compile(r"(M|NGC|IC|Sh ?2|Barnard|B|vdB|RCW|Abell) ?-?\d")

type Term = tuple[int, int, float]


class Wcs(NamedTuple):
    reference: tuple[float, float]
    sky: tuple[float, float]
    matrix: tuple[float, float, float, float]
    a: list[Term]
    b: list[Term]


class SkyObject(NamedTuple):
    x: float
    y: float
    name: str


class Solution(NamedTuple):
    wcs: Wcs
    stars: list[NamedStar]
    objects: list[SkyObject]

    def moved(self, dx: float, dy: float) -> "Solution":
        x, y = self.wcs.reference
        return Solution(
            self.wcs._replace(reference=(x + dx, y + dy)),
            [s._replace(x=s.x + dx, y=s.y + dy) for s in self.stars],
            [o._replace(x=o.x + dx, y=o.y + dy) for o in self.objects],
        )


def _directory() -> Path:
    path = app_data_dir() / "catalogues"
    path.mkdir(exist_ok=True)
    return path


def catalogue_installed() -> bool:
    return any(c.name == _CATALOGUE and c.installed for c in asterion.catalogs(_directory()))


def install_catalogue(job: Job) -> None:
    cancellation = asterion.Cancellation()
    job.on_cancel(cancellation.cancel)

    def report(p: asterion.Progress) -> None:
        if p.event == "step" and p.step:
            job.log(p.step)
        elif p.message:
            job.log(p.message)
        if p.fraction is not None:
            job.progress(p.fraction)

    asterion.install_catalog(_CATALOGUE, _directory(), progress=report, cancellation=cancellation)
    job.log("Catalogue ready")


@cache
def _solver() -> asterion.Solver:
    return asterion.Solver(_directory())


def solve(image: Image, job: Job) -> Solution:
    channels, height, width = image.shape
    grey = image.grey()
    job.log(f"{width} × {height} px, {'mono' if channels == 1 else 'colour'}")
    job.log(f"Date {image.year:.2f}, from the file" if image.year else "No date in the file, not needed")
    job.log(f"Blind search with Asterion {asterion.version()} and Gaia DR3")

    cancellation = asterion.Cancellation()
    job.on_cancel(cancellation.cancel)
    r: Any = _solver().solve(
        grey, epoch=image.year, timeout=_TIMEOUT, cancellation=cancellation
    )
    job.log(f"Detected {r.stars} stars in {r.detect_ms:.0f} ms")
    if not r.solved:
        raise ValueError(
            "No match found in the sky. The image may have too few stars, trailed stars, "
            "or a field smaller than about 0.2°."
        )
    job.log(f"Matched {r.matched_stars} stars in {r.solve_ms:.0f} ms, average error {r.rms:.3f}″")
    job.log(f"Centre RA {r.ra:.4f}°, Dec {r.dec:+.4f}°")
    job.log(
        f"Field {r.field_width:.2f}° × {r.field_height:.2f}°, {r.scale:.3f}″/px, "
        f"rotation {r.rotation:.1f}°{', mirrored' if r.flipped else ''}"
    )

    matches = [m for m in r.matches if m.catalog_mag is not None]
    solved = SolvedStars(
        np.array([(m.x, m.y) for m in matches], np.float64).reshape(-1, 2),
        np.array([m.catalog_mag for m in matches], np.float64),
    )

    def to_pixel(ra: float, dec: float) -> tuple[float, float]:
        try:
            x, y = r.sky_to_pixel(ra, dec)
            return float(x), float(y)
        except asterion.AsterionError:
            return -1.0, -1.0

    field_radius = float(np.hypot(r.field_width, r.field_height)) / 2 * 1.05
    stars = name_stars(grey, solved, (r.ra, r.dec), field_radius, r.scale, to_pixel)
    objects = [
        SkyObject(o.x + 0.5, o.y + 0.5, _object_name(o))
        for o in r.objects
        if 0 <= o.x < width and 0 <= o.y < height
        and (o.common_name or _MAIN_OBJECTS.match(o.name))
    ]
    job.log(f"Named stars: {len(stars)}, deep-sky objects: {len(objects)}")
    job.progress(1)
    return Solution(
        _wcs(r.wcs), [NamedStar(s.x + 0.5, s.y + 0.5, s.name) for s in stars], objects
    )


class Place(NamedTuple):
    wcs: Wcs
    ra: float
    dec: float
    scale: float
    rotation: float


def place_of(grey: Pixels, year: float | None, near: Place | None = None) -> Place | None:
    hints: dict[str, float] = {}
    if near:
        hints = {"ra": near.ra, "dec": near.dec, "radius": 3.0, "scale_low": near.scale * 0.97, "scale_high": near.scale * 1.03}
    r: Any = _solver().solve(grey, epoch=year, timeout=_TIMEOUT, **hints)
    if not r.solved:
        return place_of(grey, year) if near else None
    return Place(_wcs(r.wcs), r.ra, r.dec, r.scale, r.rotation)


def _object_name(o: asterion.DeepSkyObject) -> str:
    common = o.common_name.split(",")[0].strip()
    return f"{o.name} · {common}" if common else o.name


def _wcs(keys: dict[str, str | int | float]) -> Wcs:
    if not str(keys["CTYPE1"]).startswith("RA---TAN"):
        raise ValueError(f"Unsupported projection: {keys['CTYPE1']}")

    def number(key: str) -> float:
        return float(keys[key])

    def terms(axis: str) -> list[Term]:
        found = (re.fullmatch(rf"{axis}_(\d+)_(\d+)", key) for key in keys)
        return [(int(m[1]), int(m[2]), number(m[0])) for m in found if m]

    return Wcs(
        reference=(number("CRPIX1") - 0.5, number("CRPIX2") - 0.5),
        sky=(number("CRVAL1"), number("CRVAL2")),
        matrix=(number("CD1_1"), number("CD1_2"), number("CD2_1"), number("CD2_2")),
        a=terms("A"),
        b=terms("B"),
    )
