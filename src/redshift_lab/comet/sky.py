import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from pydantic import BaseModel

from redshift_lab.astrometry import solver
from redshift_lab.comet.files import Sky
from redshift_lab.imaging.redshift import (
    read_redshift,
    read_redshift_header,
    update_metadata,
)
from redshift_lab.integration.results import CalibratedLight, calibrated_in
from redshift_lab.jobs import Job
from redshift_lab.registration.files import Sources
from redshift_lab.registration.stars import grey_of
from redshift_lab.starcolour.sky import to_image

_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
_TIMEOUT = 45
_AGENT = "astro-image-tool/1.0"
_GIVE_UP = 4
_STRAIGHT = 3 * 3600
_AU_KM = 149_597_870.7


class KnownComet(BaseModel):
    name: str
    magnitude: float | None
    distance: float
    distance_km: float
    speed: float
    places: dict[str, tuple[float, float]]


def solve_lights(folder: Path, job: Job, sources: Sources = None) -> int:
    if not solver.catalogue_installed():
        job.log("The star catalogue isn't installed, so the lights aren't plate solved")
        return 0
    lights = [i for i in calibrated_in(folder, sources=sources) if not i.frame.error]
    near: solver.Place | None = None
    solved = 0
    for n, light in enumerate(lights):
        job.check()
        if near is None and n >= _GIVE_UP:
            job.log("The first lights can't be plate solved, so the others aren't tried")
            break
        path = Path(light.frame.path)
        try:
            raw = read_redshift(path).raw
            grey, shift = grey_of(raw)
            place = solver.place_of(np.ascontiguousarray(grey), raw.year, near)
        except (OSError, ValueError) as err:
            job.log(f"{light.frame.name}: {err}")
            continue
        if place is None:
            sky = Sky(problem="No match in the sky")
            job.log(f"{light.frame.name}: no match in the sky")
        else:
            near = place
            solved += 1
            x, y = place.wcs.reference
            wcs = place.wcs._replace(reference=(x + shift, y + shift))
            sky = Sky(wcs=wcs._asdict(), ra=place.ra, dec=place.dec, scale=place.scale, rotation=place.rotation)
        update_metadata(path, path, sky=sky.model_dump())
        job.progress((n + 1) / len(lights))
    job.log(f"{solved} of {len(lights)} lights plate solved")
    job.progress(1)
    return solved


def known_comets(folder: Path, sources: Sources = None) -> list[KnownComet]:
    lights = [(i, t) for i in calibrated_in(folder, sources=sources) if i.sky and i.sky.wcs and (t := _utc(i))]
    if not lights:
        raise ValueError("No light is plate solved and says when it was taken, so its place in the sky isn't known")
    lights.sort(key=lambda i: i[1])
    first, last = lights[0], lights[-1]
    whole = (last[1] - first[1]).total_seconds()
    asked = [first, last] if whole > _STRAIGHT else [first]
    if whole > 8 * _STRAIGHT:
        asked.insert(1, lights[len(lights) // 2])
    found: dict[str, KnownComet] = {}
    for light, time in asked:
        for body in _ask(light, time):
            comet = _comet(body)
            if comet is None:
                continue
            kept = found.setdefault(comet.name, comet)
            ends = [(light, time)] if len(asked) > 1 else [first, last]
            for other, when in ends:
                place = _place(body, other, (when - time).total_seconds())
                if place:
                    kept.places[other.frame.path] = place
    seen = [c for c in found.values() if c.places]
    return sorted(seen, key=lambda c: c.magnitude if c.magnitude is not None else 99.0)


def _utc(light: CalibratedLight) -> datetime | None:
    headers = {str(name): value for name, value, _ in read_redshift_header(Path(light.frame.path))[0]["metadata"]["headers"]}
    try:
        taken = datetime.fromisoformat(str(headers.get("DATE-OBS", "")).strip()[:26])
    except ValueError:
        return None
    taken = taken.replace(tzinfo=UTC) if taken.tzinfo is None else taken.astimezone(UTC)
    return taken + timedelta(seconds=(light.frame.exposure or 0) / 2)


def _ask(light: CalibratedLight, time: datetime) -> list[dict[str, Any]]:
    sky = light.sky
    assert sky and sky.ra is not None and sky.dec is not None and sky.scale
    radius = min(np.hypot(light.frame.width, light.frame.height) / 2 * sky.scale / 3600 * 1.05, 10)
    question = {
        "-ep": f"{time.timestamp() / 86400 + 2440587.5:.5f}",
        "-ra": f"{sky.ra:.4f}", "-dec": f"{sky.dec:.4f}", "-rd": f"{radius:.3f}",
        "-mime": "json", "-output": "all", "-loc": "500", "-objFilter": "001", "-from": "astro-image-tool",
    }
    request = Request(f"{_URL}?{urlencode(question)}", headers={"User-Agent": _AGENT})
    try:
        with urlopen(request, timeout=_TIMEOUT) as answer:
            text = answer.read().decode(errors="replace").strip()
    except (URLError, TimeoutError, ConnectionError) as err:
        reason = getattr(err, "reason", None) or err
        raise ValueError(f"The list of known comets can't be reached ({reason}). Try again later.") from err
    try:
        found = json.loads(text) if text else []
    except ValueError:
        return []
    return [body for body in found if isinstance(body, dict)] if isinstance(found, list) else []


def _comet(body: dict[str, Any]) -> KnownComet | None:
    try:
        distance = float(body["dg (ua)"])
        speed = float(np.hypot(float(body["dRA (arcsec/h)"]), float(body["dDEC (arcsec/h)"])))
        magnitude = float(body["VMag (mag)"])
        name = str(body["Name"])
    except (KeyError, TypeError, ValueError):
        return None
    return KnownComet(
        name=name, magnitude=magnitude if 0 < magnitude < 40 else None, distance=distance,
        distance_km=distance * _AU_KM, speed=speed, places={},
    )


def _place(body: dict[str, Any], light: CalibratedLight, later: float) -> tuple[float, float] | None:
    assert light.sky and light.sky.wcs
    ra, dec = _degrees(body["RA (hms)"]) * 15, _degrees(body["DEC (dms)"])
    ra += float(body["dRA (arcsec/h)"]) * later / 3600 / 3600 / np.cos(np.radians(dec))
    dec += float(body["dDEC (arcsec/h)"]) * later / 3600 / 3600
    x, y = to_image(light.sky.wcs, np.array([ra]), np.array([dec]))[0].tolist()
    return (x, y) if 0 <= x < light.frame.width and 0 <= y < light.frame.height else None


def _degrees(text: str) -> float:
    parts = [float(p) for p in str(text).replace("+", "").replace("-", "").split()]
    value = sum(p / 60**i for i, p in enumerate(parts))
    return -value if str(text).strip().startswith("-") else value
