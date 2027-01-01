import csv
import json
import re
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import NamedTuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from redshift_lab.core.paths import app_data_dir
from redshift_lab.jobs import Job
from redshift_lab.starcolour.bands import SPECTRUM

type Numbers = NDArray[np.float64]

URL = "https://dc.g-vo.org/tap/sync"
_TIMEOUT = 90
_AGENT = "astro-image-tool/1.0"
_MOST = 60_000
_FAINTEST = 20.5
_SAMPLE = 0.12
_CELL = 0.45
_SPECTRA, _CLEAREST = 3000, 16.5
_PAUSE = 30 * 60
_SPECTRA_RADIUS = 0.5


class Release(NamedTuple):
    name: str
    table: str
    epoch: float


DR4 = Release("DR4", "gaia.dr4lite", 2017.5)
DR3 = Release("DR3", "gaia.dr3lite", 2016.0)

_busy_until = 0.0


class TooSlowError(Exception):
    pass


class BusyError(ValueError):
    def __init__(self) -> None:
        super().__init__("Gaia's data centre is too busy now. Try again later.")


class Field(NamedTuple):
    stars: Numbers
    colours: Numbers
    spectra: Numbers
    epoch: float


def around(ra: float, dec: float, radius: float, wanted: int, job: Job) -> Field:
    ra, dec, radius = round(ra, 2), round(dec, 2), float(np.ceil(radius * 20 + 0.3) / 20)
    stars, release = _of_one_release(ra, dec, radius, wanted, job)
    try:
        rows = _spectra(ra, dec, ask=True)
    except TooSlowError as err:
        raise BusyError from err
    rows = rows[np.isfinite(rows).all(1)]
    job.log(f"{len(rows)} spectra")
    return Field(stars, rows[:, 0], rows[:, 1:], release.epoch)


def is_known(ra: float, dec: float) -> bool:
    ra, dec = round(ra, 2), round(dec, 2)
    try:
        _spectra(ra, dec, ask=False)
    except TooSlowError:
        return False
    for release in (DR4, DR3):
        try:
            _stars(ra, dec, _SAMPLE, _FAINTEST, release, ask=False)
        except (BusyError, TooSlowError):
            continue
        return True
    return False


def _spectra(ra: float, dec: float, ask: bool) -> Numbers:
    return _table(
        f"SELECT TOP {_SPECTRA} phot_bp_mean_mag - phot_rp_mean_mag AS colour, flux FROM gdr3spec.withpos "
        f"WHERE DISTANCE(ra, dec, {ra}, {dec}) < {_SPECTRA_RADIUS} AND phot_g_mean_mag < {_CLEAREST}",
        1 + len(SPECTRUM),
        ask,
    )


def _of_one_release(ra: float, dec: float, radius: float, wanted: int, job: Job) -> tuple[Numbers, Release]:
    global _busy_until
    for release in (DR4, DR3):
        try:
            return _field(ra, dec, radius, wanted, job, release, ask=False), release
        except BusyError:
            job.check()
    job.log("Asking Gaia for the stars of this field. This is only needed once.")
    if monotonic() >= _busy_until:
        try:
            return _field(ra, dec, radius, wanted, job, DR4, ask=True), DR4
        except BusyError:
            job.check()
            _busy_until = monotonic() + _PAUSE
    job.log("Gaia DR4 doesn't answer now, so DR3 is used")
    return _field(ra, dec, radius, wanted, job, DR3, ask=True), DR3


def _field(ra: float, dec: float, radius: float, wanted: int, job: Job, release: Release, ask: bool) -> Numbers:
    middle = _stars(ra, dec, _SAMPLE, _FAINTEST, release, ask)
    job.check()
    faintest = _limit(middle[:, 4], min(wanted, _MOST) * (_SAMPLE / radius) ** 2)
    cells = cells_of(ra, dec, radius)
    parts = []
    for _, rows in job.each(lambda cell: _stars(*cell, faintest, release, ask), cells):
        parts.append(rows)
        if ask:
            if len(cells) > 1:
                job.log(f"Part {len(parts)} of {len(cells)}")
            job.progress(len(parts) / (len(cells) + 1))
    stars = np.unique(np.concatenate(parts), axis=0)
    stars = stars[np.isfinite(stars[:, [0, 1, 4, 5]]).all(1) & (_away(stars, ra, dec) < radius)]
    stars[:, 2:4] = np.nan_to_num(stars[:, 2:4])
    job.log(f"{len(stars)} stars of Gaia {release.name} down to magnitude {faintest:g}")
    return stars


def _away(stars: Numbers, ra: float, dec: float) -> Numbers:
    a, d = np.radians(stars[:, 0] - ra), np.radians(stars[:, 1])
    cos = np.sin(d) * np.sin(np.radians(dec)) + np.cos(d) * np.cos(np.radians(dec)) * np.cos(a)
    return np.asarray(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def cells_of(ra: float, dec: float, radius: float, cell: float = _CELL) -> list[tuple[float, float, float]]:
    if radius <= 1.5 * cell:
        return [(ra, dec, radius)]
    step = cell * 2**0.5
    count = int(np.ceil(radius / step - 0.5))
    out = []
    for j in range(-count, count + 1):
        row = dec + j * step
        if abs(row) >= 90:
            continue
        wide = step / np.cos(np.radians(min(abs(row) + step / 2, 89)))
        across = int(np.ceil(radius / step - 0.5))
        for i in range(-across, across + 1):
            if np.hypot(max(abs(i) - 0.5, 0), max(abs(j) - 0.5, 0)) * step < radius:
                out.append((round((ra + i * wide) % 360, 4), round(row, 4), cell))
    return out


def _limit(magnitudes: Numbers, wanted: float) -> float:
    if len(magnitudes) <= wanted:
        return _FAINTEST
    return float(np.ceil(np.sort(magnitudes)[int(wanted)] * 2) / 2)


def _stars(ra: float, dec: float, radius: float, faintest: float, release: Release = DR4, ask: bool = True) -> Numbers:
    try:
        return _table(
            f"SELECT TOP {_MOST} ra, dec, pmra, pmdec, phot_g_mean_mag, phot_bp_mean_mag - phot_rp_mean_mag AS colour "
            f"FROM {release.table} WHERE DISTANCE(ra, dec, {ra}, {dec}) < {radius} AND phot_g_mean_mag < {faintest}",
            6,
            ask,
        )
    except TooSlowError as err:
        if radius < _SAMPLE:
            raise BusyError from err
    return np.concatenate([_stars(*part, faintest, release, ask) for part in cells_of(ra, dec, radius, radius / 2)])


def _table(query: str, columns: int, ask: bool = True) -> Numbers:
    path = _directory() / f"{sha256(f'{URL} {query}'.encode()).hexdigest()[:32]}.npy"
    if path.exists():
        found: Numbers = np.load(path)
        return found.astype(np.float64)
    if not ask:
        raise TooSlowError
    rows = numbers_in(_ask(query).splitlines(), columns)
    temporary = path.with_name(f"{uuid4().hex}.npy")
    np.save(temporary, rows)
    temporary.replace(path)
    return rows


def _directory() -> Path:
    path = app_data_dir() / "gaia"
    path.mkdir(exist_ok=True)
    return path


def _ask(query: str) -> str:
    form = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": _MOST, "QUERY": query}
    request = Request(URL, urlencode(form).encode(), {"User-Agent": _AGENT})
    try:
        with urlopen(request, timeout=_TIMEOUT) as answer:
            return str(answer.read().decode())
    except HTTPError as err:
        if "timed out" in err.read().decode(errors="replace"):
            raise TooSlowError from err
        if err.code >= 500:
            raise BusyError from err
        raise ValueError(f"Gaia's data centre can't answer now ({err.code}). Try again later.") from err
    except TimeoutError as err:
        raise BusyError from err
    except (URLError, ConnectionError) as err:
        reason = getattr(err, "reason", None) or err
        raise ValueError(
            f"Gaia's star data can't be reached ({reason}). Check the internet connection, or try again later."
        ) from err


def numbers_in(lines: Iterable[str], columns: int) -> Numbers:
    lines = list(lines)
    start = next((i for i, line in enumerate(lines) if re.match(r"[a-z_]+(,[a-z_]+)+$", line)), None)
    if start is None:
        raise ValueError("Gaia's star data can't be read: the data centre gave an unexpected answer")
    rows = []
    for row in csv.reader(lines[start + 1 :]):
        values: list[float] = []
        for cell in row:
            if cell.startswith("["):
                values += [np.nan if v is None else v for v in json.loads(cell.replace("NaN", "null").replace("nan", "null"))]
            else:
                values.append(float(cell) if cell not in ("", "None") else np.nan)
        if len(values) == columns:
            rows.append(values)
    return np.array(rows, np.float64).reshape(-1, columns)
