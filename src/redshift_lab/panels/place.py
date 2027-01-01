from collections.abc import Callable
from itertools import combinations
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.jobs import Job
from redshift_lab.panels.sky import Wcs, flat_map, from_sky, to_sky
from redshift_lab.registration.align import Stars
from redshift_lab.registration.match import find_similarity, nearest_pairs
from redshift_lab.registration.transform import Points, Transform, fit

type Place = Callable[[Points], Points]

LEAST_SHARED = 8
_ORDER = 3
_ROUNDS = (12.0, 6.0, 3.0, 2.0, 1.5)
_BRIGHT = 800
_SOLVED, _MATCHED = 0.5, 4.0
_GRID = 9
_OUTLIER = 4.0
_INVERSE = 5
_LARGEST = 600_000_000
_WHOLE, _LEFT, _RIGHT, _TOP, _BOTTOM = (0, 0, 1, 1), (0, 0, 0.3, 1), (0.7, 0, 1, 1), (0, 0, 1, 0.3), (0, 0.7, 1, 1)
_FIRST = ((_LEFT, _RIGHT), (_RIGHT, _LEFT), (_TOP, _BOTTOM), (_BOTTOM, _TOP), (_WHOLE, _WHOLE))
_ENDS = (_LEFT, _RIGHT, _TOP, _BOTTOM)
_PARTS = (*_FIRST, *((a, b) for a in _ENDS for b in _ENDS if (a, b) not in _FIRST))


class Located(NamedTuple):
    transform: Transform
    x: int
    y: int
    width: int
    height: int
    size: tuple[int, int]


class Placed(NamedTuple):
    panels: list[Located]
    width: int
    height: int
    wcs: Wcs | None
    links: dict[tuple[int, int], int]
    error: float


def place(names: list[str], stars: list[Stars], solved: list[Wcs | None], reference: int, job: Job) -> Placed:
    known = [w for w in solved if w]
    wcs: Wcs | None = None
    if len(known) == len(stars):
        middles = [to_sky(w, np.array([[s.width, s.height]]) / 2)[0] for w, s in zip(known, stars, strict=True)]
        if min(float(a @ b) for a in middles for b in middles) < 0.5:
            raise ValueError("The panels are too far apart in the sky for one flat image")
        wcs = flat_map(known[reference], np.sum(middles, axis=0))
        first = [_through_sky(w, wcs) for w in known]
        loose = _SOLVED
    else:
        job.log("Not every panel is solved: looking for the stars they share")
        first = _by_patterns(names, stars, reference, job)
        loose = _MATCHED
    places, links, error = _together(names, stars, first, reference, loose, job)
    corners = [f(_edge(s)) for f, s in zip(places, stars, strict=True)]
    low = np.floor(np.min([c.min(axis=0) for c in corners], axis=0))
    width, height = (int(v) for v in np.ceil(np.max([c.max(axis=0) for c in corners], axis=0) - low))
    if width * height > _LARGEST:
        raise ValueError(f"The mosaic would be {width} × {height} px, which is too large. Downsample the panels first.")
    if wcs:
        wcs = {**wcs, "reference": (float(-low[0]), float(-low[1]))}
    panels = [
        _located(f, s, c - low, low, width, height)
        for f, s, c in zip(places, stars, corners, strict=True)
    ]
    return Placed(panels, width, height, wcs, links, error)


def _through_sky(own: Wcs, shared: Wcs) -> Place:
    return lambda places: from_sky(shared, to_sky(own, places))


def _by_patterns(names: list[str], stars: list[Stars], reference: int, job: Job) -> list[Place]:
    known: dict[int, tuple[complex, complex]] = {reference: (1 + 0j, 0j)}
    for parts in _PARTS:
        tried: set[tuple[int, int]] = set()
        while new := [(i, k) for k in known for i in range(len(stars)) if i not in known and (i, k) not in tried]:
            job.check()
            i, k = new[0]
            tried.add((i, k))
            found = find_similarity(_inside(stars[i], parts[0]), _inside(stars[k], parts[1]))
            if found and 0.3 < abs(found.turn) < 3:
                turn, shift = known[k]
                known[i] = turn * found.turn, turn * found.shift + shift
        if len(known) == len(stars):
            break
    if missing := [names[i] for i in range(len(stars)) if i not in known]:
        raise ValueError(f"{', '.join(missing)}: no stars in common with the others were found. Solve every panel first.")

    def of(turn: complex, shift: complex) -> Place:
        def move(places: Points) -> Points:
            moved = turn * (places[:, 0] + 1j * places[:, 1]) + shift
            return np.stack([moved.real, moved.imag], 1)

        return move

    return [of(*known[i]) for i in range(len(stars))]


def _inside(s: Stars, part: tuple[float, float, float, float]) -> Points:
    x, y = s.places.T / [[s.width], [s.height]]
    out: Points = s.places[(x >= part[0]) & (y >= part[1]) & (x <= part[2]) & (y <= part[3])]
    return out


def _together(
    names: list[str], stars: list[Stars], first: list[Place], reference: int, loose: float, job: Job
) -> tuple[list[Place], dict[tuple[int, int], int], float]:
    count = (_ORDER + 1) * (_ORDER + 2) // 2
    bends = np.zeros((len(stars), count, 2))
    base = [f(s.places) for f, s in zip(first, stars, strict=True)]
    terms = [_terms(s.places, s) for s in stars]
    held = [_terms(_grid(s), s) for s in stars]
    links: dict[tuple[int, int], int] = {}
    error = 0.0
    for n, radius in enumerate(_ROUNDS):
        job.check()
        most = _BRIGHT if radius > 4 else None
        now = [(b + t @ c)[:most] for b, t, c in zip(base, terms, bends, strict=True)]
        size = len(stars) * count
        normal, right = np.zeros((size, size)), np.zeros((size, 2))
        for i, h in enumerate(held):
            sigma = 0.02 if i == reference and loose == _MATCHED else loose
            at = np.s_[i * count : (i + 1) * count]
            normal[at, at] += h.T @ h / sigma**2 / len(h) * 10
        links, lengths = {}, []
        for i, j in combinations(range(len(stars)), 2):
            mine, theirs = nearest_pairs(now[i], now[j], radius)
            good = np.isfinite(now[i][mine]).all(1) & np.isfinite(now[j][theirs]).all(1)
            mine, theirs = mine[good], theirs[good]
            if len(mine) < LEAST_SHARED:
                continue
            away = now[i][mine] - now[j][theirs]
            middle = np.median(away, axis=0)
            spread = 1.4826 * float(np.median(np.abs(away - middle))) + 0.02
            keep = np.hypot(*(away - middle).T) < _OUTLIER * spread
            if keep.sum() < LEAST_SHARED or spread > 0.45 * radius:
                continue
            mine, theirs, away = mine[keep], theirs[keep], away[keep]
            links[i, j] = len(mine)
            lengths.append(np.hypot(*away.T))
            noise = np.hypot(stars[i].error[mine], stars[j].error[theirs])
            weight = 1 / np.maximum(np.hypot(noise, 0.05), 1e-3)
            a, b = terms[i][mine] * weight[:, None], terms[j][theirs] * weight[:, None]
            wanted = (base[j][theirs] - base[i][mine]) * weight[:, None]
            at, to = np.s_[i * count : (i + 1) * count], np.s_[j * count : (j + 1) * count]
            normal[at, at] += a.T @ a
            normal[to, to] += b.T @ b
            normal[at, to] -= a.T @ b
            normal[to, at] -= b.T @ a
            right[at] += a.T @ wanted
            right[to] -= b.T @ wanted
        if alone := _apart(len(stars), links, reference):
            missing = ", ".join(names[i] for i in alone)
            raise ValueError(f"{missing}: shares too few stars with the other panels")
        bends = np.linalg.solve(normal, right).reshape(len(stars), count, 2)
        error = float(np.median(np.concatenate(lengths))) if lengths else 0.0
        job.progress((n + 1) / len(_ROUNDS))

    def of(i: int) -> Place:
        return lambda places: first[i](places) + _terms(places, stars[i]) @ bends[i]

    return [of(i) for i in range(len(stars))], links, error


def _apart(count: int, links: dict[tuple[int, int], int], reference: int) -> list[int]:
    joined, grew = {reference}, True
    while grew:
        more = {k for pair in links if joined & set(pair) for k in pair} - joined
        joined |= more
        grew = bool(more)
    return [i for i in range(count) if i not in joined]


def _terms(places: Points, s: Stars) -> NDArray[np.float64]:
    u, v = 2 * places[:, 0] / s.width - 1, 2 * places[:, 1] / s.height - 1
    return np.stack([u**i * v**j for i in range(_ORDER + 1) for j in range(_ORDER + 1 - i)], 1)


def _grid(s: Stars) -> Points:
    across = np.linspace(0, 1, _GRID)
    return np.stack(np.meshgrid(across * s.width, across * s.height), -1).reshape(-1, 2)


def _edge(s: Stars) -> Points:
    t = np.linspace(0, 1, 33)
    sides = [(t, 0 * t), (t, 0 * t + 1), (0 * t, t), (0 * t + 1, t)]
    out: Points = np.concatenate([np.stack(side, 1) for side in sides]) * [s.width, s.height]
    return out


def _located(f: Place, s: Stars, corners: Points, low: Any, width: int, height: int) -> Located:
    x0, y0 = np.maximum(np.floor(corners.min(axis=0)), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(corners.max(axis=0)), [width, height]).astype(int)
    w, h = int(x1 - x0), int(y1 - y0)
    across = np.linspace(-0.02, 1.02, 40)
    own = np.stack(np.meshgrid(across * s.width, across * s.height), -1).reshape(-1, 2)
    source = f(own) - low - [x0, y0]
    found = fit(source, own, np.ones(len(own)), _INVERSE, w, h)
    return Located(found, int(x0), int(y0), w, h, (s.width, s.height))
