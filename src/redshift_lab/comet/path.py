import numpy as np
from numpy.typing import NDArray

from redshift_lab.integration.results import CalibratedLight
from redshift_lab.registration.transform import Points, Transform

type Numbers = NDArray[np.float64]

_HIGHEST = 4
_PER_TERM = 3
_FLOOR = 0.15
_BY_HAND = 5.0


class Path:
    def __init__(self, start: float, unit: float, factors: Numbers) -> None:
        self.start, self.unit, self.factors = start, unit, factors

    def __call__(self, times: Numbers) -> Points:
        t = (np.atleast_1d(np.asarray(times, np.float64)) - self.start) / self.unit
        out: Points = np.vander(t, len(self.factors), increasing=True) @ self.factors
        return out


def fit_path(times: Numbers, places: Points, by_hand: NDArray[np.bool_] | None = None) -> tuple[Path, NDArray[np.bool_]]:
    hand = np.zeros(len(times), bool) if by_hand is None else by_hand
    start = float(times.mean())
    unit = max(float(np.ptp(times)) / 2, 1.0)
    t = (times - start) / unit
    good = np.ones(len(times), bool)
    different = len(np.unique(times))
    if different < 2:
        return Path(start, unit, places.mean(axis=0)[None]), good
    best: tuple[float, Numbers, NDArray[np.bool_]] | None = None
    for terms in range(2, _HIGHEST + 2):
        if terms > 2 and different < _PER_TERM * terms:
            break
        factors, agree = _robust(np.vander(t, terms, increasing=True), places, np.where(hand, _BY_HAND, 1.0), hand)
        left = np.hypot(*(np.vander(t, terms, increasing=True) @ factors - places).T)
        scale = max(1.4826 * float(np.median(left)), _FLOOR)
        cost = float(np.minimum((left / scale) ** 2, 9).mean()) * scale**2 + 1e-12
        rated = len(t) * np.log(cost) + 2 * terms * np.log(len(t))
        if best is None or rated < best[0]:
            best = float(rated), factors, agree
    assert best
    return Path(start, unit, best[1]), best[2]


def _robust(powers: Numbers, places: Points, weights: Numbers, hand: NDArray[np.bool_]) -> tuple[Numbers, NDArray[np.bool_]]:
    pull = weights.copy()
    factors = np.zeros((powers.shape[1], 2))
    good = np.ones(len(places), bool)
    for _ in range(30):
        root = np.sqrt(pull)[:, None]
        factors = np.linalg.lstsq(powers * root, places * root)[0]
        left = np.hypot(*(powers @ factors - places).T)
        scale = max(1.4826 * float(np.median(left)), _FLOOR)
        good = (left < 4 * scale) | hand
        pull = np.where(hand, weights, weights * np.clip(1 - (left / (4 * scale)) ** 2, 0, 1) ** 2)
        if (pull > 0).sum() < powers.shape[1]:
            pull = weights.copy()
            break
    return factors, good


def on_reference(transform: Transform, place: tuple[float, float]) -> tuple[float, float]:
    p, wanted = np.array(place, np.float64), np.array(place, np.float64)
    for _ in range(20):
        around = transform(p + np.array([[0, 0], [0.5, 0], [0, 0.5]]))
        slope = np.stack([around[1] - around[0], around[2] - around[0]], axis=1) * 2
        step = np.linalg.solve(slope, wanted - around[0])
        p = p + step
        if np.abs(step).max() < 1e-6:
            break
    return float(p[0]), float(p[1])


def shifted(transform: Transform, dx: float, dy: float) -> Transform:
    x, y = transform.middle
    return transform.model_copy(update={"middle": (x - dx, y - dy)})


def comet_shifts(lights: list[CalibratedLight]) -> list[tuple[float, float]]:
    places = []
    for light in lights:
        assert light.registration and light.registration.transform and light.comet
        places.append(on_reference(light.registration.transform, (light.comet.x, light.comet.y)))
    first = lights[0].registration
    names = [i.source for i in lights]
    x, y = places[names.index(first.reference) if first and first.reference in names else 0]
    return [(px - x, py - y) for px, py in places]
