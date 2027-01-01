from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine import kernels
from redshift_lab.combine.line import Line, missing_in
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.readers import Raw
from redshift_lab.jobs import Job
from redshift_lab.registration.align import Stars
from redshift_lab.registration.match import nearest_pairs
from redshift_lab.registration.stars import TooFewStarsError, stars_of

type Numbers = NDArray[np.float64]
type Method = Literal["stars", "light", "sky"]

LEAST_STARS = 20
_RADIUS = 1.5
_CLEAR = 15.0
_CLIPPED = 0.7
_ALIGNED = 1.0
_LEAST_PAIRS = 8
_BLOCK = 32
_DARK = (5, 25)
_LEAST_BLOCKS = 30
_SAMPLES = 400_000
_TOO_LITTLE = "The images have too little light in common to compare them"


class Channel(NamedTuple):
    name: str
    image: Image
    channel: int = 0

    @property
    def plane(self) -> Pixels:
        return self.at(0)

    def at(self, level: int) -> Pixels:
        pixels = self.image.levels[level]
        plane: Pixels = pixels[self.channel if len(pixels) > 1 else 0]
        return plane


class Sky(NamedTuple):
    levels: list[float]
    size: int
    corners: list[tuple[int, int]]


class Fitted(NamedTuple):
    skies: list[float]
    scales: list[float]
    stars: int = 0
    error: float = 0.0

    def line(self, i: int, onto: int = 0) -> Line:
        scale = self.scales[i] / self.scales[onto]
        return Line(self.skies[onto] - scale * self.skies[i], scale)


def grey_of(name: str, image: Image) -> Channel:
    if image.shape[0] == 1:
        return Channel(name, image)
    return Channel(name, image.with_pixels(image.grey()[None]))


def fit(channels: list[Channel], method: Method, job: Job) -> Fitted:
    first = channels[0]
    for other in channels[1:]:
        if other.plane.shape != first.plane.shape:
            raise ValueError(f"{other.name} has another size than {first.name}")
    planes = [c.plane for c in channels]
    missing = missing_in(planes)
    if missing is None:
        missing = np.zeros(first.plane.shape, bool)
    scales, stars, error = np.ones(len(channels)), 0, 0.0
    if method == "stars":
        scales, stars, error = _star_scales(channels, missing, job)
    job.check()
    job.log("Finding the sky that all share")
    skies = sky_levels(planes, missing, scales if method == "stars" else None)
    if method == "light":
        job.log("Comparing the light above it")
        for i in range(1, len(channels)):
            scales[i] = _light_scale(channels[i], first, skies[i], skies[0])
    job.progress(1)
    return Fitted(skies, [float(s) for s in scales], stars, error)


def _star_scales(
    channels: list[Channel], missing: NDArray[np.bool_], job: Job
) -> tuple[Numbers, int, float]:
    found: list[Stars] = []
    for c in channels:
        job.check()
        job.log(f"Finding the stars of {c.name}")
        try:
            found.append(stars_of(Raw(c.plane[None], (0.0, 1.0))))
        except ValueError as err:
            raise type(err)(f"{c.name}: {err}") from err
        job.progress(0.7 * len(found) / len(channels))
    places = found[0].places
    for c, stars in zip(channels[1:], found[1:], strict=True):
        check_aligned(channels[0].name, found[0], c.name, stars)
        _, seen = nearest_pairs(places, stars.places, max(stars.fwhm, 1.0))
        new = np.ones(len(stars.places), bool)
        new[seen] = False
        places = np.concatenate([places, stars.places[new]])
    radius = max(_RADIUS * max(s.fwhm for s in found), 2.0)
    measured = np.stack([_photometry(c.plane, missing, places, radius) for c in channels])
    tops = np.array([min(float(c.plane.max()), 1.0) for c in channels])
    flux, wide, noise, peak = np.moveaxis(measured, 2, 0)
    good = np.isfinite(flux).all(axis=0) & (noise > 0).all(axis=0)
    good &= (peak < _CLIPPED * tops[:, None]).all(axis=0)
    flux, wide, noise = flux[:, good], wide[:, good], noise[:, good]
    clear = (flux / noise).sum(axis=0) > _CLEAR * len(channels) ** 0.5
    flux, wide, noise = flux[:, clear], wide[:, clear], noise[:, clear]
    if flux.shape[1] < LEAST_STARS:
        raise TooFewStarsError(f"Only {flux.shape[1]} stars can be compared. Fit by all light instead.")
    flux = flux * growth(flux, wide, noise)[:, None]
    unit = np.median(noise, axis=1)
    scales, error, count = np.ones(len(channels)), 0.0, flux.shape[1]
    for i in range(1, len(channels)):
        x, y = flux[i] / unit[i], flux[0] / unit[0]
        steepness = slope(x, y)
        scales[i] = steepness * unit[0] / unit[i]
        apart = np.abs(np.log(np.maximum(y, 1) / np.maximum(steepness * x, 1)))
        error = max(error, 1.25 * 1.48 * float(np.median(apart)) / count**0.5)
    job.log(f"Compared {count} stars, scales are known to {error:.1%}")
    return scales, count, error


def check_aligned(name: str, stars: Stars, other: str, others: Stars) -> None:
    mine, theirs = nearest_pairs(stars.places, others.places, 8.0)
    far = np.hypot(*(stars.places[mine] - others.places[theirs]).T)
    if len(mine) < _LEAST_PAIRS or np.median(far) > _ALIGNED:
        raise ValueError(f"{other} isn't aligned to {name}. Register one onto the other first.")


def _photometry(
    plane: Pixels, missing: NDArray[np.bool_], places: Any, radius: float
) -> Numbers:
    out: Numbers = np.empty((len(places), kernels.STAR))
    for_rows(
        len(places), lambda a, b: kernels.photometry(plane, missing, places, radius, out, a, b)
    )
    return out


def growth(flux: Numbers, wide: Numbers, noise: Numbers) -> Numbers:
    clear = np.argsort(-(flux / noise).min(axis=0))[: max(LEAST_STARS, flux.shape[1] // 10)]
    out: Numbers = np.median(wide[:, clear] / flux[:, clear], axis=1)
    return np.clip(out, 1, 1.5)


def slope(x: Numbers, y: Numbers, weights: Numbers | None = None) -> float:
    if not len(x):
        raise ValueError(_TOO_LITTLE)
    angle = np.arctan2(y, x)
    middle = np.pi / 4
    for _ in range(20):
        turned = middle + (angle - middle + np.pi / 2) % np.pi - np.pi / 2
        new = median_of(turned, weights)
        if abs(new - middle) < 1e-7:
            break
        middle = new
    if not 1e-4 < middle < np.pi / 2 - 1e-4:
        raise ValueError(_TOO_LITTLE)
    return float(np.tan(middle))


def median_of(values: Numbers, weights: Numbers | None) -> float:
    if weights is None:
        return float(np.median(values))
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(total, total[-1] / 2)]])


def sky_levels(
    planes: list[Pixels], missing: NDArray[np.bool_], scales: Numbers | None
) -> list[float]:
    return shared_sky(planes, missing, scales).levels


def shared_sky(planes: list[Pixels], missing: NDArray[np.bool_], scales: Numbers | None) -> Sky:
    height, width = planes[0].shape
    size = max(4, min(_BLOCK, min(height, width) // 16))
    maps = np.empty((len(planes), height // size, width // size), np.float32)
    for plane, blocks in zip(planes, maps, strict=True):
        for_rows(
            len(blocks),
            lambda a, b, p=plane, o=blocks: kernels.block_medians(p, missing, size, o, a, b),
            least=1,
        )
    levels = maps.reshape(len(planes), -1).astype(np.float64)
    seen = np.isfinite(levels).all(axis=0)
    if seen.sum() < _LEAST_BLOCKS:
        return Sky([float(np.median(p[::3, ::3])) for p in planes], size, [])
    levels = levels[:, seen]
    above = levels - np.median(levels, axis=1, keepdims=True)
    if scales is None:
        spread = np.median(np.abs(above), axis=1)
        scales = 1 / np.where(spread > 0, spread, 1)
    together = (above * scales[:, None]).sum(axis=0)
    low, high = np.percentile(together, _DARK)
    dark = (together >= low) & (together <= high)
    rows, columns = np.divmod(np.flatnonzero(seen)[dark], maps.shape[2])
    corners = [(int(x) * size, int(y) * size) for x, y in zip(columns, rows, strict=True)]
    return Sky([float(v) for v in np.median(levels[:, dark], axis=1)], size, corners)


def _light_scale(channel: Channel, first: Channel, sky: float, first_sky: float) -> float:
    size = channel.plane.size
    level = 0
    while size / 4 ** (level + 1) > _SAMPLES and level + 1 < len(channel.image.levels):
        level += 1
    x, y = (c.at(level).astype(np.float64) for c in (channel, first))
    noise = [noise_of(p) for p in (x, y)]
    use = (x != 0) & (y != 0)
    for p in (x, y):
        use &= p < 0.9 * min(float(p.max()), 1.0)
    u, v = (x[use] - sky) / noise[0], (y[use] - first_sky) / noise[1]
    return slope(u, v, np.hypot(u, v)) * noise[1] / noise[0]


def noise_of(plane: Any) -> float:
    apart = np.diff(plane[::2], axis=1).ravel()
    apart = apart[apart != 0]
    return max(1.4826 * float(np.median(np.abs(apart))) / 2**0.5 if apart.size else 0.0, 1e-9)
