from threading import Lock
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from redshift_lab.combine.fit import Channel, Fitted, Method, fit, grey_of, noise_of
from redshift_lab.combine.line import missing_in
from redshift_lab.combine.settings import Recipe
from redshift_lab.imaging.export import shown
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.mosaic import COLOUR_CAMERA
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.piece import Piece, cut_of, piece
from redshift_lab.imaging.previews import Area
from redshift_lab.imaging.readers import Header, Raw
from redshift_lab.imaging.store import OpenImage, store
from redshift_lab.jobs import Job
from redshift_lab.registration.stars import TooFewStarsError

QUICK_STACK: Header = ("QSTACK", "QUICK", "Made by Quick Frame Stacking")

_SURE = 5.0
_LIFTED = 20.0
_STOPS = 1.5
_LEAST_PILED = 10
_STATS = 1_000_000


class Plan(NamedTuple):
    channels: list[Channel]
    fitted: Fitted
    method: Method | None
    floors: list[float]
    tops: list[float]
    noise: list[float]
    missing: NDArray[np.bool_] | None


class Inputs(NamedTuple):
    entries: list[OpenImage]
    channels: list[Channel]


def inputs_of(recipe: Recipe) -> Inputs:
    ids = recipe.images
    entries = [store.entry(i) for i in (ids.r, ids.g, ids.b, ids.l) if i is not None]
    first = entries[0]
    for entry in entries[1:]:
        if entry.image.shape[1:] != first.image.shape[1:]:
            raise ValueError(f"{entry.name} has another size than {first.name}")
    if recipe.fit and not all(e.image.linear for e in entries):
        raise ValueError("Match linear brightness needs images that aren't stretched. Turn it off for these.")
    channels = [Channel(e.name, e.image, i) for i, e in enumerate(entries[:3])]
    return Inputs(entries, channels + [grey_of(e.name, e.image) for e in entries[3:]])


def plan(channels: list[Channel], recipe: Recipe, job: Job) -> Plan:
    first = "rgb".index(recipe.reference)
    order = [first, *(i for i in range(len(channels)) if i != first)]
    ordered, method = [channels[i] for i in order], recipe.fit
    try:
        found = fit(ordered, method or "sky", job)
    except TooFewStarsError as err:
        job.log(str(err))
        job.log("Comparing all light instead of stars")
        method = "light"
        found = fit(ordered, method, job)
    place = [order.index(i) for i in range(len(channels))]
    fitted = found._replace(
        skies=[found.skies[i] for i in place], scales=[found.scales[i] for i in place]
    )
    floors = [fitted.skies[first]] * 3 if recipe.fit else fitted.skies[:3]
    both = list(zip(channels, fitted.skies, fitted.scales, strict=True))
    return Plan(
        channels,
        fitted,
        method,
        floors,
        [(_clipped_at(c.plane) - sky) * scale if method else float("inf") for c, sky, scale in both],
        [noise_of(c.plane) * scale for c, _, scale in both],
        missing_in([c.plane for c in channels]),
    )


def _clipped_at(plane: Pixels) -> float:
    top = float(plane.max())
    high, low = (int(np.count_nonzero(plane > share * top)) for share in (0.9, 0.8))
    return 0.9 * top if high >= max(_LEAST_PILED, 2 * (low - high)) else float("inf")


def combine(planes: list[Pixels], p: Plan, recipe: Recipe) -> Pixels:
    if _is_plain(p, recipe):
        return np.stack(planes).astype(np.float32, copy=False)
    weights = recipe.weights
    plain = recipe.controls == "weights"
    gains = np.array([weights.r, weights.g, weights.b] if plain else [1, 1, 1], np.float32)
    x = np.stack(planes[:3]).astype(np.float32)
    top = np.inf
    for c in range(3):
        x[c] = (x[c] - p.fitted.skies[c]) * (p.fitted.scales[c] * gains[c])
        if gains[c]:
            top = min(top, p.tops[c] * float(gains[c]))
    if np.isfinite(top):
        np.minimum(x, np.float32(max(top, 0)), out=x)
    grey = x.mean(axis=0)
    colour = x - grey
    noise = float(np.hypot.reduce(np.array(p.noise[:3]) * gains)) / 3
    light = grey
    if len(planes) > 3:
        own = (planes[3] - np.float32(p.fitted.skies[3])) * np.float32(
            p.fitted.scales[3] * gains.mean()
        )
        light = grey + (own - grey) * np.float32(weights.l if plain else 1)
        k = np.float32(max(_SURE * noise, 1e-6))
        colour *= (np.maximum(light, 0) + k) / (np.maximum(grey, 0) + k)
    if not plain:
        light, colour = _looked(light, colour, noise, recipe)
    floors = np.array(p.floors, np.float32)[:, None, None]
    room = np.maximum(1 - floors - light, 0)
    colour *= np.where(colour > room, room / np.maximum(colour, 1e-9), 1).min(axis=0)
    out: Pixels = floors + light + colour
    return out.astype(np.float32, copy=False)


def _is_plain(p: Plan, recipe: Recipe) -> bool:
    if p.method or len(p.channels) > 3:
        return False
    if recipe.controls == "look":
        return recipe.look.lightness == recipe.look.saturation == 0
    return recipe.weights.r == recipe.weights.g == recipe.weights.b == 1


def _looked(light: Pixels, colour: Pixels, noise: float, recipe: Recipe) -> tuple[Pixels, Pixels]:
    above = np.maximum(light, 0)
    share = above / (above + np.float32(max(_LIFTED * noise, 1e-6)))
    gain = np.exp2(np.float32(_STOPS * recipe.look.lightness / 100) * share)
    light, colour = light * gain, colour * gain
    amount = np.float32(recipe.look.saturation / 100)
    if amount <= 0:
        return light, colour * (1 + amount)
    deepest = np.maximum(-colour.min(axis=0), 1e-9)
    most = np.maximum((light + np.float32(_SURE * noise)) / deepest, 1)
    return light, colour * np.minimum(1 + 2 * amount * share, most)


def make(p: Plan, recipe: Recipe) -> Pixels:
    planes = [c.plane for c in p.channels]
    out: Pixels = np.empty((3, *planes[0].shape), np.float32)

    def work(y0: int, y1: int) -> None:
        out[:, y0:y1] = combine([plane[y0:y1] for plane in planes], p, recipe)
        if p.missing is not None:
            out[:, y0:y1][:, p.missing[y0:y1]] = 0

    for_rows(out.shape[1], work)
    return out


def raw_of(pixels: Pixels, sources: list[OpenImage], history: list[str], fitted: bool) -> Raw:
    linear = all(e.image.linear for e in sources)
    return joined(pixels, [e.project.raw for e in sources], linear, history, fitted)


def joined(pixels: Pixels, raws: list[Raw], linear: bool, history: list[str], fitted: bool) -> Raw:
    first, *others = raws
    left_out = ("BAYERPAT", QUICK_STACK[0], *((COLOUR_CAMERA[0],) if fitted else ()))
    shared = [{(name, value) for name, value, _ in raw.headers} for raw in others]
    headers: list[Header] = [
        h for h in first.headers if h[0] not in left_out and all(h[:2] in s for s in shared)
    ]
    headers += [("HISTORY", line, "") for line in history]
    return Raw(pixels, (0.0, 1.0), linear, first.year, tuple(headers))


def describe(p: Plan, recipe: Recipe) -> list[str]:
    lines = []
    for name, c, sky, scale in zip("RGBL", p.channels, p.fitted.skies, p.fitted.scales, strict=False):
        lines.append(f"{name}: {c.name}, sky {sky:.6f}, scale {scale:.4f}")
    lines.append(f"Match linear brightness: {p.method or 'off'}")
    used = recipe.weights if recipe.controls == "weights" else recipe.look
    lines.append(", ".join(f"{name} {value:g}" for name, value in used))
    return lines


class Plans:
    def __init__(self) -> None:
        self._lock = Lock()
        self._last: tuple[tuple[object, ...], Plan] | None = None

    def get(self, recipe: Recipe, job: Job) -> tuple[Plan, list[OpenImage]]:
        entries, channels = inputs_of(recipe)
        key = (*(e.image for e in entries), recipe.fit, recipe.reference)
        with self._lock:
            if self._last is None or not _same(self._last[0], key):
                self._last = None
                self._last = key, plan(channels, recipe, job)
            return self._last[1], entries

    def forget(self) -> None:
        with self._lock:
            self._last = None


def _same(a: tuple[object, ...], b: tuple[object, ...]) -> bool:
    return len(a) == len(b) and all(x is y or (isinstance(x, str) and x == y) for x, y in zip(a, b, strict=True))


plans = Plans()


def preview(recipe: Recipe, longest: int, area: Area | None = None) -> Piece:
    p, entries = plans.get(recipe, Job())
    step = max(1, int((p.channels[0].plane.size / _STATS) ** 0.5))
    sample = combine([c.plane[::step, ::step] for c in p.channels], p, recipe)
    looks = Image(raw_of(sample, entries, [], recipe.fit is not None))
    level = p.channels[0].image.level_for(longest)
    cut = cut_of(area, 2**level, p.channels[0].at(level).shape)
    part = cut.rows, cut.columns
    pixels = combine([c.at(level)[part] for c in p.channels], p, recipe)
    if p.missing is not None:
        pixels[:, p.missing[:: 2**level, :: 2**level][part]] = 0
    height, width = p.channels[0].plane.shape
    return piece(shown(looks.with_pixels(pixels), looks.linear, np.uint8), cut, width, height)
