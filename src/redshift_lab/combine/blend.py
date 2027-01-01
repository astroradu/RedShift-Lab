from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from redshift_lab.combine.settings import BlendMode, BlendRecipe, WeightedRecipe
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.store import OpenImage, store

_TINY = np.float32(1e-6)
_WEIGHTS = np.array([0.3, 0.59, 0.11], np.float32)


class Layers(NamedTuple):
    base: OpenImage
    top: OpenImage


def layers_of(recipe: BlendRecipe | WeightedRecipe) -> Layers:
    base, top = store.entry(recipe.base), store.entry(recipe.top)
    if base.image.shape[1:] != top.image.shape[1:]:
        raise ValueError(f"{top.name} has another size than {base.name}")
    return Layers(base, top)


def _burn(b: Pixels, s: Pixels) -> Pixels:
    return np.where(b >= 1, np.float32(1), 1 - np.minimum((1 - b) / np.maximum(s, _TINY), 1))


def _dodge(b: Pixels, s: Pixels) -> Pixels:
    return np.where(b <= 0, np.float32(0), np.minimum(b / np.maximum(1 - s, _TINY), 1))


def _hard(b: Pixels, s: Pixels) -> Pixels:
    return np.where(s <= 0.5, 2 * b * s, 1 - 2 * (1 - b) * (1 - s))


def _soft(b: Pixels, s: Pixels) -> Pixels:
    return np.where(
        s <= 0.5, 2 * b * s + b * b * (1 - 2 * s), 2 * b * (1 - s) + np.sqrt(b) * (2 * s - 1)
    )


def _lum(c: Pixels) -> Pixels:
    out: Pixels = np.tensordot(_WEIGHTS, c, 1)
    return out


def _with_lum(c: Pixels, lum: Pixels) -> Pixels:
    c = c + (lum - _lum(c))
    low, high = c.min(axis=0), c.max(axis=0)
    c = np.where(low < 0, lum + (c - lum) * lum / np.maximum(lum - low, _TINY), c)
    return np.where(high > 1, lum + (c - lum) * (1 - lum) / np.maximum(high - lum, _TINY), c)


def _sat(c: Pixels) -> Pixels:
    out: Pixels = np.ptp(c, axis=0)
    return out


def _with_sat(c: Pixels, sat: Pixels) -> Pixels:
    own = _sat(c)
    return np.where(own > _TINY, (c - c.min(axis=0)) * sat / np.maximum(own, _TINY), np.float32(0))


_MODES: dict[BlendMode, Callable[[Pixels, Pixels], Pixels]] = {
    "normal": lambda b, s: s,
    "dissolve": lambda b, s: s,
    "darken": np.minimum,
    "multiply": lambda b, s: b * s,
    "color_burn": _burn,
    "linear_burn": lambda b, s: b + s - 1,
    "darker_color": lambda b, s: np.where(_lum(s) < _lum(b), s, b),
    "lighten": np.maximum,
    "screen": lambda b, s: b + s - b * s,
    "color_dodge": _dodge,
    "linear_dodge": lambda b, s: b + s,
    "lighter_color": lambda b, s: np.where(_lum(s) > _lum(b), s, b),
    "overlay": lambda b, s: _hard(s, b),
    "soft_light": _soft,
    "hard_light": _hard,
    "vivid_light": lambda b, s: np.where(s <= 0.5, _burn(b, 2 * s), _dodge(b, 2 * s - 1)),
    "linear_light": lambda b, s: b + 2 * s - 1,
    "pin_light": lambda b, s: np.where(s <= 0.5, np.minimum(b, 2 * s), np.maximum(b, 2 * s - 1)),
    "hard_mix": lambda b, s: (b + s >= 1).astype(np.float32),
    "difference": lambda b, s: np.abs(b - s),
    "exclusion": lambda b, s: b + s - 2 * b * s,
    "subtract": lambda b, s: b - s,
    "divide": lambda b, s: np.where(b <= 0, np.float32(0), b / np.maximum(s, _TINY)),
    "hue": lambda b, s: _with_lum(_with_sat(s, _sat(b)), _lum(b)),
    "saturation": lambda b, s: _with_lum(_with_sat(b, _sat(s)), _lum(b)),
    "color": lambda b, s: _with_lum(s, _lum(b)),
    "luminosity": lambda b, s: _with_lum(b, _lum(s)),
}


def blend(base: Pixels, top: Pixels, recipe: BlendRecipe, dice: Pixels | None = None) -> Pixels:
    shape = (3, *base.shape[1:])
    b = np.broadcast_to(np.clip(base, 0, 1), shape)
    s = np.broadcast_to(np.clip(top * np.float32(recipe.brightness), 0, 1), shape)
    mixed = np.clip(_MODES[recipe.mode](b, s), 0, 1)
    amount: Pixels | np.float32 = np.float32(recipe.opacity)
    if dice is not None:
        amount = (dice < recipe.opacity).astype(np.float32)
    out: Pixels = base * (1 - amount) + mixed * amount
    return out[: max(len(base), len(top))]


def make(layers: Layers, recipe: BlendRecipe) -> Pixels:
    base, top = (e.image.levels[0] for e in layers)
    _, height, width = base.shape
    out: Pixels = np.empty((max(len(base), len(top)), height, width), np.float32)
    dice = (
        np.random.default_rng(1).random((height, width), np.float32)
        if recipe.mode == "dissolve"
        else None
    )

    def work(y0: int, y1: int) -> None:
        out[:, y0:y1] = blend(
            base[:, y0:y1], top[:, y0:y1], recipe, dice if dice is None else dice[y0:y1]
        )

    for_rows(height, work)
    return out


def describe(layers: Layers, recipe: BlendRecipe) -> list[str]:
    return [
        f"Base: {layers.base.name}",
        f"Top: {layers.top.name}, brightness {recipe.brightness:g}",
        f"Blend: {recipe.mode}, opacity {recipe.opacity:g}",
    ]


def mix(layers: Layers, share: float) -> Pixels:
    base, top = (e.image.levels[0] for e in layers)
    _, height, width = base.shape
    out: Pixels = np.empty((max(len(base), len(top)), height, width), np.float32)
    of_top, of_base = np.float32(share), np.float32(1 - share)

    def work(y0: int, y1: int) -> None:
        out[:, y0:y1] = top[:, y0:y1] * of_top + base[:, y0:y1] * of_base

    for_rows(height, work)
    return out


def describe_mix(layers: Layers, share: float) -> list[str]:
    return [f"First: {layers.top.name}, {share:.0%}", f"Second: {layers.base.name}, {1 - share:.0%}"]
