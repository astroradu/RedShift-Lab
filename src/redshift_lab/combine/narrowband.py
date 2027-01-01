import re
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from redshift_lab.adjust.maths import as_light, green_magenta
from redshift_lab.adjust.settings import GreenMagenta
from redshift_lab.combine.expression import (
    MEASURES,
    Expression,
    ExpressionError,
    Value,
    parse,
)
from redshift_lab.combine.lrgb import joined
from redshift_lab.combine.settings import Line, NarrowbandRecipe, Problem
from redshift_lab.imaging.export import shown
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.piece import Piece, cut_of, piece
from redshift_lab.imaging.previews import Area
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.store import OpenImage, store

LINES = ("ha", "oiii", "sii")
TITLES = {"ha": "Ha", "oiii": "OIII", "sii": "SII"}
BLEND = "blend"
_CHANNELS = ("r", "g", "b")
_SAMPLES = 1_000_000
_SPELLED = {"ha": ("Ha", "HA", "H"), "oiii": ("OIII", "Oiii", "O"), "sii": ("SII", "Sii", "S")}
_NAMES = {name + end: (line, bool(end)) for line, names in _SPELLED.items() for name in names for end in ("", "_original")}

_MEASURING = re.compile(rf"\b({'|'.join(MEASURES)})\s*\(")

type Change = Callable[[Pixels], Pixels]


class Source(NamedTuple):
    entry: OpenImage
    channel: int
    look: tuple[float, float] | None

    def part(self, level: int, rows: slice, step: int = 1) -> Pixels:
        v = self.entry.image.levels[level][self.channel, rows][::step, ::step]
        v = np.clip(v, 0, 1)
        if self.look:
            low, middle = self.look
            v = mtf(middle, np.maximum(v - np.float32(low), 0) / np.float32(1 - low))
        out: Pixels = v.astype(np.float32, copy=False)
        return out


class Plan(NamedTuple):
    recipe: NarrowbandRecipe
    formulas: list[Expression]
    sources: dict[str, Source]
    balance: dict[str, Change]
    linear: bool

    @property
    def entries(self) -> list[OpenImage]:
        return list({s.entry.id: s.entry for s in self.sources.values()}.values())


def mtf(m: float, v: Pixels) -> Pixels:
    middle = np.float32(m)
    out: Pixels = (middle - 1) * v / ((2 * middle - 1) * v - middle)
    return out


def plan(recipe: NarrowbandRecipe) -> tuple[Plan | None, list[Problem]]:
    formulas, problems = _parsed(recipe)
    used = {_NAMES[name][0] for f in formulas for name in f.used}
    if recipe.lightness in LINES:
        used.add(recipe.lightness)
    if recipe.normalize:
        used.add("ha")
    sources: dict[str, Source] = {}
    for i, line in enumerate(LINES):
        if line not in used:
            continue
        wanted: Line | None = getattr(recipe, line)
        try:
            entry = store.entry(wanted.image if wanted else "")
        except KeyError:
            problems.append(
                Problem(part="images", index=i, text=f"Choose an image for {TITLES[line]}")
            )
            continue
        assert wanted
        first = next(iter(sources.values()), None)
        if first and entry.image.shape[1:] != first.entry.image.shape[1:]:
            text = f"{entry.name} has another size than {first.entry.name}"
            problems.append(Problem(part="images", index=i, text=text))
        channel = min(_CHANNELS.index(wanted.channel), entry.image.shape[0] - 1)
        look = entry.image.stretch[channel] if recipe.stretch and entry.image.linear else None
        sources[line] = Source(entry, channel, (look.shadows, look.midtones) if look else None)
    if not problems and not any(f.used for f in formulas):
        problems.append(
            Problem(part="formulas", index=0, text="Use at least one of Ha, OIII and SII")
        )
    if problems:
        return None, problems
    linear = all(s.entry.image.linear and not s.look for s in sources.values())
    return Plan(recipe, formulas, sources, _balance(recipe, sources), linear), []


def _parsed(recipe: NarrowbandRecipe) -> tuple[list[Expression], list[Problem]]:
    formulas, problems = [], []
    for i, text in enumerate(recipe.formulas):
        try:
            formulas.append(parse(text, frozenset(_NAMES), frozenset((BLEND,))))
            if found := _MEASURING.search(text):
                what = f"“{found[1]}” only works in Pixel math"
                raise ExpressionError(what, found.start(1), found.end(1))
        except ExpressionError as err:
            problems.append(
                Problem(part="formulas", index=i, text=str(err), start=err.start, end=err.end)
            )
    return formulas, problems


class Brightness(NamedTuple):
    least: float
    median: float
    above: float


def measure(source: Source) -> Brightness:
    raw = source.entry.image.levels[0][source.channel]
    step = max(1, int((raw.size / _SAMPLES) ** 0.5))
    there = raw[::step, ::step] != 0
    v = source.part(0, slice(None), step)
    v = v[there] if there.any() else v.ravel()
    median = float(np.median(v))
    over = v[v > median]
    return Brightness(
        float(v.min()), median, float(over.mean(dtype=np.float64)) - median if over.size else 0.0
    )


def _balance(recipe: NarrowbandRecipe, sources: dict[str, Source]) -> dict[str, Change]:
    if not recipe.normalize:
        return {}
    reference = measure(sources["ha"])
    boosts = {"oiii": recipe.oiii_boost, "sii": recipe.sii_boost}
    return {line: normalizer(measure(sources[line]), reference, recipe.shadow, boost) for line, boost in boosts.items() if line in sources}


def normalizer(own: Brightness, reference: Brightness, shadow: float, boost: float) -> Change:
    def background(b: Brightness) -> float:
        return b.least * (1 - shadow) + b.median * shadow

    def unscreened(b: Brightness) -> float:
        point = background(b)
        return (b.median + b.above - point) / max(1 - point, 1e-6)

    at, want, point = unscreened(own), unscreened(reference), background(own)
    below = at - 2 * at * want + want
    middle = at * (1 - want) / below if below > 0 and at > 0 and want > 0 else 0.5
    middle = min(max(middle / boost, 1e-5), 1 - 1e-5)
    room = np.float32(max(1 - point, 1e-6))

    def change(v: Pixels) -> Pixels:
        over = np.maximum(v - np.float32(point), 0) / room
        out: Pixels = np.where(v < point, v, 1 - (1 - mtf(middle, over)) * room)
        return out

    return change


class _Scope:
    def __init__(self, before: dict[str, Pixels], after: dict[str, Pixels], blend: float) -> None:
        self._before, self._after, self._blend = before, after, np.float32(blend)

    def value(self, name: str, channel: int | None) -> Value:
        if name == BLEND:
            return self._blend
        line, original = _NAMES[name]
        return (self._before if original else self._after)[line]

    def measured(self, what: str, name: str, channel: int | None) -> np.float32:
        raise NotImplementedError


def work_out(p: Plan, planes: dict[str, Pixels]) -> Pixels:
    r = p.recipe
    after = {line: p.balance[line](v) if line in p.balance else v for line, v in planes.items()}
    c = _mixed(p, planes, after)
    if r.degreen and "sii" in p.sources:
        c = green_magenta(c, GreenMagenta(method="average", amount=r.degreen, keep_lightness=False))
    if r.lightness == "preserve":
        c = as_light(c, _mixed(p, planes, planes))
    elif r.lightness != "off":
        c = as_light(c, np.stack([planes[r.lightness]] * 3))
    if r.highlights != 1:
        c = mtf(1 - 0.5 / r.highlights, c) * c + c * (1 - c)
    if r.brightness != 1:
        c = mtf(0.5 / r.brightness, c)
    return np.clip(c, 0, 1)


def _mixed(p: Plan, before: dict[str, Pixels], after: dict[str, Pixels]) -> Pixels:
    scope = _Scope(before, after, p.recipe.blend)
    out: Pixels = np.empty((3, *next(iter(before.values())).shape), np.float32)
    with np.errstate(all="ignore"):
        for c, formula in enumerate(p.formulas):
            out[c] = formula.work(scope)
    return np.clip(np.nan_to_num(out, copy=False, nan=0, posinf=0, neginf=0), 0, 1)


def make(p: Plan) -> Pixels:
    _, height, width = p.entries[0].image.shape
    out: Pixels = np.empty((3, height, width), np.float32)

    def work(y0: int, y1: int) -> None:
        rows = slice(y0, y1)
        out[:, rows] = work_out(p, {line: s.part(0, rows) for line, s in p.sources.items()})

    for_rows(height, work)
    return out


def raw_of(p: Plan, pixels: Pixels, history: list[str]) -> Raw:
    return joined(pixels, [e.project.raw for e in p.entries], p.linear, history, False)


def preview(p: Plan, longest: int, area: Area | None = None) -> Piece:
    first = p.entries[0].image
    step = max(1, int((first.levels[0][0].size / _SAMPLES) ** 0.5))
    everything = slice(None)
    sample = work_out(p, {line: s.part(0, everything, step) for line, s in p.sources.items()})
    looks = Image(raw_of(p, sample, []))
    level = first.level_for(longest)
    cut = cut_of(area, 2**level, first.levels[level].shape)
    small = work_out(p, {line: s.part(level, cut.rows)[:, cut.columns] for line, s in p.sources.items()})
    _, height, width = first.shape
    return piece(shown(looks.with_pixels(small), looks.linear, np.uint8), cut, width, height)


def describe(p: Plan) -> list[str]:
    r = p.recipe
    lines = [f"{c}: {' '.join(text.split())}" for c, text in zip("RGB", r.formulas, strict=True)]
    for line, s in p.sources.items():
        channel = f", {_CHANNELS[s.channel]}" if s.entry.image.shape[0] == 3 else ""
        lines.append(f"{TITLES[line]} = {s.entry.name}{channel}{', stretched' if s.look else ''}")
    if any(BLEND in text for text in r.formulas):
        lines.append(f"{BLEND} = {r.blend:g}")
    if r.normalize:
        lines.append(
            f"Normalized to Ha: OIII x {r.oiii_boost:g}, SII x {r.sii_boost:g}, shadow {r.shadow:g}"
        )
    lines.append(
        f"Green removal {r.degreen:g}, lightness {r.lightness}, highlights {r.highlights:g}, brightness {r.brightness:g}"
    )
    return lines
