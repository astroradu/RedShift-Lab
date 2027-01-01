from collections.abc import Sequence
from threading import Lock
from typing import Literal, NamedTuple
from weakref import WeakKeyDictionary

import numpy as np

from redshift_lab.combine.expression import (
    CHANNELS,
    RESERVED,
    Expression,
    ExpressionError,
    Value,
    parse,
)
from redshift_lab.combine.lrgb import raw_of
from redshift_lab.combine.settings import MathRecipe, Problem
from redshift_lab.imaging.export import shown
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.piece import Piece, cut_of, piece
from redshift_lab.imaging.previews import Area
from redshift_lab.imaging.store import OpenImage, store

_STATS = 1_000_000


class Plan(NamedTuple):
    formulas: list[Expression]
    images: dict[str, OpenImage]
    numbers: dict[str, np.float32]
    channels: int

    @property
    def entries(self) -> list[OpenImage]:
        return list(self.images.values())


def plan(recipe: MathRecipe) -> tuple[Plan | None, list[Problem]]:
    problems = _names(recipe)
    names = frozenset(i.name for i in recipe.images)
    numbers = {n.name: np.float32(n.value) for n in recipe.numbers}
    formulas = []
    for i, text in enumerate(recipe.formulas):
        try:
            formulas.append(parse(text, names, frozenset(numbers)))
        except ExpressionError as err:
            problems.append(
                Problem(part="formulas", index=i, text=str(err), start=err.start, end=err.end)
            )
    if problems:
        return None, problems
    used = frozenset[str]().union(*(f.used for f in formulas))
    images: dict[str, OpenImage] = {}
    for i, named in enumerate(recipe.images):
        if named.name not in used:
            continue
        try:
            entry = store.entry(named.image or "")
        except KeyError:
            problems.append(
                Problem(part="images", index=i, text=f"Choose an image for “{named.name}”")
            )
            continue
        first = next(iter(images.values()), entry)
        if entry.image.shape[1:] != first.image.shape[1:]:
            text = f"{entry.name} has another size than {first.name}"
            problems.append(Problem(part="images", index=i, text=text))
        images[named.name] = entry
    if not used:
        problems.append(Problem(part="formulas", index=0, text="Use at least one image"))
    if problems:
        return None, problems
    colour = len(formulas) == 3 or any(
        images[name].image.shape[0] == 3 for name in formulas[0].whole
    )
    return Plan(formulas, images, numbers, 3 if colour else 1), []


def _names(recipe: MathRecipe) -> list[Problem]:
    problems: list[Problem] = []
    seen: set[str] = set()
    lists: list[tuple[Literal["images", "numbers"], list[str]]] = [
        ("images", [i.name for i in recipe.images]),
        ("numbers", [n.name for n in recipe.numbers]),
    ]
    for part, names in lists:
        for i, name in enumerate(names):
            text = None
            if not (name.isascii() and name.isidentifier()):
                text = "A name has only letters, digits and _, and starts with a letter"
            elif name in RESERVED:
                text = f"“{name}” already means something else"
            elif name in seen:
                text = f"“{name}” is used twice"
            if text:
                problems.append(Problem(part=part, index=i, text=text))
            seen.add(name)
    return problems


class _Measures:
    def __init__(self) -> None:
        self._lock = Lock()
        self._known: WeakKeyDictionary[Image, dict[tuple[str, int], np.float32]] = (
            WeakKeyDictionary()
        )

    def get(self, image: Image, what: str, channel: int) -> np.float32:
        with self._lock:
            known = self._known.setdefault(image, {})
            if (what, channel) not in known:
                known[what, channel] = _measure(what, image.levels[0][channel])
            return known[what, channel]


def _measure(what: str, plane: Pixels) -> np.float32:
    if what == "lowest":
        return np.float32(plane.min())
    if what == "highest":
        return np.float32(plane.max())
    if what == "average":
        return np.float32(plane.mean(dtype=np.float64))
    middle = np.median(plane)
    return np.float32(middle if what == "median" else 1.4826 * np.median(np.abs(plane - middle)))


_measures = _Measures()


class _Scope:
    def __init__(self, p: Plan, planes: dict[str, Pixels], channel: int) -> None:
        self._plan, self._planes, self._channel = p, planes, channel

    def _which(self, name: str, channel: int | None) -> int:
        wanted = self._channel if channel is None else channel
        return min(wanted, len(self._planes[name]) - 1)

    def value(self, name: str, channel: int | None) -> Value:
        if name in self._plan.numbers:
            return self._plan.numbers[name]
        out: Pixels = self._planes[name][self._which(name, channel)]
        return out

    def measured(self, what: str, name: str, channel: int | None) -> np.float32:
        return _measures.get(self._plan.images[name].image, what, self._which(name, channel))


def work_out(p: Plan, planes: dict[str, Pixels]) -> Pixels:
    _, height, width = next(iter(planes.values())).shape
    out: Pixels = np.empty((p.channels, height, width), np.float32)
    with np.errstate(all="ignore"):
        for c in range(p.channels):
            out[c] = p.formulas[c if len(p.formulas) > 1 else 0].work(_Scope(p, planes, c))
    return np.nan_to_num(out, copy=False, nan=0, posinf=0, neginf=0)


def make(p: Plan) -> Pixels:
    whole = {name: entry.image.levels[0] for name, entry in p.images.items()}
    _, height, width = next(iter(whole.values())).shape
    out: Pixels = np.empty((p.channels, height, width), np.float32)

    def work(y0: int, y1: int) -> None:
        out[:, y0:y1] = work_out(p, {name: pixels[:, y0:y1] for name, pixels in whole.items()})

    for_rows(height, work)
    return out


def preview(p: Plan, longest: int, area: Area | None = None) -> Piece:
    whole = {name: entry.image for name, entry in p.images.items()}
    first = p.entries[0].image
    step = max(1, int((first.levels[0][0].size / _STATS) ** 0.5))
    sample = work_out(
        p, {name: image.levels[0][:, ::step, ::step] for name, image in whole.items()}
    )
    looks = Image(raw_of(sample, p.entries, [], False))
    level = first.level_for(longest)
    cut = cut_of(area, 2**level, first.levels[level].shape)
    small = work_out(p, {name: image.levels[level][:, cut.rows, cut.columns] for name, image in whole.items()})
    _, height, width = first.shape
    return piece(shown(looks.with_pixels(small), looks.linear, np.uint8), cut, width, height)


def describe(recipe: MathRecipe, p: Plan) -> list[str]:
    names: Sequence[str] = (
        [f"{c}: ".upper() for c in CHANNELS] if len(recipe.formulas) > 1 else [""]
    )
    lines = [
        f"{name}{' '.join(text.split())}" for name, text in zip(names, recipe.formulas, strict=True)
    ]
    lines += [f"{name} = {entry.name}" for name, entry in p.images.items()]
    return lines + [f"{n.name} = {n.value:g}" for n in recipe.numbers]
