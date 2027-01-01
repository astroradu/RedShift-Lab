from threading import Lock
from typing import NamedTuple

import numpy as np

from redshift_lab.combine.lrgb import joined
from redshift_lab.combine.settings import Line
from redshift_lab.combine.together import aligned
from redshift_lab.emission.settings import ContinuumRecipe
from redshift_lab.emission.subtract import Measured, line_of, measure
from redshift_lab.imaging.export import shown
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.piece import Last, Piece, cut_of, piece
from redshift_lab.imaging.previews import Area
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.store import OpenImage, store
from redshift_lab.jobs import Job


class Plan(NamedTuple):
    entries: list[OpenImage]
    names: list[str]
    measured: Measured


class _Plans:
    def __init__(self) -> None:
        self._lock = Lock()
        self._last: tuple[tuple[object, ...], list[Image], Plan] | None = None

    def get(self, recipe: ContinuumRecipe, job: Job) -> Plan:
        lines = [i for i in (recipe.narrow, recipe.broad, recipe.broad_2) if i]
        entries = list({i.image: store.entry(i.image) for i in lines}.values())
        images = [e.image for e in entries]
        key = (*((i.image, i.channel) for i in lines), recipe.match_stars)
        with self._lock:
            last = self._last
            if last and last[0] == key and all(a is b for a, b in zip(images, last[1], strict=True)):
                return last[2]
            self._last = None
            for e in entries:
                if not e.image.linear:
                    job.log(f"{e.name} looks stretched. The continuum can only be subtracted well from linear images.")
            job.part(0, 0.5)
            pixels, stars = aligned(entries, job)
            at = [next(n for n, e in enumerate(entries) if e.id == i.image) for i in lines]
            job.part(0.5, 1)
            planes = [_plane(pixels[n], i) for n, i in zip(at, lines, strict=True)]
            names = [entries[n].name + (f", {i.channel.upper()}" if len(pixels[n]) > 1 else "") for n, i in zip(at, lines, strict=True)]
            plan = Plan(entries, names, measure(planes, [stars[n] for n in at], recipe.match_stars, job))
            self._last = key, images, plan
            return plan

    def forget(self) -> None:
        with self._lock:
            self._last = None
        _made.forget()


def _plane(pixels: Pixels, line: Line) -> Pixels:
    plane: Pixels = pixels["rgb".index(line.channel) if len(pixels) > 1 else 0]
    return plane


plans = _Plans()
_made = Last[Image]()


def make(plan: Plan, recipe: ContinuumRecipe) -> Pixels:
    return line_of(plan.measured, recipe.strength, recipe.clean)[None]


def raw_of(plan: Plan, pixels: Pixels, history: list[str]) -> Raw:
    return joined(pixels, [e.project.raw for e in plan.entries], True, history, True)


def describe(plan: Plan, recipe: ContinuumRecipe) -> list[str]:
    m = plan.measured
    narrow, *broads = plan.names
    lines = [f"Line: {narrow}"]
    lines += [f"Continuum: {name} × {scale:.5f}" for name, scale in zip(broads, m.scales, strict=True)]
    known = f"from {m.stars} stars, known to {m.error:.1%}" if m.stars else "from the faintest line light, a rough value"
    lines.append(f"Scale {known}, strength {recipe.strength:g}")
    lines.append(f"Star shapes matched: {'yes' if m.matched else 'no'}, clean-up {recipe.clean:g}")
    return lines


def preview(recipe: ContinuumRecipe, longest: int, area: Area | None = None) -> Piece:
    plan = plans.get(recipe, Job())
    settings = recipe.strength, recipe.clean
    image = _made.get(plan, settings, lambda: Image(raw_of(plan, make(plan, recipe), [])))
    level = image.level_for(longest)
    pixels = image.levels[level]
    cut = cut_of(area, 2**level, pixels.shape)
    _, height, width = image.shape
    return piece(shown(image.with_pixels(pixels[:, cut.rows, cut.columns]), True, np.uint8), cut, width, height)
