from threading import Lock
from typing import NamedTuple

import numpy as np

from redshift_lab.combine.lrgb import joined
from redshift_lab.combine.together import aligned
from redshift_lab.hdr.merge import Merged, measure, merge
from redshift_lab.hdr.settings import HdrRecipe
from redshift_lab.hdr.tone import Levels, finish, levels_of
from redshift_lab.imaging.export import shown
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.piece import Last, Piece, cut_of, piece
from redshift_lab.imaging.previews import Area
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.store import OpenImage, store
from redshift_lab.jobs import Job


class Plan(NamedTuple):
    entries: list[OpenImage]
    merged: Merged | None
    image: Image
    levels: Levels


def _plan(entries: list[OpenImage], job: Job) -> Plan:
    if len(entries) == 1:
        image = entries[0].image
        return Plan(entries, None, image, levels_of(image.levels[0]))
    if len({e.image.shape[0] for e in entries}) > 1:
        raise ValueError("Mono and colour images can't be mixed")
    job.part(0, 0.5)
    images, _ = aligned(entries, job)
    job.part(0.5, 0.7)
    merged = measure(images, job)
    job.part(0.7, 1)
    pixels = merge(images, merged, job)
    image = Image(joined(pixels, [e.project.raw for e in entries], True, [], False))
    return Plan(entries, merged, image, levels_of(pixels))


class _Plans:
    def __init__(self) -> None:
        self._lock = Lock()
        self._last: Plan | None = None
        self._from: list[Image] = []

    def get(self, recipe: HdrRecipe, job: Job) -> Plan:
        entries = [store.entry(i) for i in recipe.images]
        images = [e.image for e in entries]
        with self._lock:
            same = len(images) == len(self._from) and all(a is b for a, b in zip(images, self._from, strict=True))
            if self._last is None or not same:
                self._last, self._from = None, []
                self._last, self._from = _plan(entries, job), images
            return self._last

    def forget(self) -> None:
        with self._lock:
            self._last, self._from = None, []
        _made.forget()


plans = _Plans()
_made = Last[Pixels]()


def pixels_of(plan: Plan, recipe: HdrRecipe, level: int, job: Job) -> Pixels:
    pixels = plan.image.levels[level]
    if recipe.tone is None:
        return pixels
    return finish(pixels, plan.levels, recipe.tone, plan.levels.noise / 2**level, job.check)


def raw_of(plan: Plan, recipe: HdrRecipe, pixels: Pixels) -> Raw:
    linear = recipe.tone is None and plan.image.linear
    return joined(pixels, [e.project.raw for e in plan.entries], linear, describe(plan, recipe), False)


def describe(plan: Plan, recipe: HdrRecipe) -> list[str]:
    lines = []
    if plan.merged:
        for i, e in zip(plan.merged.order, plan.merged.exposures, strict=True):
            scales = ", ".join(f"{s:.5f}" for s in e.scales)
            clips = ", ".join(f"{c:.3f}" for c in e.clips)
            lines.append(f"{plan.entries[i].name}: brightness × {scales}" + ("" if np.isinf(e.clips).all() else f", clipped above {clips}"))
    if recipe.tone:
        lines.append(", ".join(f"{name} {value:g}" for name, value in recipe.tone))
    return lines


def preview(recipe: HdrRecipe, longest: int, area: Area | None = None) -> Piece:
    plan = plans.get(recipe, Job())
    level = plan.image.level_for(longest)
    pixels = _made.get(plan, (recipe.tone, level), lambda: pixels_of(plan, recipe, level, Job()))
    cut = cut_of(area, 2**level, pixels.shape)
    pixels = pixels[:, cut.rows, cut.columns]
    if recipe.tone is None:
        seen = shown(plan.image.with_pixels(pixels), plan.image.linear, np.uint8)
    else:
        seen = (np.moveaxis(pixels, 0, -1) * 255 + 0.5).astype(np.uint8)
    _, height, width = plan.image.shape
    return piece(seen, cut, width, height)
