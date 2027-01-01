from threading import Lock
from typing import Any, NamedTuple

import numpy as np

from redshift_lab.astrometry import solver
from redshift_lab.combine.lrgb import joined
from redshift_lab.imaging.export import shown
from redshift_lab.imaging.image import Image, Pixels
from redshift_lab.imaging.lineage import made as origin_of
from redshift_lab.imaging.piece import Last, Piece, cut_of, piece
from redshift_lab.imaging.previews import Area
from redshift_lab.imaging.readers import Raw
from redshift_lab.imaging.store import OpenImage, store
from redshift_lab.jobs import Job
from redshift_lab.panels.join import Matched, join, match, on_mosaic, prepared
from redshift_lab.panels.place import Placed, place
from redshift_lab.panels.settings import MosaicRecipe
from redshift_lab.panels.sky import Wcs
from redshift_lab.registration.align import Stars
from redshift_lab.registration.stars import stars_of


class _Known(NamedTuple):
    image: Image
    ready: Image
    stars: Stars
    wcs: Wcs | None


class Plan(NamedTuple):
    entries: list[OpenImage]
    images: list[Image]
    reference: int
    matched: Matched

    @property
    def placed(self) -> Placed:
        return self.matched.placed


class _Plans:
    def __init__(self) -> None:
        self._lock = Lock()
        self._known: dict[str, _Known] = {}
        self._placed: tuple[list[Image], int, Placed] | None = None
        self._last: tuple[MosaicRecipe, list[Image], Plan] | None = None

    def get(self, recipe: MosaicRecipe, job: Job) -> Plan:
        entries = [store.entry(i) for i in recipe.images]
        images = [e.image for e in entries]
        channels = {i.shape[0] for i in images}
        if len(channels) > 1:
            raise ValueError("Mono and colour images can't be mixed in a mosaic")
        with self._lock:
            last = self._last
            if last and last[0] == recipe and _same(last[1], images):
                return last[2]
            self._last = None
            self._known = {k: v for k, v in self._known.items() if k in recipe.images}
            job.part(0, 0.5)
            known = [self._know(e, job, n / len(entries)) for n, e in enumerate(entries)]
            job.part(0.5, 0.6)
            placed, reference = self._place(recipe, entries, known, job)
            job.log(f"Mosaic of {placed.width} × {placed.height} px. The same star is {placed.error:.2f} px apart on two panels")
            job.part(0.6, 1)
            matched = match([k.ready for k in known], [k.stars for k in known], placed, reference, recipe.trim, recipe.level, job)
            plan = Plan(entries, [k.ready for k in known], reference, matched)
            self._last = recipe, images, plan
            return plan

    def _know(self, entry: OpenImage, job: Job, done: float) -> _Known:
        known = self._known.get(entry.id)
        solution = entry.project.solution
        if known and known.image is entry.image and (known.wcs or not solution):
            return known
        job.check()
        job.log(f"Finding the stars of {entry.name}")
        try:
            stars = stars_of(Raw(entry.image.levels[0], (0.0, 1.0)))
        except ValueError as err:
            raise ValueError(f"{entry.name}: {err}") from err
        wcs = _wcs_of(entry) if solution else _solve(entry, job)
        job.progress(done)
        self._known[entry.id] = known = _Known(entry.image, prepared(entry.image), stars, wcs)
        return known

    def _place(self, recipe: MosaicRecipe, entries: list[OpenImage], known: list[_Known], job: Job) -> tuple[Placed, int]:
        images = [k.image for k in known]
        chosen = recipe.images.index(recipe.reference) if recipe.reference in recipe.images else None
        if self._placed and _same(self._placed[0], images) and chosen in (None, self._placed[1]):
            return self._placed[2], self._placed[1]
        names, stars, solved = [e.name for e in entries], [k.stars for k in known], [k.wcs for k in known]
        placed = place(names, stars, solved, chosen or 0, job)
        reference = chosen
        if reference is None:
            shared = [sum(n for pair, n in placed.links.items() if i in pair) for i in range(len(names))]
            reference = int(np.argmax(shared))
            if reference:
                placed = place(names, stars, solved, reference, job)
        self._placed = images, reference, placed
        return placed, reference

    def forget(self) -> None:
        with self._lock:
            self._known, self._placed, self._last = {}, None, None
        _looks.forget()
        _joined.forget()


def _same(a: list[Image], b: list[Image]) -> bool:
    return len(a) == len(b) and all(x is y for x, y in zip(a, b, strict=True))


def _wcs_of(entry: OpenImage) -> Wcs:
    wcs = (entry.project.solution or {})["wcs"]
    x, y = entry.corner
    left, top = wcs["reference"]
    return {**wcs, "reference": (left - x, top - y)}


def _solve(entry: OpenImage, job: Job) -> Wcs | None:
    if not solver.catalogue_installed():
        return None
    try:
        return solver.solve(entry.image, job).wcs._asdict()
    except ValueError:
        job.check()
        job.log(f"{entry.name} can't be solved")
        return None


plans = _Plans()
_LOOKS = 800
_looks, _joined = Last[Image](), Last[Pixels]()


def raw_of(plan: Plan, pixels: Pixels, history: list[str]) -> Raw:
    linear = all(e.image.linear for e in plan.entries)
    return joined(pixels, [e.project.raw for e in plan.entries], linear, history, False)


def make(plan: Plan, recipe: MosaicRecipe, job: Job) -> OpenImage:
    pixels = join(plan.images, plan.matched, job)
    top = float(pixels.max())
    if top > 1:
        pixels /= np.float32(top)
    job.check()
    origin = origin_of("mosaic", plan.entries, recipe.model_dump(mode="json"))
    made = store.add("Mosaic", raw_of(plan, pixels, describe(plan)), made=origin)
    if solution := _solution(plan):
        store.set_solution(made.id, solution)
    return store.entry(made.id)


def _solution(plan: Plan) -> dict[str, Any] | None:
    if not plan.placed.wcs:
        return None
    found: dict[str, dict[str, dict[str, Any]]] = {"stars": {}, "objects": {}}
    for entry, at in zip(plan.entries, plan.placed.panels, strict=True):
        for kind, names in found.items():
            points = (entry.project.solution or {}).get(kind, [])
            if not points:
                continue
            places = on_mosaic(at, np.array([[p["x"], p["y"]] for p in points], float) - entry.corner)
            for p, (x, y) in zip(points, places.tolist(), strict=True):
                names.setdefault(p["name"], {**p, "x": x, "y": y})
    return {"wcs": plan.placed.wcs, **{kind: list(names.values()) for kind, names in found.items()}}


def describe(plan: Plan) -> list[str]:
    m = plan.matched
    lines = [f"Mosaic of {len(plan.entries)} panels, reference {plan.entries[plan.reference].name}"]
    for i, entry in enumerate(plan.entries):
        gains = ", ".join(f"{g[i]:.4f}" for g in m.gains)
        lines.append(f"{entry.name}: brightness × {gains}")
    lines.append(f"Stars {m.placed.error:.2f} px apart, brightness known to {m.error:.1%}")
    return lines


def preview(recipe: MosaicRecipe, longest: int, area: Area | None = None) -> Piece:
    plan = plans.get(recipe, Job())
    placed = plan.placed

    def shrink_for(size: int) -> int:
        return max(1, -(-max(placed.width, placed.height) // size))

    first, shrink = shrink_for(_LOOKS), shrink_for(longest)
    looks = _looks.get(plan, first, lambda: Image(raw_of(plan, join(plan.images, plan.matched, Job(), first), [])))
    pixels = looks.levels[0]
    if shrink != first:
        pixels = _joined.get(plan, shrink, lambda: join(plan.images, plan.matched, Job(), shrink))
    cut = cut_of(area, shrink, pixels.shape)
    seen = shown(looks.with_pixels(pixels[:, cut.rows, cut.columns]), True, np.uint8)
    return piece(seen, cut, placed.width, placed.height)
