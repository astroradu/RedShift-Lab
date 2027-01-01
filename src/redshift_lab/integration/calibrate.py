import shutil
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from typing import Any, NamedTuple

import numpy as np
from pydantic import BaseModel

from redshift_lab.imaging.files import check_folder
from redshift_lab.imaging.image import Pixels
from redshift_lab.imaging.mosaic import Pattern
from redshift_lab.imaging.parallel import for_rows
from redshift_lab.imaging.readers import Raw, read_image
from redshift_lab.imaging.redshift import (
    ROOM,
    SUFFIX,
    Project,
    read_redshift,
    write_redshift,
)
from redshift_lab.integration.copies import copies_of
from redshift_lab.integration.defects import (
    Mask,
    find_cold,
    find_hot,
    is_mosaic,
    noise,
    repair,
    spacing,
)
from redshift_lab.integration.detect import Frame
from redshift_lab.integration.masters import (
    combine,
    master_flat,
    reads,
    subtract_black,
    to_range,
)
from redshift_lab.integration.output import calibrated_path, file_key, save_master
from redshift_lab.integration.plan import MovedLink, Node, plan
from redshift_lab.integration.results import calibrated_in
from redshift_lab.jobs import Job

_MEMORY = 4 * 1024**3
_KEPT = 3 * 1024**3 // 2
_MOST_AT_ONCE = 4
_ROUNDING = 1 / 16
_LOOK_AT = 3
_MOST_FAULTY = 0.05
_TOO_DARK = -0.001


class CancelledError(Exception):
    pass


class Failure(BaseModel):
    name: str
    reason: str


class Result(BaseModel):
    saved: int
    uncalibrated: int
    failed: list[Failure]
    leftover_masters: int = 0


class Sources(NamedTuple):
    dark: Node | None
    flat: Node | None
    offset: Node | None


class _Recipe(NamedTuple):
    dark: Pixels | None
    flat: Pixels | None
    bad: Mask
    step: int
    own_black: bool
    entry: dict[str, Any]


def calibrate(
    frames: list[Frame],
    by_day: bool,
    moved: list[MovedLink],
    folder: Path,
    job: Job,
    repair_pixels: bool = True,
    leftover_masters: bool = False,
    compact: bool = False,
) -> Result:
    todo = plan(frames, by_day, moved, copies_of(frames))
    try:
        check_folder(folder)
    except OSError as err:
        raise ValueError(f"Files can't be saved in the working folder: {reason_of(err)}") from err
    free = shutil.disk_usage(folder).free
    size = (todo.compact_bytes if compact else todo.bytes) + (todo.leftover_bytes if leftover_masters else 0)
    if free < size:
        needed = f"{size / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free"
        raise ValueError(f"Not enough space in the working folder: {needed}")

    nodes = {n.id: n for n in todo.nodes}
    linked = {(i.target, i.slot): nodes[i.source] for i in todo.links}
    groups: list[tuple[Node, Sources]] = []
    for node in todo.nodes:
        if node.outcome == "as_is":
            groups.append((node, Sources(None, None, None)))
        elif node.outcome:
            flat = linked.get((node.id, "flat"))
            flat = None if flat and flat.unused else flat
            offset = linked.get((flat.id, "dark_flat")) if flat else None
            groups.append((node, Sources(linked[node.id, "dark"], flat, offset)))
    leftover = [
        (nodes[id_], linked.get((id_, "dark_flat")))
        for id_ in (todo.leftover if leftover_masters else [])
    ]
    return _Run(groups, frames, folder, job, repair_pixels, leftover=leftover, compact=compact).run()


def calibrate_with(
    lights: Node, sources: Sources, frames: list[Frame], folder: Path, job: Job
) -> Result:
    return _Run([(lights, sources)], frames, folder, job, alone=True).run()


class _Run:
    def __init__(
        self,
        groups: list[tuple[Node, Sources]],
        frames: list[Frame],
        folder: Path,
        job: Job,
        repair_pixels: bool = True,
        alone: bool = False,
        leftover: Sequence[tuple[Node, Node | None]] = (),
        compact: bool = False,
    ) -> None:
        self.leftover = leftover
        self.groups, self.folder, self.job = groups, folder, job
        self.repair_pixels, self.alone, self.compact = repair_pixels, alone, compact
        self.dates = {f.path: f.taken for f in frames if f.taken}
        self.binning = {f.path: f.binning for f in frames}
        patterns: dict[str, Pattern | None] = {f.path: f.pattern for f in frames}
        self.cancelled = Event()
        job.on_cancel(self.cancelled.set)
        self.masters: dict[str, Pixels | str] = {}
        self.patterns = {
            s.flat.id: pattern for n, s in groups if s.flat and (pattern := patterns[n.paths[0]])
        }
        others = [p for p in patterns.values() if p]
        agreed = others[0] if others and all(p == others[0] for p in others) else None
        for n, _ in leftover:
            if n.kind == "flat" and (pattern := patterns[n.paths[0]] or agreed):
                self.patterns[n.id] = pattern
        self.taken = names_in(folder, frames) if alone else set[str]()
        self.earlier: dict[str, Path] = {
            i.source: Path(i.frame.path) for i in ([] if alone else calibrated_in(folder)) if i.source
        }
        self.kept: set[str] = set()
        self.failed: list[Failure] = []
        self.saved = self.uncalibrated = 0
        self.steps = 0
        used = {n.id: n for sources in [*(s for _, s in groups), *leftover] for n in sources if n}
        self.total = sum(reads(n.count) for n in used.values())
        self.total += sum(node.count for node, _ in groups)

    def run(self) -> Result:
        for i, (node, sources) in enumerate(self.groups):
            self._calibrate_group(node, sources)
            self._forget_except([*(s for _, s in self.groups[i + 1 :]), *self.leftover])
        masters = 0
        for i, (node, offset) in enumerate(self.leftover):
            masters += self._leftover_master(node, offset)
            self._forget_except(self.leftover[i + 1 :])
        self.job.progress(1)
        self.job.log(f"{self.saved} saved, {self.uncalibrated} of them uncalibrated, {len(self.failed)} failed")
        return Result(
            saved=self.saved,
            uncalibrated=self.uncalibrated,
            failed=self.failed,
            leftover_masters=masters,
        )

    def _forget_except(self, later: Iterable[Iterable[Node | None]]) -> None:
        needed = {n.id for nodes in later for n in nodes if n}
        self.masters = {id_: m for id_, m in self.masters.items() if id_ in needed}

    def _leftover_master(self, node: Node, offset: Node | None) -> bool:
        try:
            if node.unused:
                raise ValueError("No dark flat or bias to remove the camera's offset from these flats")
            pixels = self._master(node, offset)
        except CancelledError:
            raise
        except Exception as err:
            self._fail(f"Master {_describe(node).lower()}", reason_of(err))
            return False
        return self._save_master(node, pixels)

    def _check(self) -> None:
        if self.cancelled.is_set():
            raise CancelledError("Cancelled")

    def _step(self) -> None:
        self.steps += 1
        self.job.progress(min(1, self.steps / self.total))

    def _fail(self, path: str, reason: str) -> None:
        failure = Failure(name=Path(path).name, reason=reason)
        self.failed.append(failure)
        self.job.log(f"{failure.name} failed: {failure.reason}")

    def _calibrate_group(self, node: Node, sources: Sources) -> None:
        name = _describe(node)
        try:
            recipe, size = self._prepare(node, sources)
        except CancelledError:
            raise
        except Exception as err:
            for path in node.paths:
                self._fail(path, reason_of(err))
                self._step()
            return
        if sources.dark and recipe.dark is not None:
            self._save_master(sources.dark, recipe.dark)
        if sources.flat and recipe.flat is not None:
            self._save_master(sources.flat, recipe.flat)
        hot, cold = recipe.entry["hot"], recipe.entry["cold"]
        found = f"{hot} hot and {cold} cold pixels" if self.repair_pixels else "pixels not repaired"
        as_is = not sources.dark and not sources.flat
        self.job.log(f"{name}: {node.count} lights, {'not calibrated' if as_is else found}")

        at_once = min(_MOST_AT_ONCE, max(1, _MEMORY // (3 * size)))
        with ThreadPoolExecutor(at_once, thread_name_prefix="lights") as pool:
            work = {}
            for path in node.paths:
                target = calibrated_path(self.folder, Path(path), self.taken)
                work[pool.submit(self._try_light, Path(path), target, recipe)] = path
            failed: dict[str, str] = {}
            for done in as_completed(work):
                if self.cancelled.is_set():
                    break
                if reason := done.result():
                    failed[work[done]] = reason
                else:
                    self.saved += 1
                    self.uncalibrated += as_is
                self._step()
        self._check()
        for path in sorted(failed):
            self._fail(path, failed[path])

    def _prepare(self, node: Node, sources: Sources) -> tuple[_Recipe, int]:
        dark = self._master(sources.dark, None) if sources.dark else None
        flat = self._master(sources.flat, sources.offset) if sources.flat else None
        shape, light_noise, step = self._look_at_lights(node, dark, flat)
        hot = cold = np.zeros(shape, np.bool_)
        if self.repair_pixels and dark is not None and sources.dark and sources.dark.kind == "dark":
            hot = find_hot(dark, light_noise, step)
        if self.repair_pixels and flat is not None:
            cold = find_cold(flat, step)
        faulty = float((hot | cold).mean())
        if faulty > _MOST_FAULTY:
            raise ValueError(
                f"{faulty:.0%} of the pixels look faulty in the dark or flat. They may not be what they seem."
            )

        def paths(of: Node | None, kind: str) -> list[str] | None:
            return of.paths if of and of.kind == kind else None

        entry = {
            "dark": paths(sources.dark, "dark"),
            "bias": paths(sources.dark, "bias"),
            "flat": paths(sources.flat, "flat"),
            "dark_flat": paths(sources.offset, "dark_flat"),
            "flat_bias": paths(sources.offset, "bias"),
            **({} if self.alone else {"filter": node.filter}),
            "hot": int(hot.sum()) if self.repair_pixels else None,
            "cold": int(cold.sum()) if self.repair_pixels else None,
        }
        size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
        return _Recipe(dark, flat, hot | cold, step, node.own_black, entry), size

    def _look_at_lights(
        self, node: Node, dark: Pixels | None, flat: Pixels | None
    ) -> tuple[tuple[int, ...], Pixels, int]:
        problem: str | None = None
        quietest: Pixels | None = None
        step = 1
        shape: tuple[int, ...] = ()
        looked = 0
        for path in sorted(node.paths, key=lambda p: _spread_out(node.paths.index(p), node.count)):
            self._check()
            try:
                raw = read_project(Path(path)).raw
                light = to_range(raw)
                if node.own_black:
                    subtract_black(light, raw)
            except Exception as err:
                problem = problem or reason_of(err)
                continue
            if quietest is None:
                if dark is not None:
                    _fitting(dark, light, "dark")
                if flat is not None:
                    lit = _fitting(flat, light, "flat")
                else:
                    lit = light if dark is None else light - dark
                shape = light.shape
                step = 2 if spacing(raw) == 2 or is_mosaic(lit) else 1
            level = noise(light, step)
            quietest = level if quietest is None else np.minimum(quietest, level)
            looked += 1
            if looked == _LOOK_AT:
                break
        if quietest is None:
            raise ValueError(problem or "No lights")
        return shape, quietest, step

    def _master(self, node: Node, offset: Node | None) -> Pixels:
        if node.id not in self.masters:
            try:
                self.masters[node.id] = self._build(node, offset)
            except CancelledError:
                raise
            except Exception as err:
                self.masters[node.id] = reason_of(err)
        master = self.masters[node.id]
        if isinstance(master, str):
            raise ValueError(master)
        return master

    def _save_master(self, node: Node, pixels: Pixels) -> bool:
        if self.alone or node.id in self.kept:
            return False
        self._check()
        self.kept.add(node.id)
        dates = [self.dates[p] for p in node.paths if p in self.dates]
        try:
            saved = save_master(
                self.folder, node, pixels, dates, self.binning.get(node.paths[0]), self.taken
            )
        except Exception as err:
            self._fail(f"Master {_describe(node).lower()}", reason_of(err))
            return False
        if saved:
            self.job.log(f"Saved {saved.name}")
        return saved is not None

    def _build(self, node: Node, offset: Node | None) -> Pixels:
        removed = self._master(offset, None) if offset else None
        kept: dict[int, Raw] = {}

        def read(i: int) -> Raw:
            if i in kept:
                return kept[i]
            raw = read_project(Path(node.paths[i])).raw
            if sum(k.planes.nbytes for k in kept.values()) + raw.planes.nbytes <= _KEPT:
                kept[i] = raw
            return raw

        def frame(i: int) -> Pixels:
            path = Path(node.paths[i])
            try:
                raw = read(i)
                pixels = to_range(raw)
                if node.own_black:
                    subtract_black(pixels, raw)
                return pixels
            except Exception as err:
                raise ValueError(f"{path.name}: {reason_of(err)}") from err
            finally:
                self._step()

        self.job.log(
            f"{_describe(node)}: {'ready-made' if node.master else f'{node.count} frames'}"
        )
        if node.kind == "flat":
            return master_flat(node.count, frame, removed, self._check, self.patterns.get(node.id))
        return combine(node.count, frame, self._check)

    def _try_light(self, path: Path, target: Path, recipe: _Recipe) -> str | None:
        try:
            self._calibrate_light(path, target, recipe)
        except CancelledError:
            raise
        except Exception as err:
            return reason_of(err)
        return None

    def _calibrate_light(self, path: Path, target: Path, recipe: _Recipe) -> None:
        self._check()
        project = read_project(path)
        pixels = to_range(project.raw)
        flat = recipe.flat
        if recipe.own_black:
            subtract_black(pixels, project.raw)
        if recipe.dark is not None:
            dark = _fitting(recipe.dark, pixels, "dark")

            def subtract(y0: int, y1: int) -> None:
                pixels[:, y0:y1] -= dark[:, y0:y1]

            for_rows(pixels.shape[1], subtract)
            if np.median(pixels[:, ::4, ::4]) < _TOO_DARK:
                raise ValueError("The dark is brighter than this light. They may not belong together.")
        if flat is not None:
            _fitting(flat, pixels, "flat")

            def divide(y0: int, y1: int, flat: Pixels = flat) -> None:
                pixels[:, y0:y1] /= flat[:, y0:y1]

            for_rows(pixels.shape[1], divide)
        repair(pixels, recipe.bad, recipe.step)
        applied = datetime.now(UTC).isoformat(timespec="milliseconds")
        entry = {"source": str(path), **recipe.entry, "applied": applied}
        raw = project.raw._replace(planes=pixels, limits=(0.0, 1.0))
        result = project._replace(raw=raw, measurement=None, psf=None, calibration=entry)
        self._check()
        whole = _ROUNDING * float(noise(pixels, recipe.step).min()) if self.compact else None
        write_redshift(target, result, ROOM, whole)
        old = self.earlier.get(str(path))
        if old and old != target:
            old.unlink(missing_ok=True)


def names_in(folder: Path, frames: Iterable[Frame]) -> set[str]:
    paths = [Path(f.path) for f in frames]
    return {file_key(p) for p in paths if p.parent.resolve() == folder.resolve()}


def _spread_out(index: int, count: int) -> tuple[int, int]:
    ahead = [count // 2, count - 1, 0]
    return (ahead.index(index) if index in ahead else len(ahead)), index


def read_project(path: Path) -> Project:
    return read_redshift(path) if path.suffix.lower() == SUFFIX else Project(read_image(path))


def _fitting(master: Pixels, light: Pixels, name: str) -> Pixels:
    if master.shape != light.shape:
        raise ValueError(f"The {name} doesn't have the same size as the light")
    return master


def reason_of(err: Exception) -> str:
    return (err.strerror if isinstance(err, OSError) else None) or str(err) or type(err).__name__


def _describe(node: Node) -> str:
    kind = node.kind.replace("_", " ").capitalize()
    settings = [
        node.filter,
        f"{node.exposure:g} s" if node.exposure is not None else None,
        node.night.isoformat() if node.night else None,
    ]
    return " ".join([kind, *(s for s in settings if s)])
