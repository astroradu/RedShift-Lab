from collections import defaultdict
from collections.abc import Callable, Collection, Sequence
from datetime import date, datetime, timedelta
from statistics import median
from typing import Literal, NamedTuple

from pydantic import BaseModel

from redshift_lab.integration.arrange import arrange, same_exposure
from redshift_lab.integration.detect import Frame
from redshift_lab.integration.names import Kind

type Slot = Literal["dark", "flat", "dark_flat"]
type Difference = Literal["filter", "exposure", "gain", "temperature", "night"]
type Outcome = Literal["full", "bias_flat", "dark_only", "bias_only", "as_is"]

ACCEPTS: dict[Slot, tuple[Kind, ...]] = {
    "dark": ("dark", "bias"),
    "flat": ("flat",),
    "dark_flat": ("dark_flat", "bias"),
}
_WARMER = 2.0
_NOON = 12
_NEW_FLATS = timedelta(hours=6)


class Node(BaseModel):
    id: str
    kind: Kind
    master: bool
    name: str | None
    filter: str | None
    exposure: float | None
    gain: float | None
    temperature: float | None
    night: date | None
    count: int
    seconds: float
    slots: list[Slot]
    outcome: Outcome | None = None
    unused: bool = False
    own_black: bool = False
    paths: list[str]


class MovedLink(BaseModel):
    target: str
    slot: Slot
    source: str | None


class Link(MovedLink):
    source: str
    manual: bool
    differs: list[Difference]


_PACKED = 0.9
_COMPACT = 0.3


class Plan(BaseModel):
    nodes: list[Node]
    links: list[Link]
    calibrated: int
    uncalibrated: int
    bytes: int
    compact_bytes: int
    freed: list[str]
    leftover: list[str]
    leftover_bytes: int


class _Key(NamedTuple):
    kind: Kind
    filter: str | None
    gain: float | None
    night: date | None
    flats: datetime | None


class _Group(NamedTuple):
    node: Node
    nights: frozenset[date]
    flats: datetime | None
    bytes: int
    black: bool


def plan(
    frames: list[Frame], by_day: bool, moved: list[MovedLink], copies: Collection[str] = ()
) -> Plan:
    groups = {g.node.id: g for g in _groups(frames, by_day, copies)}
    by_hand = {(m.target, m.slot): m.source for m in moved}
    links = []
    freed = set()
    for target in groups.values():
        for slot in target.node.slots:
            wanted = by_hand.get((target.node.id, slot), "")
            best = _best(target, slot, list(groups.values()))
            if wanted is None:
                freed.update([best.node.id] if best else [])
                continue
            source = groups.get(wanted)
            manual = source is not None and source.node.kind in ACCEPTS[slot]
            if not manual:
                source = best
            elif best and best is not source:
                freed.add(best.node.id)
            if source:
                differs = _differences(target, source)
                ends = {"target": target.node.id, "slot": slot, "source": source.node.id}
                links.append(Link.model_validate({**ends, "manual": manual, "differs": differs}))
    _set_outcomes(groups, links)
    lights = [g for g in groups.values() if g.node.outcome]
    done = [g for g in lights if g.node.outcome != "as_is"]
    ids = {g.node.id for g in done}
    masters = {i.source for i in links if i.target in ids and not groups[i.source].node.unused}
    used = masters | {i.source for i in links if i.target in masters}
    leftover = [
        g.node
        for g in groups.values()
        if g.node.kind != "light" and not g.node.master and g.node.id not in used
    ]

    def size(id_: str) -> int:
        return groups[id_].bytes // groups[id_].node.count

    return Plan(
        nodes=[g.node for g in groups.values()],
        links=links,
        calibrated=sum(g.node.count for g in done),
        uncalibrated=sum(g.node.count for g in lights) - sum(g.node.count for g in done),
        bytes=int(_PACKED * sum(g.bytes for g in lights)) + sum(map(size, masters)),
        compact_bytes=int(_COMPACT * sum(g.bytes for g in lights)) + sum(map(size, masters)),
        freed=sorted(freed),
        leftover=[n.id for n in leftover],
        leftover_bytes=sum(size(n.id) for n in leftover if not n.unused),
    )


def _set_outcomes(groups: dict[str, _Group], links: list[Link]) -> None:
    sources = {(i.target, i.slot): groups[i.source].node for i in links}
    nodes = [g.node for g in groups.values()]
    for node in nodes:
        alone = "dark_flat" in node.slots and (node.id, "dark_flat") not in sources
        node.own_black = alone and groups[node.id].black
        node.unused = alone and not node.own_black
    for node in nodes:
        if "dark" not in node.slots:
            continue
        dark, flat = sources.get((node.id, "dark")), sources.get((node.id, "flat"))
        if not dark:
            node.outcome = "as_is"
        elif flat and not flat.unused:
            node.outcome = "full" if dark.kind == "dark" else "bias_flat"
        else:
            node.outcome = "dark_only" if dark.kind == "dark" else "bias_only"


def night_of(taken: datetime) -> date:
    return (taken - timedelta(hours=_NOON)).date()


def _flats_after(used: Sequence[tuple[Frame, Kind]]) -> dict[str, datetime]:
    by_filter: defaultdict[str | None, list[tuple[datetime, bool, str]]] = defaultdict(list)
    for frame, kind in used:
        if frame.taken and (kind == "flat" or (kind == "light" and not frame.master)):
            by_filter[frame.filter].append((frame.taken, kind == "flat", frame.path))

    began: dict[str, datetime] = {}
    for shots in by_filter.values():
        waiting: list[str] = []
        start = last = datetime.min
        for taken, is_flat, path in sorted(shots):
            if not is_flat:
                waiting.append(path)
                continue
            if waiting or taken - last > _NEW_FLATS:
                start = taken
            last = taken
            began.update(dict.fromkeys([path, *waiting], start))
            waiting = []
    return began


def _groups(frames: list[Frame], by_day: bool, copies: Collection[str]) -> list[_Group]:
    used: list[tuple[Frame, Kind]] = [
        (frame, placement.kind)
        for frame, placement in zip(frames, arrange(frames, copies).placements, strict=True)
        if frame.enabled and not placement.problems and placement.kind != "unknown"
    ]
    began = _flats_after(used) if by_day else {}
    groups = []
    alike: defaultdict[_Key, list[Frame]] = defaultdict(list)
    for frame, kind in used:
        flats = began.get(frame.path)
        if frame.master:
            groups.append(group_of(f"master|{frame.path}", kind, [frame], flats, split=True))
        else:
            has_filter = kind in ("light", "flat")
            night = night_of(frame.taken) if by_day and kind == "light" and frame.taken else None
            filter_ = frame.filter if has_filter else None
            alike[_Key(kind, filter_, frame.gain, night, flats)].append(frame)

    for shared, members in alike.items():
        kind = shared.kind
        is_bias = kind == "bias"
        for same in [members] if is_bias else _cut(members, _exposure, same_exposure, drift=False):
            by_temperature = kind in ("light", "dark")
            parts = _cut(same, _temperature, _as_cold, drift=True) if by_temperature else [same]
            for part in parts:
                key: list[object] = [*shared]
                key += [] if is_bias else [_lowest(part, _exposure)]
                key += [_lowest(part, _temperature)] if by_temperature else []
                groups.append(
                    group_of("|".join(map(str, key)), kind, part, shared.flats, split=by_day)
                )
    return sorted(groups, key=lambda g: g.node.id)


def group_of(
    id_: str, kind: Kind, frames: list[Frame], flats: datetime | None, split: bool
) -> _Group:
    first = frames[0]
    has_filter = kind in ("light", "flat")
    nights = frozenset(night_of(f.taken) for f in frames if f.taken)
    days = {f.taken.date() for f in frames if f.taken} if kind == "flat" else nights
    temperatures = [f.temperature for f in frames if f.temperature is not None]
    slots: dict[Kind, list[Slot]] = {"light": ["dark", "flat"], "flat": ["dark_flat"]}
    node = Node(
        id=id_,
        kind=kind,
        master=first.master,
        name=first.name if first.master else None,
        filter=first.filter if has_filter else None,
        exposure=None if kind == "bias" else _lowest(frames, _exposure),
        gain=first.gain,
        temperature=median(temperatures) if temperatures and kind != "bias" else None,
        night=min(days) if split and has_filter and days else None,
        count=len(frames),
        seconds=sum(f.exposure or 0 for f in frames),
        slots=[] if first.master else slots.get(kind, []),
        paths=sorted(f.path for f in frames),
    )
    size = sum(4 * f.width * f.height * f.channels for f in frames)
    return _Group(node, nights, flats, size, all(f.black for f in frames))


def _cut(
    frames: list[Frame],
    value: Callable[[Frame], float | None],
    alike: Callable[[float, float], bool],
    drift: bool,
) -> list[list[Frame]]:
    parts = [unknown] if (unknown := [f for f in frames if value(f) is None]) else []
    against: float | None = None
    for number, frame in sorted(
        ((v, f) for f in frames if (v := value(f)) is not None), key=lambda pair: pair[0]
    ):
        starts = against is None or not alike(against, number)
        if starts:
            parts.append([])
        if starts or drift:
            against = number
        parts[-1].append(frame)
    return parts


def _exposure(frame: Frame) -> float | None:
    return frame.exposure


def _temperature(frame: Frame) -> float | None:
    return frame.temperature


def _lowest(frames: list[Frame], value: Callable[[Frame], float | None]) -> float | None:
    return min((v for f in frames if (v := value(f)) is not None), default=None)


def _as_cold(a: float, b: float) -> bool:
    return abs(a - b) <= _WARMER


def _best(target: _Group, slot: Slot, groups: list[_Group]) -> _Group | None:
    for kind in ACCEPTS[slot]:
        fitting = [g for g in groups if g.node.kind == kind and _fits(target.node, g.node)]
        if fitting:
            return min(fitting, key=lambda g: (*_distance(target, g), *_preference(g.node)))
    return None


def _fits(target: Node, source: Node) -> bool:
    if source.kind == "flat":
        return source.filter == target.filter
    if source.kind == "bias":
        return True
    return (
        source.exposure is not None
        and target.exposure is not None
        and same_exposure(source.exposure, target.exposure)
    )


def _distance(target: _Group, source: _Group) -> tuple[object, ...]:
    if source.node.kind == "flat":
        if target.flats:
            return (source.flats != target.flats,)
        pairs = [(abs((s - t).days), s) for s in source.nights for t in target.nights]
        return min(pairs, default=(timedelta.max.days, date.max))
    gain = _apart(target.node.gain, source.node.gain)
    if source.node.kind != "dark":
        return gain
    return *gain, *_apart(target.node.temperature, source.node.temperature)


def _apart(a: float | None, b: float | None) -> tuple[int, float]:
    if a == b:
        return 0, 0
    return (1, 0) if a is None or b is None else (2, abs(a - b))


def _preference(node: Node) -> tuple[bool, int, str]:
    return not node.master, -node.count, node.id


def _differences(to: _Group, from_: _Group) -> list[Difference]:
    target, source = to.node, from_.node

    def unlike[T](a: T | None, b: T | None, alike: Callable[[T, T], bool]) -> bool:
        return a is not None and b is not None and not alike(a, b)

    def equal(a: object, b: object) -> bool:
        return a == b

    found: dict[Difference, bool] = {
        "filter": unlike(target.filter, source.filter, equal),
        "exposure": unlike(target.exposure, source.exposure, same_exposure),
        "gain": unlike(target.gain, source.gain, equal),
        "temperature": unlike(target.temperature, source.temperature, _as_cold),
        "night": bool(to.nights and from_.nights) and to.flats != from_.flats,
    }
    matters: dict[Kind, tuple[Difference, ...]] = {
        "flat": ("filter", "night"),
        "dark": ("exposure", "gain", "temperature"),
        "dark_flat": ("exposure", "gain"),
        "bias": ("gain",),
    }
    return [d for d in matters[source.kind] if found[d]]
